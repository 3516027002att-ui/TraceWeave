"""Read-only, per-volume peak space estimates for full eight-array FP32 captures."""

import os
import shutil
import stat
import sys
from pathlib import Path

from .common import Problem, parse_json, read_json


BYTES_PER_TOKEN = {"qwen": 36_864, "dec": 36_864, "bloom": 32_768, "smol": 25_600}
ALIASES = {"decider": "dec", "smollm2": "smol"}
EXTRAS = ("container_bytes", "native_bytes", "proposal_bytes")
BATCH = ("reserve_bytes", "budget_bytes")
TARGET = ("path", "tokens", "cached", *EXTRAS, "temp_path", "temp_bytes", "parallel")


def register(subparsers):
    parser = subparsers.add_parser(
        "budget", help="按物理卷预估完整采集所需的峰值空间",
        description="计数单位为各模型的原生词片。大小以字节计，未指定的额外开销和保留量按 0 计。",
        allow_abbrev=False,
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--plan", metavar="FILE", help="UTF-8 JSON 计划，- 从管道读取")
    source.add_argument("--each", metavar="N", help="四模型各 N 个原生词片")
    source.add_argument("--tokens", action="append", metavar="MODEL=N",
                        help="可重复，模型为 qwen、dec、bloom、smol（也接受 decider、smollm2）")
    parser.add_argument("--target", metavar="DIR", help="持久文件目录，默认当前目录")
    parser.add_argument("--cached", action="append", metavar="MODEL=N",
                        help="其中已核验可复用的词片，可重复")
    for name, help_text in (
        ("container_bytes", "容器额外空间总计"),
        ("native_bytes", "原生输出总计"),
        ("proposal_bytes", "提议总计"),
        ("temp_bytes", "每个并行任务的临时副本大小"),
        ("parallel", "同时在跑的任务数，默认 1"),
        ("reserve_bytes", "每卷至少保留的可用空间"),
        ("budget_bytes", "整批跨卷合计峰值上限"),
    ):
        parser.add_argument("--" + name.replace("_", "-"), metavar="N", help=help_text)
    parser.add_argument("--temp-path", metavar="DIR", help="临时副本目录，默认与持久目录相同")
    parser.set_defaults(handler=run)


def _number(value, field, *, minimum=0):
    if type(value) is not int or value < minimum or value > 2**63 - 1:
        raise ValueError(f"{field} 必须是 {minimum} 到 2^63-1 的整数")
    return value


def _cli_number(value, field):
    if not value.isascii() or not value.isdecimal():
        raise ValueError(f"{field} 必须是非负十进制整数")
    return _number(int(value), field)


def _cli_counts(entries, field):
    result = {}
    for entry in entries or ():
        model, _, count = entry.partition("=")
        model = model.lower()
        if model in result:
            raise ValueError(f"{field} 的模型 {model} 重复")
        result[model] = _cli_number(count, field)
    return result


def _plan(args):
    if args.plan is not None:
        quick = ("target", "cached", *EXTRAS, "temp_path", "temp_bytes", "parallel", *BATCH)
        if any(getattr(args, attr) is not None for attr in quick):
            raise ValueError("--plan 不可与快捷估算参数混用")
        try:
            if args.plan != "-":
                plan_path = _path(args.plan, "--plan")
                if not stat.S_ISREG(plan_path.stat().st_mode):
                    raise ValueError("--plan 需要普通 JSON 文件或 -")
                return read_json(plan_path)
            if sys.stdin is None or sys.stdin.isatty():
                raise ValueError("--plan - 需要通过管道传入 JSON")
            limit = 16 << 20
            raw = getattr(sys.stdin, "buffer", sys.stdin).read(limit + 1)
            if len(raw) > limit:
                raise ValueError("JSON 计划超过 16 MiB")
            return parse_json(raw)
        except RecursionError:
            raise ValueError("JSON 嵌套过深") from None

    if args.each is not None:
        tokens = dict.fromkeys(BYTES_PER_TOKEN, _cli_number(args.each, "--each"))
    else:
        tokens = _cli_counts(args.tokens, "--tokens")
    item = {"path": args.target if args.target is not None else ".", "tokens": tokens,
            "cached": _cli_counts(args.cached, "--cached")}
    if args.temp_path is not None:
        item["temp_path"] = args.temp_path
    plan = {"targets": [item]}
    for name in (*BATCH, *EXTRAS, "temp_bytes", "parallel"):
        value = getattr(args, name)
        if value is not None:
            dest = plan if name in BATCH else item
            dest[name] = _cli_number(value, name)
    return plan


def _fields(obj, label, allowed):
    if not isinstance(obj, dict):
        raise ValueError(f"{label} 必须是 JSON 对象")
    unknown = obj.keys() - set(allowed)
    if unknown:
        raise ValueError(f"{label} 有未知字段 {sorted(unknown)!r}")


def _counts(obj, label):
    if not isinstance(obj, dict):
        raise ValueError(f"{label} 必须是模型到词片数的映射")
    result = {}
    for model, n in obj.items():
        name = model.lower()
        name = ALIASES.get(name, name)
        if name not in BYTES_PER_TOKEN or name in result:
            raise ValueError(f"{label} 的模型未知或重复 {model!r}")
        result[name] = _number(n, f"{label}.{model}")
    return result


def _path(raw, label):
    if not isinstance(raw, str) or not raw.strip() or any(ord(c) < 32 for c in raw):
        raise ValueError(f"{label} 必须是非空路径")
    raw.encode("utf-8")
    path = Path(raw)
    if os.name == "nt":
        if path.drive.startswith("\\") or (path.drive and not path.root):
            raise ValueError(f"{label} 需要本地相对路径或绝对盘符路径")
        for part in (path.parts[1:] if path.anchor else path.parts):
            if part != ".." and (Path(part).is_reserved() or part.endswith((" ", "."))
                                or any(c in part for c in '<>:"|?*')):
                raise ValueError(f"{label} 包含无效文件名 {part!r}")
    try:
        return path.resolve()
    except RuntimeError as exc:
        raise ValueError(f"{label} 无法解析路径") from exc


def _directory(raw, label):
    """For a planned directory, charge the nearest existing parent without creating it."""
    path = _path(raw, label)
    existing = path
    while True:
        try:
            info = existing.stat()
        except FileNotFoundError:
            if existing == existing.parent:
                raise
            existing = existing.parent
        else:
            if not stat.S_ISDIR(info.st_mode):
                raise ValueError(f"{label} 不是目录 {existing}")
            return str(path), existing, info.st_dev


def _estimate(plan):
    _fields(plan, "plan", ("targets", "volumes", *BATCH))
    targets = plan.get("targets")
    if not isinstance(targets, list) or not targets:
        raise ValueError("targets 必须是非空列表")
    reserve = _number(plan.get("reserve_bytes", 0), "reserve_bytes")
    budget = _number(plan["budget_bytes"], "budget_bytes") if "budget_bytes" in plan else None
    volumes = {}
    estimates = []

    def locate(raw, label):
        path, existing, device = _directory(raw, label)
        if device not in volumes:
            volumes[device] = {
                "volume": str(device), "probe_path": str(existing),
                "free_bytes": shutil.disk_usage(existing).free,
                "reserve_bytes": reserve, "budget_bytes": None,
                "array_bytes": 0, **dict.fromkeys(EXTRAS, 0), "temp_peak_bytes": 0,
            }
        return path, volumes[device]

    for i, item in enumerate(targets):
        label = f"targets[{i}]"
        _fields(item, label, TARGET)
        tokens = _counts(item.get("tokens"), f"{label}.tokens")
        cached = _counts(item.get("cached", {}), f"{label}.cached")
        if not tokens or cached.keys() - tokens.keys():
            raise ValueError(f"{label} 需要非空 tokens 且每个缓存模型都应列在其中")
        models = {}
        for name, n in tokens.items():
            used = cached.get(name, 0)
            if used > n:
                raise ValueError(f"{label}.cached.{name} 超过计划词片数")
            models[name] = {"tokens": n, "cached": used, "uncached": n - used,
                            "array_bytes": (n - used) * BYTES_PER_TOKEN[name]}
        arrays = sum(model["array_bytes"] for model in models.values())
        extras = {key: _number(item.get(key, 0), f"{label}.{key}") for key in EXTRAS}
        parallel = _number(item.get("parallel", 1), f"{label}.parallel", minimum=1)
        temp = _number(item.get("temp_bytes", 0), f"{label}.temp_bytes")
        path, dest = locate(item.get("path"), f"{label}.path")
        temp_path, scratch = (locate(item["temp_path"], f"{label}.temp_path")
                              if "temp_path" in item else (path, dest))
        dest["array_bytes"] += arrays
        for key, value in extras.items():
            dest[key] += value
        scratch["temp_peak_bytes"] += temp * parallel
        estimates.append({
            "path": path, "volume": dest["volume"], "models": models, "array_bytes": arrays,
            **extras, "temp_path": temp_path, "temp_volume": scratch["volume"],
            "parallel": parallel, "temp_bytes": temp, "temp_peak_bytes": temp * parallel,
            "peak_bytes": arrays + sum(extras.values()) + temp * parallel,
        })

    limits = plan.get("volumes", [])
    if not isinstance(limits, list):
        raise ValueError("volumes 必须是列表")
    specified = set()
    for i, limit in enumerate(limits):
        label = f"volumes[{i}]"
        _fields(limit, label, ("path", *BATCH))
        _, _, device = _directory(limit.get("path"), f"{label}.path")
        if device not in volumes or device in specified or not any(key in limit for key in BATCH):
            raise ValueError(f"{label} 必须给计划中尚未指定限额的卷提供预算或保留量")
        specified.add(device)
        for key in BATCH:
            if key in limit:
                volumes[device][key] = _number(limit[key], f"{label}.{key}")

    reasons = []
    for volume in volumes.values():
        peak = sum(volume[key] for key in ("array_bytes", *EXTRAS, "temp_peak_bytes"))
        free_after = volume["free_bytes"] - peak
        volume.update(peak_bytes=peak, free_after_bytes=free_after)
        if free_after < volume["reserve_bytes"]:
            reasons.append({"code": "insufficient_space", "volume": volume["volume"],
                            "shortfall_bytes": volume["reserve_bytes"] - free_after})
        if volume["budget_bytes"] is not None and peak > volume["budget_bytes"]:
            reasons.append({"code": "volume_budget_exceeded", "volume": volume["volume"],
                            "shortfall_bytes": peak - volume["budget_bytes"]})
    total = sum(v["peak_bytes"] for v in volumes.values())
    if budget is not None and total > budget:
        reasons.append({"code": "batch_budget_exceeded", "shortfall_bytes": total - budget})
    return {
        "fits": not reasons, "reasons": reasons, "bytes_per_token": BYTES_PER_TOKEN,
        "targets": estimates, "volumes": list(volumes.values()), "budget_bytes": budget,
        "array_bytes": sum(v["array_bytes"] for v in volumes.values()), "peak_bytes": total,
    }


def run(args):
    result = _estimate(_plan(args))
    if not result["fits"]:
        raise Problem("over_budget", "峰值超出任务预算或卷上可用空间不足以保留余量", 5, result)
    return result
