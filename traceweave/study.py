"""独立于索引的研究登记。每个编号只发布一份带内容摘要的 JSON。"""

import hashlib
import os
import re
import stat
import sys
import tempfile
from pathlib import Path, PureWindowsPath

from .common import HEX, ROOT, Problem, below, canonical, digest, linked, parse_json, read_json, utc


STAGES = ("capture", "readout", "score")
ACTIONS = {"capture": "recheck_capture", "readout": "check_cache_then_readout", "score": "rescore"}
TEXT_FIELDS = ("hypothesis", "falsifier", "control", "visible_prefix", "scoring_unit")
FIELDS = {"id", *TEXT_FIELDS, "denominator", "split", "private_graph_sha256", "dependencies"}
LIMIT = 16 << 20


def _directory(value):
    if not value.strip() or any(ord(c) < 32 for c in value):
        raise ValueError("目录名不能为空或含控制字符")
    return Path(value)


def register(subparsers):
    p = subparsers.add_parser("study", help="研究端独立登记假设及依赖，核对变更影响",
                              allow_abbrev=False)
    p.add_argument("--dir", type=_directory, default=ROOT / ".traceweave" / "studies",
                   help="登记目录，默认 .traceweave/studies")
    p.add_argument("--source", type=_directory, default=ROOT, help="依赖根目录，默认 TraceWeave 仓库")
    sub = p.add_subparsers(dest="study_action", required=True)
    add = sub.add_parser("add", help="按新编号登记，拒绝覆盖", allow_abbrev=False)
    add.add_argument("--file", required=True, help="JSON 文件，- 表示从管道读取")
    sub.add_parser("list", help="列出已登记研究", allow_abbrev=False)
    show = sub.add_parser("show", help="查看单条登记的全部内容", allow_abbrev=False)
    show.add_argument("id")
    impact = sub.add_parser("impact", help="逐件核对依赖，省略编号则核对所有登记", allow_abbrev=False)
    impact.add_argument("id", nargs="?")
    p.set_defaults(handler=run)


def _identifier(value):
    if (not isinstance(value, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", value)
            or PureWindowsPath(value).is_reserved()):
        raise ValueError("id 须以小写字母或数字开头，仅含小写字母、数字、_、-，最多 64 字符")
    return value


def _sha(value, label):
    if not isinstance(value, str) or not HEX.fullmatch(value.lower()):
        raise ValueError(f"{label} 需要完整 SHA-256")
    return value.lower()


def _validate(item, *, saved=False):
    if not isinstance(item, dict) or item.keys() != FIELDS:
        raise ValueError(f"研究登记字段须为 {sorted(FIELDS)}")
    _identifier(item["id"])
    for key in TEXT_FIELDS:
        if not isinstance(item[key], str) or not item[key].strip():
            raise ValueError(f"{key} 须为非空文字")
    if type(item["denominator"]) is not int or item["denominator"] < 1:
        raise ValueError("denominator 须为正整数")
    if item["split"] not in ("development", "validation"):
        raise ValueError("split 须为 development 或 validation")
    item["private_graph_sha256"] = _sha(item["private_graph_sha256"], "private_graph_sha256")
    deps = item["dependencies"]
    if not isinstance(deps, list) or not deps:
        raise ValueError("dependencies 须为非空数组")
    seen = set()
    for i, dep in enumerate(deps):
        label = f"dependencies[{i}]"
        if not isinstance(dep, dict) or dep.keys() not in ({"stage", "path"}, {"stage", "path", "sha256"}):
            raise ValueError(f"{label} 需要 stage、path 和可选的 sha256")
        if dep["stage"] not in STAGES:
            raise ValueError(f"{label}.stage 须为 capture、readout 或 score")
        path = dep["path"]
        if (not isinstance(path, str) or not path or "\\" in path or ":" in path
                or any(ord(c) < 32 or c in '<>"|?*' for c in path)
                or any(not part or part.endswith((" ", ".")) or PureWindowsPath(part).is_reserved()
                       for part in path.split("/"))):
            raise ValueError(f"{label}.path 须为根目录内的相对路径，使用 / 分隔")
        name = os.path.normcase(path)
        if name in seen:
            raise ValueError(f"{label}.path 重复，单文件请声明最早影响阶段")
        seen.add(name)
        if saved or "sha256" in dep:
            dep["sha256"] = _sha(dep.get("sha256"), f"{label}.sha256")


def _input(filename):
    if filename != "-":
        path = Path(filename)
        if not stat.S_ISREG(path.stat().st_mode):
            raise ValueError("--file 需要普通文件")
        return read_json(path, max_size=LIMIT)
    if sys.stdin is None or sys.stdin.isatty():
        raise ValueError("--file - 需要管道输入")
    raw = getattr(sys.stdin, "buffer", sys.stdin).read(LIMIT + 1)
    if len(raw) > LIMIT:
        raise ValueError("研究登记超过 16 MiB")
    return parse_json(raw)


def _dep_digest(source, rel):
    path = below(source, rel)
    if not stat.S_ISREG(path.stat().st_mode):
        raise ValueError("依赖必须是普通文件")
    return digest(path)


def _hash(record):
    return hashlib.sha256(canonical(record).encode("utf-8")).hexdigest()


def _add(args):
    try:
        item = _input(args.file)
    except RecursionError:
        raise ValueError("研究登记嵌套过深") from None
    _validate(item)
    target = below(args.dir, item["id"] + ".json")
    conflict = Problem("study_exists", "研究编号已登记，修改假设须使用新编号", 6, {"id": item["id"]})
    if target.exists():
        raise conflict
    for dep in item["dependencies"]:
        actual = _dep_digest(args.source, dep["path"])
        if dep.get("sha256", actual) != actual:
            raise Problem("dependency_mismatch", "依赖文件与提供的摘要不符", 4,
                          {**dep, "actual_sha256": actual})
        dep["sha256"] = actual
    record = {"schema": 1, "created_at": utc(), "study": item}
    record["record_sha256"] = _hash(record)
    data = (canonical(record) + "\n").encode("utf-8")
    if len(data) > LIMIT:
        raise ValueError("带摘要的研究登记超过 16 MiB")
    args.dir.mkdir(parents=True, exist_ok=True)
    # 同目录先完整落盘，再用硬链接原子发布。目标存在时 link 总会失败。
    with tempfile.NamedTemporaryFile(dir=args.dir, prefix=".pending-", delete_on_close=False) as fp:
        fp.write(data)
        fp.flush()
        os.fsync(fp.fileno())
        fp.close()
        try:
            os.link(fp.name, target)
        except FileExistsError:
            raise conflict from None
    return record


def _load(folder, key):
    path = below(folder, _identifier(key) + ".json")
    if not path.exists():
        raise Problem("study_not_found", "未找到研究编号", 3, {"id": key})
    try:
        if not stat.S_ISREG(path.stat().st_mode):
            raise ValueError("登记必须是普通文件")
        record = read_json(path, max_size=LIMIT)
        if not isinstance(record, dict) or record.keys() != {"schema", "created_at", "study", "record_sha256"}:
            raise ValueError("登记格式有误")
        expected = record.pop("record_sha256")
        if (type(record["schema"]) is not int or record["schema"] != 1
                or not isinstance(record["created_at"], str) or _hash(record) != expected):
            raise ValueError("登记版本或摘要不符")
        _validate(record["study"], saved=True)
        if record["study"]["id"] != key:
            raise ValueError("登记编号与文件名不符")
        return {**record, "record_sha256": expected}
    except (ValueError, RecursionError) as exc:
        raise Problem("study_corrupt", f"登记 {key} 校验失败", 4, {"id": key}) from exc


def _impact(record, source):
    study = record["study"]
    changes = []
    for dep in study["dependencies"]:
        try:
            actual = _dep_digest(source, dep["path"])
        except FileNotFoundError:
            status, actual = "missing", None
        except (Problem, OSError, ValueError):
            status, actual = "unreadable", None
        else:
            if actual == dep["sha256"]:
                continue
            status = "changed"
        changes.append({**dep, "actual_sha256": actual, "status": status})
    affected = {dep["stage"] for dep in changes}
    stages = next((STAGES[i:] for i, stage in enumerate(STAGES) if stage in affected), ())
    return {
        "id": study["id"], "record_sha256": record["record_sha256"],
        "dependency_count": len(study["dependencies"]), "changes": changes,
        "affected_stages": list(stages), "action": ACTIONS[stages[0]] if stages else "none",
    }


def run(args):
    if linked(args.dir):
        raise Problem("unsafe_path", "拒绝使用链接作为登记目录")
    if args.study_action == "add":
        return _add(args)
    if args.study_action == "show":
        return _load(args.dir, args.id)
    if args.study_action == "impact" and args.id is not None:
        ids = [args.id]
    else:
        ids = sorted(p.stem for p in args.dir.iterdir() if p.suffix == ".json") \
            if args.dir.exists() else []
    rows = []
    for key in ids:
        record = _load(args.dir, key)
        if args.study_action == "impact":
            rows.append(_impact(record, args.source))
        else:
            study = record["study"]
            rows.append({"id": key, "hypothesis": study["hypothesis"], "split": study["split"],
                         "created_at": record["created_at"], "record_sha256": record["record_sha256"]})
    return {"count": len(rows), "studies": rows}
