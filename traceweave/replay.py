"""只读复算已评分开发池。只比较提议，不读私图或计算命中率。"""

import ast
import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace

from .common import CACHE, MODELS, SOURCE, Problem, below, canonical, parse_json, sha_prefix


MED = "研究主线/复核/同段分工复验/预织局部网/raw/scale/follow/revisit/mediation"
RUNS = "20261224/follow/revisit/mediation/old/runs_old"
SCORED = "5edf695b87f8452c4133ea88ef99cc6eb80fd557996858808541df04040ebb1f"
METHODS = ("near", "content", "syntax", "parallel", "native", "h12", "hend", "hidden", "geo")
DEFAULT_SHA = "01152c527507"
ROLLUP = "a960a956aa01101c901a4b5573602b5fbbae842b368959903be65fb214407fe9"


def register(subparsers):
    p = subparsers.add_parser(
        "replay", help="离线复算旧池单窗或全池排名",
        description="核对旧池封印，用已封词片和偏移重放 locate.py。只报告排名一致性，不评分。",
        allow_abbrev=False,
    )
    p.add_argument("--source", type=Path, default=SOURCE, help="研究根目录，默认仓库旁的 OpenO1")
    p.add_argument("--cache", type=Path, default=CACHE, help="采集缓存根目录，默认 D:/OpenO1-research")
    selection = p.add_mutually_exclusive_group()
    selection.add_argument("--sha", default=DEFAULT_SHA, help=f"输入 SHA-256 前缀，默认 {DEFAULT_SHA}")
    selection.add_argument("--all", action="store_true", help="逐窗复算已评分旧池的全部排名，缺任一文件即失败")
    p.add_argument("--model", choices=MODELS, help="只验此模型，默认四个模型")
    p.set_defaults(handler=run)


def _require(ok, stage, **detail):
    if not ok:
        raise Problem("integrity", f"回放核验失败，{stage}", 4, {"stage": stage, **detail})


def _bytes(root, rel, digest):
    # 校验、解析和运行共用同一份字节，不再按路径导入或重开。
    data = below(root, rel).read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    _require(actual == digest, "文件摘要不符", file=rel, expected=digest, actual=actual)
    return data


def _read(root, rel, digest):
    return parse_json(_bytes(root, rel, digest))


def _open_pool(med):
    old = below(med, "old")
    scored = _read(old, "scored.json", SCORED)
    blind = _read(old, "blind.json", scored["blind"])
    states = _read(old, "states.json", blind["states"])
    lock = _read(old, "forward.json", blind["lock"])["lock"]
    plan = _read(old, "plan.json", scored["plan"])
    criteria = _read(old, "criteria.json", scored["criterion"])["pins"]
    _require(scored["development"] is True and lock["batch"] == plan["batch"] == "old"
             and lock["plan"] == states["plan"] == scored["plan"], "旧池计划不符")
    _require(all(set(m["models"]) == set(MODELS) for m in (blind, states, lock))
             and all(sorted(m["files"]) == plan["order"] for m in states["models"].values()),
             "模型或窗口集合不符")
    _require(states["adapter"] == lock["code"]["decisions/collect_states.py"]
             and all(lock["code"][k] == v for k, v in states["pins"].items())
             and lock["scripts"] == {k: criteria[k] for k in ("surface.py", "locate.py")},
             "采集或提议代码登记不符")
    return plan["order"], blind, states, lock


def _native(cache, key, model, state, lock):
    """从 states 追到采集任务、单窗收据和两个原生文件。"""
    folder = below(cache, f"{RUNS}/{model}")
    done = _read(folder, "r1.done.json", state["logs"]["r1.done.json"])
    pin = lock["models"][model]
    _require(done["rc"] == 0 and done["group"] == "old" and done["model"] == model
             and done["pin"] == pin and key in done["inputs"]
             and done["before"][f"text/{key}.txt"] == key
             and done["worker"] == done["before"]["record.py"] == lock["code"]["record.py"]
             and done["launcher"] == lock["code"]["pool.py"]
             and done["ops"] == lock["code"]["operations.md"], "采集记录不符", model=model)
    receipt = _read(folder, f"{key}/receipt.json", done["receipts"][key])
    files = state["files"][key]
    _require(receipt["weight"] == pin["expected_sha256"] and receipt["model"] == model
             and receipt["sha"] == key and receipt["files"] == files
             and set(files) == {"output.json", "observations.npz"}, "单窗采集收据不符", model=model)
    data = {name: _bytes(folder, f"{key}/{name}", digest) for name, digest in files.items()}
    out = parse_json(data["output.json"])
    _require(receipt["size"] == len(out["ids"]) == len(out["offsets"]) == len(out["logp"]) + 1,
             "原生词片、偏移或概率长度不符", model=model)
    return data, out


def _proposal(old, key, model, blind, state, lock):
    """沿盲提议封印反查本次进程的代码、分词器标识、输入和输出。"""
    item = blind["models"][model]
    folder = below(old, f"blind/{model}")
    seal = _read(folder, "seal.json", item["seal"])
    _require(seal == {"tag": item["tag"], "receipt": item["receipt"]}, "提议封印不符", model=model)
    job = below(folder, seal["tag"])
    done = _read(job, "done.json", seal["receipt"])
    start = _read(job, "start.json", done["start"])
    pin = {"lock": blind["lock"], "observations": blind["states"], "model": model}
    _require(done["rc"] == 0 and done["stop"] is None and start["pin"] == pin
             and start["entry"] == "locate.py" and start["args"] == [model],
             "提议运行记录不符", model=model)
    files = {"input.txt": key, **state["files"][key]}
    inputs = {**lock["scripts"], "tokenizer.json": lock["models"][model]["tokenizer"],
              **{f"data/{key}/{name}": digest for name, digest in files.items()}}
    _require(all(start["inputs"][k] == v for k, v in inputs.items()), "提议输入不符", model=model)
    name = key + ".json"
    digest = done["outputs"][name]
    return _read(job, name, digest), digest


def _process(med, scripts):
    """只加载已封函数。跳过 locate 的全局路径修改、审计钩子、分词器导入及命令入口。"""
    surface = _bytes(med, "surface.py", scripts["surface.py"])
    locate = _bytes(med, "locate.py", scripts["locate.py"])
    try:
        import numpy as np
    except ImportError as exc:
        raise OSError("回放需要 NumPy，请安装 requirements-test.txt 中的依赖") from exc

    sf = SimpleNamespace()
    exec(compile(surface, "surface.py", "exec", optimize=0), vars(sf))
    tree = ast.parse(locate, filename="locate.py")
    tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    scope = dict(np=np, sf=sf, hashlib=hashlib, json=json)
    # 即使调用进程使用 -O，也保留封存算法内部的断言。
    exec(compile(tree, "locate.py", "exec", optimize=0), scope)
    return scope["process"]


class _File(io.BytesIO):
    read_bytes = io.BytesIO.getvalue


class _Window:
    """为原 process 的路径和 encode 接口提供仅内存、已验过摘要的输入。"""

    def __init__(self, key, data, out):
        self.name, self.data, self.out = key, data, out

    def __truediv__(self, name):
        return _File(self.data[name])

    def encode(self, text, *, add_special_tokens):
        # 复用原始记录，不能据此声称重新核验了分词器。
        _require(not add_special_tokens and text.encode() == self.data["input.txt"], "输入不符")
        return SimpleNamespace(ids=self.out["ids"], offsets=self.out["offsets"])


def _compare(actual, frozen, model):
    # JSON 规范化只统一元组和数组表示。核对全部词、字符位置、词片跨度、并列和完整名次。
    _require(canonical(actual) == canonical(frozen), "重算结果与盲提议不符", model=model)
    ranks = actual["ranks"]
    words, nums = actual["words"], actual["locations"]
    _require(len(ranks) == (len(nums) if words else 0)
             and all(set(row) == set(METHODS) and all(
                 len(roles) == 3 and all(len(r) == len(words) for r in roles)
                 for roles in row.values()) for row in ranks), "排名维度不符", model=model)
    # 只比较中介角色的首位集合。没有前置词的数字不计入分母。
    eligible = agreement = 0
    for (start, _), row in zip(nums, ranks):
        prior = [i for i, (_, end, _) in enumerate(words) if end <= start]
        if prior:
            eligible += 1
            agreement += row["hidden"][1][prior[-1]] == 0
    return dict(model=model, tokens=actual["n"], words=len(words), decimals=len(nums),
                rank_lists=len(ranks) * 3 * len(METHODS), rankings_equal=True,
                preceding_word={"eligible": eligible, "hidden_mediator_top_tie_inclusive": agreement})


def _one(key, models, old, cache, blind, states, lock, process):
    raw = _bytes(old, f"text/{key}.txt", key)
    results = []
    for model in models:
        state = states["models"][model]
        frozen, digest = _proposal(old, key, model, blind, state, lock)
        data, out = _native(cache, key, model, state, lock)
        data["input.txt"] = raw
        window = _Window(key, data, out)
        try:
            actual = process(window, window, model)
        except (AssertionError, ValueError, IndexError, KeyError, ArithmeticError) as exc:
            raise Problem("integrity", "封存输入不能重放", 4, {"model": model}) from exc
        row = _compare(actual, frozen, model)
        row.update(proposal_sha256=digest, observations_sha256=state["files"][key]["observations.npz"],
                   output_sha256=state["files"][key]["output.json"],
                   weight_sha256=lock["models"][model]["expected_sha256"])
        results.append(row)
    return dict(pool="mediation/old", input_sha256=key, scored_sha256=SCORED,
                forward_calls=0, tokenization="sealed_ids_offsets", methods=list(METHODS),
                rank_lists=sum(row["rank_lists"] for row in results), models=results,
                comparison="最近一个已结束的英文词是否在 hidden 中介首位集合内，含并列。未对私图评分。")


def run(args):
    prefix = None if args.all else sha_prefix(args.sha)
    if args.model is not None and args.model not in MODELS:
        raise ValueError("不支持的旧池模型")
    models = (args.model,) if args.model is not None else MODELS
    med = below(Path(args.source), MED)
    old = below(med, "old")
    keys, blind, states, lock = _open_pool(med)
    if prefix is not None:
        keys = [k for k in keys if k.startswith(prefix)]
        if len(keys) != 1:
            raise ValueError(f"旧池匹配 {len(keys)} 个输入，请指定唯一的 SHA-256 前缀")
    process = _process(med, lock["scripts"])
    cache = Path(args.cache)
    if not args.all:
        return _one(keys[0], models, old, cache, blind, states, lock, process)
    _require(len(keys) > 0 and keys == sorted(set(keys)), "旧池顺序或去重不符")
    total = 0
    summary = hashlib.sha256()
    for i, key in enumerate(keys):
        try:
            result = _one(key, models, old, cache, blind, states, lock, process)
        except Problem as exc:
            raise Problem(exc.code, str(exc), exc.exit_code,
                          {"input": key, "finished": i, "cause": exc.detail}) from exc
        except FileNotFoundError as exc:
            raise Problem("not_found", "全池回放缺少原件", 3,
                          {"input": key, "finished": i, "file": exc.filename}) from exc
        total += result["rank_lists"]
        row = dict(input=key, rank_lists=result["rank_lists"], models=len(models), forward_calls=0)
        summary.update((canonical(row) + "\n").encode())
    sig = summary.hexdigest()
    if models == MODELS:
        _require(sig == ROLLUP, "全池逐窗计数摘要不符", got=sig)
    return dict(pool="mediation/old", windows=len(keys), models=list(models), observations=len(keys)*len(models),
                rank_lists=total, forward_calls=0, rankings_equal=True, scored_sha256=SCORED,
                tokenization="sealed_ids_offsets", methods=list(METHODS), counts_sha256=sig,
                counts_pinned=models == MODELS, comparison="只核各窗完整提议与计数，未对私图评分。")
