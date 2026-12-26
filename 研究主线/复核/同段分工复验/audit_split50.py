"""拆票复算的独立验收。只需标准库，不导入复算程序，也不读原文或盲评。

默认读两批封存输入。--inputs DIR 可改读同封存的四份别名副本。
--check DIR 从 DIR 读取 pairs.json、blocks.json、test.json，不写文件。
--make FILE 在全部计算通过后独占新建 JSON。每个非跳过段给出精确可行区间
及界限或失败证据。分歧行的 signs 字符按各组 labels 排列，0 表示容差内。
"""
import argparse
import ast
from bisect import bisect_left
from collections import Counter, defaultdict
from fractions import Fraction as F
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
import zipfile

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / "一段里的不同用处"
HELD = {"h4", "h5", "h7", "i4", "i5", "i7", "t5", "t6"}
TEXT = ("Sym", "BM", "Chr", "Mini")
Q = ("qwen0", "qwen12")
MID = ("qwen12", "dec12", "bloom12", "smol16")
FUSED = ("T", "Tqwen0", "Tqwen12")
LABELS = TEXT + ("T",) + Q + FUSED[1:]
GROUPS = ("develop", "held", "new")
STATES = ("dominated", "equal", "conflict", "feasible", "skipped")
EPS = F(1, 10**8)


def require(ok, where, *detail):
    if not ok:
        raise ValueError(f"{where}: {detail!r}")


def unique(entries):
    obj = dict(entries)
    require(len(obj) == len(entries), "JSON 重复键", [k for k, _ in entries][:10])
    return obj


def load(path):
    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def inputs(folder):
    paths, hashes = {}, {}
    for prefix, home, matrix, seal in (
        ("old", OLD, "相同输入/fixed.npz", "相同输入封存.json"),
        ("new", ROOT, "全体提议/combined.npz", "全体提议封存.json"),
    ):
        for ext, rel, manifest in (
            ("npz", matrix, seal), ("json", "answers.json", "材料封存.json")
        ):
            name = f"{prefix}.{ext}"
            path = folder / name if folder else home / rel
            h = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(65536), b""):
                    h.update(chunk)
            expected = load(home / manifest)["files"][rel]
            require(h.hexdigest() == expected, "封存散列不符", name, h.hexdigest(), expected)
            paths[name], hashes[name] = path, h.hexdigest()
    return paths, hashes


def matrix(z, code, name, n, m):
    key = f"{code}_b_{name}.npy"
    with z.open(key) as stream:
        require(stream.read(6) == b"\x93NUMPY", key, "npy 标记")
        ver = stream.read(2)
        require(ver in (b"\1\0", b"\2\0", b"\3\0"), key, ver)
        length = int.from_bytes(stream.read(2 if ver[0] == 1 else 4), "little")
        require(0 < length <= 65536, key, length)
        head = ast.literal_eval(stream.read(length).decode("utf-8" if ver[0] == 3 else "latin1"))
        require(head["shape"] == (n, m) and head["descr"] == "<f8"
                and head["fortran_order"] is False, key, head)
        buf = stream.read()
        require(len(buf) == n * m * 8, key, len(buf), n, m)
        xs = struct.unpack(f"<{n*m}d", buf)
        require(all(map(math.isfinite, xs)), key, "非有限格分")
        return xs


def votes(xs):
    # 整篇所有行列共用一个秩池。左边界保留恰好等于 x - 1e-8 的格。
    ordered = sorted(xs)
    n = len(xs)
    by_rank = {}
    out = []
    for x in xs:
        rank = n - bisect_left(ordered, x - 1e-8)
        if rank not in by_rank:
            by_rank[rank] = F(1, 12 + rank)
        out.append(by_rank[rank])
    return out


def build(z, code, labels, n, m, summary):
    tables = {k: votes(matrix(z, code, k, n, m)) for k in labels if k not in FUSED}
    for k in FUSED:
        raw = matrix(z, code, k, n, m)
        components = TEXT if k == "T" else ("T", k[1:])
        values = [sum(parts) for parts in zip(*(tables[t] for t in components))]
        for pos, (v, saved) in enumerate(zip(values, raw)):
            err = abs(float(v) - saved)
            require(err <= 1e-12, "融合格不符", code, k, divmod(pos, m), str(v), saved, err)
            summary["max_diff"] = max(summary["max_diff"], err)
        summary["cells"] += len(raw)
        tables[k] = values
    return tables


def arrangements(actual):
    # 从排序多重集逐一取字典序后继，没有给相同列的副本编号。
    seq = sorted(actual)
    while True:
        yield tuple(seq)
        k = len(seq) - 2
        while k >= 0 and seq[k] >= seq[k+1]:
            k -= 1
        if k < 0:
            return
        end = len(seq) - 1
        while seq[end] <= seq[k]:
            end -= 1
        seq[k], seq[end] = seq[end], seq[k]
        seq[k+1:] = reversed(seq[k+1:])


def multiplicity(actual):
    n, count = 0, 1
    for size in Counter(actual).values():
        n += size
        count *= math.comb(n, size)
    return count


def evidence(row):
    seq, dx, dy = row
    return {"seq": list(seq), "dx": str(dx), "dy": str(dy)}


def value(row, t):
    _, dx, dy = row
    return dy + t * (dx - dy)


def wins(rows, t):
    return 0 <= t <= 1 and all(value(r, t) > 0 for r in rows)


def root(row):
    return row[2] / (row[2] - row[1])


def classify(rows):
    """按全部根切分 [0,1]，每个开段只需取一个内点。另核边界处是否可取。"""
    cuts = {F(0), F(1)}
    for r in rows:
        if r[1] != r[2] and 0 < root(r) < 1:
            cuts.add(root(r))
    cuts = sorted(cuts)
    at = [wins(rows, t) for t in cuts]
    inside = [wins(rows, (a+b)/2) for a, b in zip(cuts, cuts[1:])]
    if any(inside):
        left = inside.index(True)
        right = len(inside) - inside[::-1].index(True)
        lo, hi = cuts[left], cuts[right]
        require(all(inside[left:right]) and all(at[left+1:right])
                and not any(at[:left]) and not any(at[right+1:]), "非连续可行域", cuts)
        t = (lo + hi) / 2
        require(wins(rows, t), "区间中点不可行", t)
        proof = []
        for bound, included in ((lo, at[left]), (hi, at[right])):
            if not included:
                limiting = next(r for r in rows if value(r, bound) == 0)
                proof.append(evidence(limiting))
        return dict(status="feasible", interval=[str(lo), str(hi)],
                    closed=[at[left], at[right]], t=str(t), proof=proof)
    require(not any(at), "严格解孤立", cuts, at)
    for status in ("dominated", "equal"):
        for r in rows:
            x, y = r[1:]
            if x <= 0 and y <= 0 and ((x == y == 0) == (status == "equal")):
                return dict(status=status, interval=None, proof=[evidence(r)])

    # 单条约束都能过。找两条要求 t 严格大于、严格小于的互斥约束。
    lower = max((r for r in rows if r[1] > 0 >= r[2]), key=root)
    upper = min((r for r in rows if r[2] > 0 >= r[1]), key=root)
    require(0 <= root(upper) <= root(lower) <= 1, "冲突证据无效", lower, upper)
    return dict(status="conflict", interval=None, must_gt=str(root(lower)),
                must_lt=str(root(upper)), proof=[evidence(lower), evidence(upper)])


def block(group, code, p, sites, actual, tables, m):
    count = multiplicity(actual)
    info = dict(group=group, doc=code, p=p, sites=sites, actual=list(actual), count=count)
    if count > 24:
        return dict(info, status="skipped"), []
    other = []
    for seq in arrangements(actual):
        if seq == actual:
            continue
        require(Counter(seq) == Counter(actual), "列重数改变", code, p, seq)
        diffs = []
        for method in ("T", "qwen12"):
            tab = tables[method]
            diffs.append(sum(tab[i*m+a] - tab[i*m+b] for i, a, b in zip(sites, actual, seq)))
        other.append((seq, *diffs))
    require(len({s for s, _, _ in other}) == len(other) == count-1, "枚举数", code, p, count)
    info.update(classify(other))
    return info, other


def number(v):
    return type(v) in (int, float) and math.isfinite(v)


def match(got, expected, tag):
    # JSON 中 true 与 1、浮点列号与整数列号不能混用。
    if type(expected) is list:
        require(type(got) is list and len(got) == len(expected), tag, got, expected)
        for i, (a, b) in enumerate(zip(got, expected)):
            match(a, b, (tag, i))
    elif type(expected) is dict:
        require(type(got) is dict and got.keys() == expected.keys(), tag, got, expected)
        for k, v in expected.items():
            match(got[k], v, (tag, k))
    else:
        require(type(got) is type(expected) and got == expected, tag, got, expected)


def index(rows, fields, tag):
    require(type(rows) is list, tag, "应为行列表")
    out = {}
    for item in rows:
        key = tuple(item[k] for k in fields)
        require(key not in out, tag, "重复", key)
        out[key] = item
    return out


def take(items, key, tag):
    require(key in items, tag, "缺少", key)
    return items.pop(key)


def check_pair(items, meta, signs, gap):
    key = (meta["group"], meta["doc"], meta["i"], meta["j"])
    row = take(items, key, "pairs")
    for k, v in meta.items():
        match(row[k], v, (key, k))
    match(row["sign"], signs, (key, "sign"))
    require(row["gap"].keys() == gap.keys(), key, "gap 方法不全", list(row["gap"]))
    for k, v in gap.items():
        got = row["gap"][k]
        require(number(got) and got == float(v), key, k, "gap", got, float(v), str(v))


def check_block(items, info, other):
    key = (info["group"], info["doc"], info["p"])
    row = take(items, key, "blocks")
    for k in ("group", "doc", "p", "sites", "actual", "count", "status"):
        match(row[k], info[k], (key, k))
    if info["status"] == "skipped":
        match(row, info, key)
        return
    require(type(row["alt"]) is list, key, "alt 应为列表")
    alternatives = {}
    for r in row["alt"]:
        seq = tuple(r["seq"])
        require(seq not in alternatives, key, "重复排列", seq)
        alternatives[seq] = r
    for seq, dx, dy in other:
        item = take(alternatives, seq, key)
        match(item["seq"], list(seq), (key, "seq"))
        for k, v in (("dx", dx), ("dy", dy)):
            require(type(item[k]) is str and F(item[k]) == v, key, seq, k, item[k], str(v))
    require(not alternatives, key, "多余排列", list(alternatives)[:3])
    if info["status"] == "feasible":
        raw = row["t"]
        require(type(raw) in (str, int), key, "t 须为精确有理数", raw)
        t = F(raw)
        require(wins(other, t), key, "t 不可行", str(t), info)
    else:
        require(row.get("t") is None, key, "失败段给出了 t", row.get("t"))
    # 原交付只要求一个 t。若额外声明了同名的精确区间，也须一致。
    for k in ("interval", "closed"):
        if k in row:
            match(row[k], info.get(k), (key, k))


def check_summary(got, want):
    for k in ("sha256", "cells"):
        match(got[k], want[k], ("test", k))
    err = got["max_diff"]
    require(number(err) and 0 <= err <= 1e-12 and abs(err - want["max_diff"]) <= 1e-15,
            "test max_diff", err, want["max_diff"])
    require(got["groups"].keys() == want["groups"].keys(), "test 分组", list(got["groups"]))
    for group, counters in want["groups"].items():
        reported = got["groups"][group]
        for k, v in counters.items():
            if k == "blocks":
                require(set(reported[k]) <= set(STATES), group, "未知状态", list(reported[k]))
                match({s: reported[k].get(s, 0) for s in STATES}, v, (group, k))
            else:
                match(reported[k], v, (group, k))


def blank(group):
    result = dict(pairs=0, neg3=0, neg5=0, neg6=0, blocks=dict.fromkeys(STATES, 0))
    if group != "new":
        result["neg4mid"] = 0
    return result


def process_doc(z, code, doc, group, output, checks):
    slots, m = doc["slots"], doc["m"]
    labels = output["labels"][group]
    totals = output["test"]["groups"][group]
    checks_by_method = dict(neg3=FUSED, neg5=FUSED+Q, neg6=TEXT+Q)
    if group != "new":
        checks_by_method["neg4mid"] = MID
    tab = build(z, code, labels, len(slots), m, output["test"])
    by_p = defaultdict(list)
    for pos, slot in enumerate(slots):
        require(type(slot["j"]) is int and type(slot["risk"]) is bool,
                code, pos, "列号或 risk 类型错误")
        by_p[slot["p"]].append(pos)
    for p, sites in by_p.items():
        actual = tuple(slots[i]["j"] for i in sites)
        if len(set(actual)) > 1 and all(0 <= v < m for v in actual):
            info, other = block(group, code, p, sites, actual, tab, m)
            if checks is not None:
                check_block(checks[1], info, other)
            totals["blocks"][info["status"]] += 1
            output["blocks"].append(info)
        for pos, j in enumerate(sites):
            b = slots[j]["j"]
            if slots[j]["risk"] or not 0 <= b < m:
                continue
            for i in sites[:pos]:
                a = slots[i]["j"]
                if (a == b or not 0 <= a < m or slots[i]["risk"]
                        or slots[j]["at"] - slots[i]["at"] < 8):
                    continue
                meta = dict(group=group, doc=code, p=p, i=i, j=j, a=a, b=b)
                gap = {k: (v[i*m+a] - v[i*m+b]) - (v[j*m+a] - v[j*m+b])
                       for k, v in tab.items()}
                signs = {k: int(v > EPS) - int(v < -EPS) for k, v in gap.items()}
                if checks is not None:
                    check_pair(checks[0], meta, signs, gap)
                totals["pairs"] += 1
                for name, methods in checks_by_method.items():
                    totals[name] += int(all(signs[k] == -1 for k in methods))
                # 保留分歧、弱差和整组反向的行。只有全正行省略明细。
                mark = "".join("-0+"[signs[k]+1] for k in labels)
                output["patterns"][group][mark] += 1
                if set(mark) != {"+"}:
                    output["exceptions"].append(dict(meta, signs=mark,
                                                     gaps=[str(gap[k]) for k in labels]))


def run(args):
    paths, hashes = inputs(args.inputs)
    checks = None
    if args.check:
        external = load(args.check / "test.json")
        match(external["sha256"], hashes, "test sha256")
        checks = (index(load(args.check / "pairs.json"), ("group", "doc", "i", "j"), "pairs"),
                  index(load(args.check / "blocks.json"), ("group", "doc", "p"), "blocks"))
    test = dict(sha256=hashes, cells=0, max_diff=0.0, groups={g: blank(g) for g in GROUPS})
    labels = {g: list(LABELS + (() if g == "new" else MID[1:])) for g in GROUPS}
    output = dict(test=test, labels=labels, patterns={g: Counter() for g in GROUPS},
                  exceptions=[], blocks=[])
    for batch, n in (("old", 17), ("new", 33)):
        docs = load(paths[batch+".json"])
        require(len(docs) == n, batch, "篇数不符", len(docs))
        if batch == "old":
            require(HELD < set(docs), "留出篇目不全", sorted(HELD-set(docs)))
        with zipfile.ZipFile(paths[batch+".npz"]) as z:
            names = z.namelist()
            require(len(names) == len(set(names)), batch, "重复矩阵名")
            for code, doc in docs.items():
                group = "new" if batch == "new" else "held" if code in HELD else "develop"
                process_doc(z, code, doc, group, output, checks)
    if checks is not None:
        for name, left in zip(("pairs", "blocks"), checks):
            require(not left, name, "多余条目", list(left)[:4])
        check_summary(external, test)
    return output


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--make", type=Path, metavar="FILE")
    mode.add_argument("--check", type=Path, metavar="DIR")
    cli.add_argument("--inputs", type=Path, metavar="DIR")
    args = cli.parse_args()
    if args.make:
        require(not args.make.exists(), "拒绝覆盖", str(args.make))
    result = run(args)
    if args.make:
        with args.make.open("x", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            f.write("\n")
    print(json.dumps(result["test"], ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, TypeError, KeyError, IndexError, OSError, ZeroDivisionError,
            OverflowError, SyntaxError, zipfile.BadZipFile, struct.error) as error:
        print(f"验收失败 {type(error).__name__} {error}", file=sys.stderr)
        sys.exit(1)
