"""只读正文、原生词表和句法模型。候选不读取计算记录。原次序与可移动名次一起封存。"""

import argparse
import json
from itertools import combinations
from math import log1p
from pathlib import Path
from time import perf_counter

from pair_roles import make_frames, compatible_rates, denominators
from prepare_pair_article import TOK, write_json
from propose_two_uses import UD, digest

LIMIT = 3
WINDOW = 24
TOL = 1e-4
BASES = ("log", "square", "sentence", "jaccard")


def units(f):
    return {n["unit"] for n in f["nums"] if n["unit"]}


def source_pool(frames, ratios, text):
    pools = []
    for i, f in enumerate(frames):
        pool = []
        values = {
            tuple(x[side][1]) for x in ratios.get(i, []) for side in ("lhs", "rhs")
        }
        tags = {text[slice(*p)].lower() for p in f["refs"]}
        for j, g in enumerate(frames):
            if j == i:
                continue
            overlap = set(f["words"]) & set(g["words"])
            reference = bool(tags & {text[slice(*p)].lower() for p in g["refs"]})
            same = f["section"] == g["section"]
            deictic = bool(f["pointers"]) and g["sentence"] == f["sentence"] - 1
            group = len(set(f["names"]) & set(g["names"]))
            local = same and (g["heading"] or abs(f["sentence"] - g["sentence"]) <= 1)
            for k, h in enumerate(g["heads"]):
                operand = tuple(h["span"]) in values
                if not (overlap or reference or group or deictic or local or operand):
                    continue
                direct = h["name"] in f["words"]
                distance = abs(f["span"][0] - h["span"][0])
                score = [
                    int(operand),
                    int(reference),
                    int(direct),
                    group,
                    int(deictic),
                    len(overlap),
                    int(same),
                    int(bool(g["ops"])),
                    int(h["dep"] != "number"),
                    -distance,
                ]
                pool.append(dict(at=[j, k], key=score))
        pool.sort(key=lambda e: ([-k for k in e["key"]], e["at"]))
        pools.append(pool)
    return pools


def token_end(offsets, text, span):
    lo, k = span
    while k > lo and not text[k - 1].isalnum():
        k -= 1
    if k <= lo:
        return None
    return next(
        (
            i
            for i in range(len(offsets) - 1, -1, -1)
            if offsets[i][0] <= k - 1 < offsets[i][1]
        ),
        None,
    )


def jaccard(a, b):
    u = set(a) | set(b)
    return len(set(a) & set(b)) / len(u) if u else 0.0


def contrast(grid):
    return (grid[0][0] - grid[0][1]) - (grid[1][0] - grid[1][1])


def simple(frames, receivers, sources, pos):
    methods = {}
    for key in (*BASES, "linear"):
        grid = []
        for r, rp in zip(receivers, pos[:2], strict=True):
            row = []
            for (i, _), ip in zip(sources, pos[2:], strict=True):
                d = rp - ip
                assert d > 0
                row.append(
                    {
                        "log": -log1p(d),
                        "square": -(d**2),
                        "linear": -d,
                        "sentence": int(frames[r]["sentence"] == frames[i]["sentence"]),
                        "jaccard": jaccard(frames[r]["raw"], frames[i]["raw"]),
                    }[key]
                )
            grid.append(row)
        methods[key] = contrast(grid)
    assert methods.pop("linear") == 0
    return methods


def compatible(f, g):
    mismatch = g["names"] and f["names"] and not set(f["names"]) & set(g["names"])
    return not mismatch and not (
        units(f) and units(g) and units(f).isdisjoint(units(g))
    )


def plan_pair(fs, pools, a, b):
    """两侧保留完整池。第一可交换对必须在两侧都出现，正文前后次序不作硬筛。"""
    left = [x for x in pools[a] if x["at"][0] != b]
    right = [x for x in pools[b] if x["at"][0] != a]
    rank_r = {tuple(x["at"]): idx for idx, x in enumerate(right)}
    common = [
        (k, rank_r[tuple(v["at"])], v["at"])
        for k, v in enumerate(left)
        if tuple(v["at"]) in rank_r
        and all(compatible(fs[recv], fs[v["at"][0]]) for recv in (a, b))
    ]
    best = None
    # 对每个第一来源，只需要另侧排在最前且来源分句不同的一项。
    prefer = sorted(common, key=lambda x: x[1])
    if common:
        first = prefer[0]
        second = next((v for v in prefer if v[2][0] != first[2][0]), None)
        for j, v, s in common:
            other = first if s[0] != first[2][0] else second
            if other is None:
                continue
            u, k, t = other
            key = (j + k, max(j, k), u + v, s, t)
            if best is None or key < best:
                best = key
    switch = None if best is None else [best[-2], best[-1]]
    selected = [side[0]["at"] if side else None for side in (left, right)]
    refs = sum(bool(side and side[0]["key"][1]) for side in (left, right))
    # 能提出可定位的数值变动或同名引用更正。这里判断有机会查，不能当作已经证实。
    distinct = all(selected) and selected[0][0] != selected[1][0]
    consequence = distinct and all(
        side[0]["key"][0] or side[0]["key"][1] or fs[side[0]["at"][0]]["nums"]
        for side in (left, right)
    )
    return selected, switch, refs, int(consequence)


def eligibility(fs, ratios, pair, selected, swap):
    a, b = [fs[k] for k in pair]
    if any(f["flag_same_name"] for f in (a, b)):
        return "same-name-needs-scope"
    if not all(
        f["fields"]["direction"] or set(f["ops"]) & {"association", "test", "quotient"}
        for f in (a, b)
    ):
        return "no-comparison-pair"
    if any(k in ratios for k in pair):
        return "formula"
    if not all(selected):
        return "missing"
    if not swap:
        return "no-swap"
    for k, (i, _) in zip(pair, swap, strict=True):
        f = fs[k]
        if fs[i]["span"][1] > a["span"][0]:
            return "late"
        if f["refs"] or f["rate"] is not None or f["unresolved"]:
            return "specific-or-unclear"
        assert all(compatible(f, fs[j]) for j, _ in swap)
    return "check"


def candidates(fs, pools, ratios):
    keep = [
        i
        for i, f in enumerate(fs)
        if not f["heading"] and (f["words"] or f["nums"] or f["pointers"])
    ]
    result = []
    for i, j in combinations(keep, 2):
        a, b = fs[i], fs[j]
        fields = [k for k, x in a["fields"].items() if x and b["fields"][k]]
        first, swap, refs, con = plan_pair(fs, pools, i, j)
        anchors = sum(
            len(x & y)
            for x, y in [
                ({h["name"] for h in a["heads"]}, {h["name"] for h in b["heads"]}),
                (units(a), units(b)),
                (set(a["names"]), set(b["names"])),
            ]
        )
        distance = (
            b["span"][0]
            - a["span"][1]
            + sum(
                abs(f["span"][0] - fs[src[0]]["heads"][src[1]]["span"][0])
                for f, src in zip((a, b), first, strict=True)
                if src
            )
        )
        key = [-len(fields), -con, -refs, -anchors, distance, *a["span"], *b["span"]]
        status = eligibility(fs, ratios, [i, j], first, swap)
        result.append(
            dict(
                pair=[i, j],
                fields=fields,
                first=first,
                switch=swap,
                key=key,
                status=status,
                repeat=len(set(a["raw"]) & set(b["raw"])),
                near=b["span"][0] - a["span"][1],
            )
        )
    return sorted(result, key=lambda c: c["key"])


def positions(cs, fs, offsets, text):
    for index, c in enumerate(cs):
        if c["status"] != "check":
            continue
        if index >= WINDOW:
            c["status"] = "outside"
            continue
        spans = [fs[i]["span"] for i in c["pair"]] + [
            fs[i]["heads"][k]["span"] for i, k in c["switch"]
        ]
        pos = [token_end(offsets, text, p) for p in spans]
        if None in pos or len(set(pos)) < 4 or max(pos[2:]) >= min(pos[:2]):
            c["status"] = "token-boundary"
            continue
        c["status"] = "movable"
        c["positions"] = pos
        c["controls"] = simple(fs, c["pair"], c["switch"], pos)


def blocks(cs):
    groups = {}
    for k, c in enumerate(cs[:WINDOW]):
        if c["status"] == "movable":
            groups.setdefault(tuple(c["key"][:2]), []).append(k)
    return list(groups.values())


def preference(v):
    return 0 if abs(v) <= TOL else (1 if v > 0 else -1)


def reorder(cs, scores):
    """名次零起。每级只能占自己原来的可动位置，小于阈值视作并列。"""
    order = list(range(len(cs)))
    for group in blocks(cs):
        ranked = sorted(
            group, key=lambda j: (-abs(scores[j]) if preference(scores[j]) else 0, j)
        )
        for k, v in zip(group, ranked, strict=True):
            order[k] = v
    return order[:LIMIT]


def propose(doc, model, tokenizer):
    from tokenizers import Tokenizer

    assert digest(tokenizer) == TOK
    text = "\n".join(doc["text"])
    enc = Tokenizer.from_file(str(tokenizer)).encode(text, add_special_tokens=False)
    assert len(doc["text"]) <= 32 and len(enc.ids) <= 1536
    parts, fs = make_frames(doc, model)
    ratios = compatible_rates(fs)
    pools = source_pool(fs, ratios, text)
    cs = candidates(fs, pools, ratios)
    positions(cs, fs, enc.offsets, text)
    ranks = {
        "text": list(range(min(LIMIT, len(cs)))),
        "near": sorted(range(len(cs)), key=lambda k: (cs[k]["near"], cs[k]["pair"]))[
            :LIMIT
        ],
        "words": sorted(
            range(len(cs)), key=lambda k: (-cs[k]["repeat"], cs[k]["pair"])
        )[:LIMIT],
    }
    for key in BASES:
        ranks[key] = reorder(
            cs,
            {
                k: c["controls"][key]
                for k, c in enumerate(cs)
                if c["status"] == "movable"
            },
        )
    return dict(
        ud=UD,
        tok=TOK,
        parts=parts,
        frames=fs,
        ratios=ratios,
        independently_allowed_denominators=denominators(),
        sources=pools,
        candidates=cs,
        blocks=blocks(cs),
        ranks=ranks,
        meaning=dict(
            first="每侧排序首项。两地址共用只提议复用同一处表述，不推断同一拟合。",
            alternatives="各自池排除另一接收分句后独立选一，含同源、不同源、无采用、未知。不得把互斥读法拼作一次命中。",
            consequence="仅改变首侧所指来源的值或标识，保持另一来源不变，查哪个接收处的直接输入随动。对调作反例。若两者同源，核查是否都随动。仅为核查请求，未默认结论改变。",
            precision="百分比仅以显示精度检查相容性，保留冲突、口径未决与来源缺失。",
        ),
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("keep assertions")
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ["text", "model", "tokenizer", "out"]:
        ap.add_argument(name, type=Path)
    args = ap.parse_args()
    t = perf_counter()
    obj = propose(json.loads(args.text.read_bytes()), args.model, args.tokenizer)
    obj["input"] = digest(args.text)
    write_json(args.out, obj)
    print(digest(args.out), round(perf_counter() - t, 3))
