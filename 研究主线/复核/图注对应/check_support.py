"""本例六枚可变词对哪些目标足够。仅读图注已有结果。"""

from itertools import combinations, product
from check_scores import response, sign


def families(xs, ys, columns):
    out = []
    for i, x in enumerate(xs):
        record = set()
        for k in range(len(columns) + 1):
            for sub in combinations(columns, k):
                ids = frozenset(sub)
                if any(q <= ids for q in record):
                    continue
                if all(
                    ys[j] == ys[i] or any(x[p] != y[p] for p in sub)
                    for j, y in enumerate(xs)
                ):
                    record.add(ids)
        out.append(record)
    return out


def check():
    o = response()
    xs = [v for k, v in o["tokens"].items() if k[0] in "DV"]
    ids = [j for j, vs in enumerate(zip(*xs, strict=True)) if len(set(vs)) > 1]
    assert ids == [25, 28, 35, 38, 46, 54]
    symbols, groups, rule = ids[:2], ids[2:4], ids[4:]

    def covers(*positions):
        return {frozenset(s) for s in product(*positions)}

    triples = covers(symbols, groups, rule)
    truth = []
    for x in xs:
        # 直接读符号表、组表与明示的序数，对应回固定询问次序。
        names = [x[j] for j in symbols]
        values = [x[j] for j in groups]
        target = [values[[1118, 2018].index(x[j])] for j in rule]
        truth.append(tuple(target[names.index(z)] for z in (46449, 47771)))
    assert len(set(truth)) == 2
    assert families(xs, truth, ids) == [triples] * 8
    vals = [r["difference"] for r in o["answers"][8:24]]
    ds = list(zip(vals[::2], vals[1::2], strict=True))
    choices = [tuple(map(sign, r)) for r in ds]
    relative = [sign((a - b) / 2) for a, b in ds]
    assert len(set(vals)) == 16
    assert families(xs, ds, ids) == [triples] * 8
    assert families(xs, choices, ids) == [covers(symbols, groups), covers(groups)] * 4
    assert families(xs, relative, ids) == [covers(symbols, groups)] * 8
    for target in [truth, ds, choices, relative]:
        m = families(xs, target, ids)
        print(
            "答类",
            len(set(target)),
            "各版极小组数",
            list(map(len, m)),
            "命中规则位置的版本数",
            sum(any(g & set(rule) for g in v) for v in m),
        )
    for layer, geo in o["geometry"].items():
        m = geo["dot"]
        dist = min(
            m[i][i] + m[j][j] - 2 * m[i][j] for i, j in combinations(range(4, 12), 2)
        )
        assert dist == 0 if layer == "0" else dist > 0
        print("句号层", layer, "八版中最小平方距离", dist)
    # 原八版允许两枚序数同时交换。把共变的两枚当成两个独立步骤不成立。
    assert all(
        xs[i][46] == xs[i + 4][54] and xs[i][54] == xs[i + 4][46] for i in range(4)
    )
    assert all(
        truth[i] != truth[i + 4] and choices[i] == choices[i + 4] for i in range(4)
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("请保留断言")
    check()
