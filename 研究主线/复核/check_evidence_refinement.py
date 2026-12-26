"""回答细分何时完全不改变任何极小原词组。只读小表与封存读数，无前向。
python -B -X utf8 check_evidence_refinement.py [--tokenizer tokenizer.json]
"""

import argparse
import json
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations, product
from math import fsum
from pathlib import Path

from check_fine_future import DIGEST, NUM, REPLICA, key
from check_four_scores import GOLD, R, load, signed
from check_hu import checked


def components(xs, labels):
    """原值一致的一切坐标合起来仍能锁住旧回答时，两版相连。"""
    n = len(xs)
    assert n and len(set(xs)) == n and len({len(x) for x in xs}) == 1
    agree, same = defaultdict(int), defaultdict(int)
    for i, (x, f) in enumerate(zip(xs, labels, strict=True)):
        same[f] |= 1 << i
        for pos, v in enumerate(x):
            agree[pos, v] |= 1 << i
    parent = list(range(n))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, x in enumerate(xs):
        for j in range(i):
            if labels[i] != labels[j] or root(i) == root(j):
                continue
            bad = ((1 << n) - 1) ^ same[labels[i]]
            for pos, v in enumerate(x):
                if v == xs[j][pos]:
                    bad &= agree[pos, v]
                    if not bad:
                        break
            if not bad:
                parent[root(i)] = root(j)
    return [root(i) for i in range(n)]


def minimal(xs, labels):
    """只在可变字段数很少时直接穷举，逐版保留全部按包含极小组。"""
    ids = [k for k, vs in enumerate(zip(*xs, strict=True)) if len(set(vs)) > 1]
    assert len(ids) <= 5
    out = []
    for i, x in enumerate(xs):
        keep = set()
        for k in range(len(ids) + 1):
            for sub in combinations(ids, k):
                if any(prior.issubset(sub) for prior in keep):
                    continue
                if all(
                    labels[j] == labels[i] or any(x[p] != y[p] for p in sub)
                    for j, y in enumerate(xs)
                ):
                    keep.add(frozenset(sub))
        out.append(keep)
    return out


def tally(xs, f, g):
    prev = minimal(xs, f)
    after = minimal(xs, list(zip(f, g, strict=True)))
    lost = [len(a - b) for a, b in zip(prev, after, strict=True)]
    comp = components(xs, f)
    assert (not any(lost)) == (len(set(zip(comp, g, strict=True))) == len(set(comp)))
    return (
        sum(bool(c) for c in lost),
        sum(lost),
        sum(map(len, prev)),
        sum(map(len, after)),
    )


def counts(xs, labels):
    groups = [components(xs, f) for f in labels]
    return [(len(set(f)), len(set(g))) for f, g in zip(labels, groups, strict=True)]


def tables():
    data = (REPLICA / "result.json").read_bytes()
    assert sha256(data).hexdigest() == DIGEST["result.json"]
    records = json.loads(data)
    # 所有 24 个表格字段作为原子，另加 "达到 / 超过"。不能查看第几版。
    fields = [tuple(row) + (h,) for row, _, _ in records for h in (0, 1)]
    pairs = [(max(x[j + 2] - 2 * x[j] for j in range(0, 24, 4)), x[-1]) for x in fields]
    universe = list(product(NUM, (0, 1)))
    assert set(pairs) == set(universe)

    def tasks(xs):
        return [[key(7 - h, m, k) for m, h in xs] for k in (0, 1, 2)]

    small = tasks(universe)
    print("十四份摘要的回答数和分量数", counts(universe, small))
    # 初以为两类回答各自连通。实际最大值不同就没有能共同锁住答案的原字段组合。
    assert counts(universe, small) == [(2, 7), (9, 14), (14, 14)]
    assert tally(universe, small[1], small[2]) == (0, 0, 14, 14)
    full = tasks(pairs)
    comp = [components(fields, f) for f in full]
    assert [len(set(c)) for c in comp] == [2, 16, 16]
    assert len(set(zip(comp[1], comp[2], strict=True))) == 16
    assert len(set(zip(comp[1], full[2], strict=True))) == 16
    group = defaultdict(Counter)
    for ck, pair in zip(comp[1], pairs, strict=True):
        group[pair][ck] += 1
    for pair, sizes in group.items():
        if pair[0] == 5:
            assert sorted(sizes.values()) == [4, 8]
        else:
            assert len(sizes) == 1
    print(
        "二十四格加比较方式",
        len(fields),
        "版，回答数与分量数",
        [(len(set(f)), len(set(c))) for f, c in zip(full, comp, strict=True)],
    )
    # 另从 367 份表直接取两表共同字段，不借助位集合，查 M=5 的两块为什么分开。
    subset = [i for i, pair in enumerate(pairs) if pair == (5, 0)]
    blocks = defaultdict(list)
    for i in subset:
        blocks[fields[i][12]].append(i)
    assert set(blocks) == {6, 8} and [len(blocks[j]) for j in (6, 8)] == [4, 8]
    for a, b in product(blocks[6], blocks[8]):
        same = [
            k
            for k, (u, v) in enumerate(zip(fields[a], fields[b], strict=True))
            if u == v
        ]
        assert any(
            full[1][j] != full[1][a] and all(x[k] == fields[a][k] for k in same)
            for j, x in enumerate(fields)
        )
    # 另只交第 5、7 周，末位仍给比较方式。相同的可见输入只算一版。
    trimmed = list(
        dict.fromkeys(
            tuple(v for i, v in enumerate(row[:-1]) if i % 4 in (0, 2)) + (row[-1],)
            for row in fields
        )
    )
    assert len(trimmed) == 546
    reduced = tasks(
        [(max(x[j + 1] - 2 * x[j] for j in range(0, 12, 2)), x[-1]) for x in trimmed]
    )
    cut = [components(trimmed, f) for f in reduced]
    nums = [(len(set(f)), len(set(c))) for f, c in zip(reduced, cut, strict=True)]
    print("只保留两周与比较方式", len(trimmed), "版", nums)
    assert nums == [(2, 2), (9, 16), (14, 16)]
    assert len(set(zip(cut[1], reduced[2], strict=True))) == 16
    for xs, fs, maximum in (
        (universe, small, [m for m, h in universe]),
        (fields, full, [m for m, h in pairs]),
    ):
        cc = components(xs, fs[0])
        assert len(set(zip(cc, maximum, strict=True))) == 7
        assert len(set(cc)) == (7 if xs is universe else 2)


def votes():
    all_cases = list(product(R, R))
    hard = [(r, c) for r, c in all_cases if c[0] != c[1]]
    easy = [item for item in all_cases if item not in hard]

    def observation(items):
        xs = [tuple(map(int, r + c)) for r, c in items]
        z = [o ^ p for o, p, a, b in xs]
        f = [(a, b)[o ^ p] for o, p, a, b in xs]
        assert all(
            (GOLD[R.index(r)][R.index(c)], GOLD[R.index(r)][-1]) == (y, s)
            for (r, c), y, s in zip(items, f, z, strict=True)
        )
        return xs, f, z

    assert tally(*observation(hard)) == (0, 0, 16, 16)
    assert tally(*observation(all_cases)) == (8, 8, 24, 16)
    # 8 个同票版本有 256 种取舍，核每一份现成子域的分量计数。
    for n in range(9):
        for batch in combinations(easy, n):
            xs, f, _ = observation(hard + list(batch))
            expected = 8 - n + len({c for r, c in batch})
            assert len(set(components(xs, f))) == expected
    print("同票补入的全部 256 种情形，分量数为 8 减补入数加同票取值数。")

    expected = {
        "qwen": (6, 12, 3, 1, 3, 0),
        "dec": (8, 12, 1, 4, 0, 0),
        "bloom": (10, 13, 3, 1, 1, 0),
        "smol": (0, 16, 1, 4, 0, 0),
    }
    for model, truth in expected.items():
        d = load(model)
        sign = {
            (q["row"], q["col"]): signed(fsum(q["logp"][1]) - fsum(q["logp"][0]))
            for q in d["answers"]
        }
        assert len(sign) == 20 and 0 not in sign.values()
        decision = {k: int(v > 0) for k, v in sign.items()}
        x0, y0, _ = observation(hard)
        assert tally(x0, y0, [decision[k] for k in hard]) == (0, 0, 16, 16)
        xs, f, z = observation(all_cases)
        g = [decision[k] for k in all_cases]
        a, b = tally(xs, f, g), tally(xs, g, f)
        rows = [tuple(decision[r, c] for c in R) for r in R]
        pairs = list(product((0, 3), (1, 2)))
        same = sum(rows[u] == rows[v] for u, v in pairs)
        hit = [
            sum(rows[u][k] == GOLD[u][k] and rows[v][k] == GOLD[v][k] for k in [1, 2])
            for u, v in pairs
        ]
        actual = (
            a[0],
            b[0],
            len(set(rows)),
            same,
            sum(v > 0 for v in hit),
            sum(v == 2 for v in hit),
        )
        assert actual == truth
        # 仅核已存四前缀的距离，不选择读出方向或层位。
        for layer, geo in d["geometry"].items():
            dist = geo["d2"]
            assert all(
                (dist[u][v] > 0) == (layer != "0") for u, v in combinations(range(4), 2)
            )
        print(
            model,
            "回答行",
            ["".join(map(str, line)) for line in rows],
            "旧目标扩充为联合目标，正/反两向",
            a,
            b,
            "跨来源两向各答对几次",
            hit,
        )


TEMPLATES = (
    (
        "收费前，家长把延时照看当作帮忙。收费时，他们把它当作服务。撤销收费后，他们把它当作{0}。当作{1}时他们会克制，否则就按需使用。",
        39,
        26,
        29,
    ),
    (
        "家长把延时照看当作{1}时会克制，否则就按需使用。收费时，他们把它当作服务，撤销收费后当作{0}。收费前一直当作帮忙。",
        35,
        27,
        6,
    ),
    (
        "撤销收费后，家长把延时照看当作{0}。他们把照看当作{1}时会克制，否则按需使用。收费前当作帮忙，收费时当作服务。",
        35,
        10,
        17,
    ),
)


def social(path):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(checked(path, 2)))
    names = {"帮忙": 109318, "服务": 96263}
    for template, size, last, rule in TEMPLATES:
        xs, after, middle = [], [], []
        for a, b in product(names, repeat=2):
            text = template.format(a, b)
            enc = tok.encode(text, add_special_tokens=False)
            assert tok.decode(enc.ids) == text and len(enc.ids) == size
            assert enc.ids[last] == names[a] and enc.ids[rule] == names[b]
            xs.append(tuple(enc.ids))
            after.append(a == b)
            middle.append(b == "服务")
        assert [
            i for i, v in enumerate(zip(*xs, strict=True)) if len(set(v)) > 1
        ] == sorted((last, rule))
        assert all(family == {frozenset((last, rule))} for family in minimal(xs, after))
        assert tally(xs, after, middle) == (0, 0, 4, 4)
        assert (
            len(set(zip(after, middle, strict=True)))
            == len(set(components(xs, after)))
            == 4
        )
        print("两种角色的词位", last, rule, "共", size, "枚，四句的全部极小组均未变。")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("请保留断言")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--tokenizer", type=Path)
    args = cli.parse_args()
    tables()
    votes()
    if args.tokenizer:
        social(args.tokenizer)
