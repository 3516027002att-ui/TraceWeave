"""有限后用能否共享一份按项取并交的清单。仅静态读取，无模型调用。
python -B -X utf8 check_use_lattice.py [--bmj FILE --rmd FILE]
不带路径时仅作微型代数复核。真实材料须指向文中已核的版本。
"""
from argparse import ArgumentParser
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
from typing import NamedTuple


def canon(values):
    ids = {}
    return tuple(ids.setdefault(v, len(ids)) for v in values)


def combine(ps, n):
    """合看全部回答。没有回答时只得常量。"""
    return canon(tuple(p[i] for p in ps) for i in range(n))


def common(ps, n):
    """每一列自己也能给出的最大公共划分。空族按顶元处理。"""
    parent = list(range(n))
    size = [1] * n

    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for p in ps:
        rep = {}
        for i, v in enumerate(p):
            a, b = root(i), root(rep.setdefault(v, i))
            if a != b:
                if size[a] > size[b]:
                    a, b = b, a
                parent[a] = b
                size[b] += size[a]
    return canon(root(i) for i in range(n))


def differences(u, v):
    return frozenset(i for i, (a, b) in enumerate(zip(u, v, strict=True)) if a != b)


def tree(rows):
    """在完全图上按不同回答的个数取一棵最小生成树，按需读边。"""
    todo = {i: (len(differences(rows[0], rows[i])), 0) for i in range(1, len(rows))}
    while todo:
        i = min(todo, key=todo.get)
        _, j = todo.pop(i)
        yield j, i, differences(rows[j], rows[i])
        for k in todo:
            todo[k] = min(todo[k], (len(differences(rows[i], rows[k])), i))


class Coordinate(NamedTuple):
    label: frozenset
    pair: tuple
    c: tuple
    nbar: tuple


def coordinates(rows, ps):
    n = len(rows)
    out = {}
    for x, y, d in tree(rows):
        c = common((ps[i] for i in d), n)
        if c[x] != c[y]:
            nbar = combine([p for i, p in enumerate(ps) if i not in d], n)
            assert nbar[x] == nbar[y]
            # 同一用途组合可在多个位置重复变化，留其中一个实际见证。
            out.setdefault(d, Coordinate(d, (x, y), c, nbar))
    return tuple(out.values())


def bounds(coords, a, n):
    lo = combine([c.c for c in coords if c.label in a], n)
    hi = common((c.nbar for c in coords if c.label not in a), n)
    return lo, hi


def collision(coords, n):
    for x, y in combinations(range(n), 2):
        # 只选那些可以分开外层端点的公共划分，检查其余用途所给的连接。
        a = frozenset(t.label for t in coords if t.c[x] == t.c[y])
        hi = common((t.nbar for t in coords if t.label not in a), n)
        if hi[x] != hi[y]:
            lo, hi = bounds(coords, a, n)
            assert lo[x] == lo[y]
            return x, y, lo, hi
    return None


def analyze(raw):
    rows = list(dict.fromkeys(map(tuple, raw)))
    if not rows or not rows[0]:
        raise ValueError("至少需要一行和一项读出")
    ps = [canon(col) for col in zip(*rows, strict=True)]
    coords = coordinates(rows, ps)
    return rows, ps, coords, collision(coords, len(rows))


# 下方另按点对的等价关系计算，既不用最小树，也不用并查集。
def pairs(p):
    return frozenset((x, y) for x, y in combinations(range(len(p)), 2) if p[x] == p[y])


def transitive(rel, n):
    eq = {(a, b) for u, v in rel for a, b in ((u, v), (v, u))}
    for k in range(n):
        side = [x for x in range(n) if (x, k) in eq]
        eq.update(product(side, repeat=2))
    return frozenset((u, v) for u, v in eq if u < v)


def direct(n, ps):
    from functools import lru_cache

    @lru_cache(maxsize=None)
    def meet(a, b):
        return transitive(a | b, n)

    table = {pairs(p) for p in ps} | {frozenset(), pairs([0] * n)}
    while True:
        prev = tuple(table)
        for a, b in combinations(prev, 2):
            table.update([a & b, meet(a, b)])
        if len(prev) == len(table):
            break
    ok = all(meet(p, q & r) == (meet(p, q) & meet(p, r))
             for p, q, r in product(table, repeat=3))
    return table, ok


def inspect(raw, names="", exact=True):
    rows, ps, coords, fail = analyze(raw)
    n = len(rows)
    # 原始路径判据，不先筛自证的标签。
    deltas = {(i, j): differences(rows[i], rows[j]) for i, j in combinations(range(n), 2)}
    cs = {d: common((ps[i] for i in d), n) for d in set(deltas.values())}
    assert {t.label for t in coords} == {d for (i, j), d in deltas.items() if cs[d][i] != cs[d][j]}
    all_paths = all((x, y) in transitive(
        [e for e, d in deltas.items() if cs[d][x] != cs[d][y]], n) for x, y in deltas)
    assert all_paths == (fail is None)
    if exact:
        assert n <= 5  # 全格仅限微型对照
        table, distributive = direct(n, ps)
        assert distributive == all_paths
        groups = {}
        for p in table:
            sig = frozenset(t.label for t in coords if t.pair not in p and t.pair[::-1] not in p)
            groups.setdefault(sig, set()).add(p)
        for sig, g in groups.items():
            lo, hi = bounds(coords, sig, n)
            assert g == {p for p in table if pairs(hi) <= p <= pairs(lo)}
        if names:
            print("直接闭包数、可分辨签名数", len(table), len(groups))
    if names:
        label = lambda d: "".join(names[j] for j in sorted(d))
        print(names, "不同答复行", n, "标签", [(label(c.label), c.pair) for c in coords],
              "冲突(点对,下界,上界)", fail)
    return fail is None


def basic():
    p = [(0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1), (0, 1, 2)]
    out = [inspect(zip(*cols)) for cols in combinations(p, 3)]
    assert (len(out), sum(out)) == (10, 9)
    assert inspect([(1, 0), (1, 0)]) and inspect([(0,), (1,), (1,)])
    assert inspect([(x, y, x) for x, y in product(range(2), repeat=2)], "ABA")
    assert inspect([(0, 0, 0), (0, 0, 1), (0, 1, 1), (1, 1, 1)], "SRD")
    assert not inspect([(x, y, x-y) for x, y in product(range(2), repeat=2)], "ABC")
    print("三情形 10 组三列、常量、重复、四情形对照通过")


def hu(path):
    from check_hu import checked, contrasts
    src = [""] + checked(path, 0).read_text(encoding="utf8").splitlines()
    ops, selected = contrasts(src, 1519, 1530, 1613)
    assert selected == ["diff_GN_S_RT_M", "diff_GN_O_RT_M", "diff_diff_GN_SO"]
    assert ops[selected[2]] == tuple(selected[:2])
    data = []
    for a, b in product(range(2), repeat=2):
        values = dict(M_Self_Good=600+a, M_Self_Neutral=600,
                      M_Other_Good=700+b, M_Other_Neutral=700)
        for col in selected:
            x, y = ops[col]
            values[col] = values[x] - values[y]
        data.append(tuple(values[col] for col in selected))
        assert data[-1] == (a, b, a-b)
    print("同版实际送检列", selected, "代数测试行", data)
    assert not inspect(data, "ABC")
    for k in range(3):
        assert inspect([v[:k]+v[k+1:] for v in data])


def bmj(path):
    from check_precision_scope import SHA, parse_rows, gap
    data = path.read_bytes()
    if sha256(data).hexdigest() != SHA:
        raise ValueError("BioC 版本不符")
    rows = list(parse_rows(json.loads(data)[0]["documents"][0]["passages"]))
    assert len(rows) == 12
    assert min(abs(x.rr.lo-100) for x in rows) > 0 and min(abs(x.diff.lo) for x in rows) > 0
    assert [x.key for x in rows if abs(gap(x)) <= 1] == ["2L-Completely immunised"]
    for opt in [False, True]:
        outcomes = [(int(gap(x) < 0 or (opt and gap(x) == 0)),
                     int(x.rr.lo > 100), int(x.diff.lo > 0)) for x in rows]
        assert set(outcomes) == {(0, 0, 0), (0, 0, 1), (0, 1, 1), (1, 1, 1)}
        assert [r.key for r, (s, a, b) in zip(rows, outcomes) if a != b] == ["3H-No of immunisations"]
        assert inspect(outcomes, "SRD")
    for src in ["H", None]:
        data = [(x.table, x.outcome, x.source, int(x.rr.lo > 100))
                for x in rows if not src or x.source == src]
        if src:
            data = [v[:2] + v[3:] for v in data]
        n = len(data)
        *keys, r = [canon(c) for c in zip(*data)]
        assert combine(keys, n) == tuple(range(n))
        assert common([r, combine(keys, n)], n) == r
        assert all(common([p, r], n) == (0,)*n for p in keys)
        assert not inspect(data, "TOR" if src else "TOLR", exact=False)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--bmj", type=Path)
    parser.add_argument("--rmd", type=Path)
    args = parser.parse_args()
    basic()
    if args.rmd:
        hu(args.rmd)
    if args.bmj:
        bmj(args.bmj)
