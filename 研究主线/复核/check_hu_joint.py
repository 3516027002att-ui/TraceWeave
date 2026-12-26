"""四列同次记录。仅用有理数复核小规模构造及固定边际下的精确自由度。
python -B -X utf8 check_hu_joint.py [成稿.pdf [tokenizer.json]]
不传参只做格点与构造证明复核。材料、公式与 check_hu_consequences 一致。
"""

from collections import Counter, defaultdict
from fractions import Fraction as Q
from itertools import product
from pathlib import Path
from sys import argv
from check_hu_consequences import (
    common,
    components,
    effect,
    alternate,
    difference,
    triple,
    project,
    quantile,
    read_report,
    verify,
)


def support(law):
    # 给定三列边际，正质量行须在四张表上都有相应的正边际。此处不预给四列表的候选格。
    tables = [triple(law, i) for i in range(4)]
    ends = defaultdict(set)
    for x, y, w in tables[2]:
        ends[x, y].add(w)
    return sorted(
        (x, y, z, w)
        for x, y, z in tables[3]
        for w in ends[x, y]
        if (x, z, w) in tables[1] and (y, z, w) in tables[0]
    )


def dimension(su, keys=()):
    matrix = defaultdict(list)
    for i, r in enumerate(su):
        for k in range(4):
            matrix[k, r[:k] + r[k + 1 :]].append(i)
        for f in keys:
            matrix[f, f(*r)].append(i)
    pivots = {}
    for vals in matrix.values():
        w = {v: Q(1) for v in vals}
        while w:
            i = min(w)
            if i in pivots:
                c = w[i]
                for k, v in pivots[i].items():
                    w[k] = w.get(k, 0) - c * v
                    if w[k] == 0:
                        del w[k]
            else:
                pivots[i] = {k: v / w[i] for k, v in w.items()}
                break
    return len(su) - len(pivots)


def cross(t):
    a, b = effect(*t)
    return int(a < 0 < b)


def mix(u, v):
    a, b = components()
    tab = common().copy()
    for pair, left, right in ((a, u, 300 - u), (b, 8 - v, v)):
        for part, n in zip(pair, (left, right), strict=True):
            if n:
                tab.update({k: q * n for k, q in part.items()})
    return tab


def manuscript():
    su = support(mix(300, 0))
    assert len(su) == 55 and set(su) == set(mix(1, 1))
    dims = [
        dimension(su, keys) for keys in [(), (difference,), (alternate,), (effect,)]
    ]
    assert dims == [2, 1, 1, 0]
    a, b = components()
    more = [set(m) for m in (*a, *b)]
    assert sum(map(len, more)) == len(set.union(*more)) == 40
    assert set(common()) & set.union(*more) == {(633, 640, 733, 722)}
    assert all(set(m) - set(common()) for m in more)
    # 线性变化只检查四角及中位数分界，未枚举全部质量组合。
    for u, v in ((0, 0), (300, 0), (0, 8), (300, 8), (199, 0), (200, 7), (201, 0)):
        t = mix(u, v)
        assert t.total() == 10000
        p = project(t, difference)
        assert (
            sum(n for d, n in p.items() if d < -19) == 4800
            and p[-19] == u
            and p[-18] == 3203 - 4 * u
        )
        assert sum(cross(k) * n for k, n in t.items()) == 9257 + v
        q = (Q(quantile(p, 5000)) + Q(quantile(p, 5001))) / 2
        assert q == (-19 if u > 200 else Q(-37, 2) if u == 200 else -18)
    print("候选行、三列和依次额外给 D / CE / AB 的剩余维数", len(su), dims)
    print(
        "整数质量下总表数、报 -19 不取整、固定 D、固定 D 且给同次方向计数",
        301 * 9,
        100 * 9,
        9,
        1,
    )


def cell(t):
    return Counter(
        {
            tuple(x + y for x, y in zip(t, u, strict=True)): (-1) ** sum(u)
            for u in product(range(2), repeat=4)
        }
    )


def sub(t, s):
    x = cell(t)
    x.subtract(cell(s))
    return +x, -x


def compare(t, s, dims):
    p, q = sub(t, s)
    assert p.total() == q.total() == len(p) == len(q) == 12
    assert all(triple(p, i) == triple(q, i) for i in range(4))
    assert project(p, difference) == project(q, difference)
    su = support(p)
    assert len(su) == 24 and set(su) == set(p) | set(q)
    assert [
        dimension(su, k) for k in [(), (difference,), (alternate,), (effect,)]
    ] == dims
    print(
        "两个端点", t, s, dims, "同次方向计数", sum(map(cross, p)), sum(map(cross, q))
    )
    return p, q


def classify(ts, func, key):
    groups = defaultdict(set)
    for t in ts:
        delta = sum(func(p) * n for p, n in cell(t).items())
        groups[key(*t)].add(delta)
    return len(groups), sum(len(v) > 1 for v in groups.values())


def grid(n):
    ts = list(product(range(n - 1), repeat=4))
    cell_counts = len(ts)

    def moment2(t):
        a, b = effect(*t)
        return a * a * b * b

    def moment3(t):
        a, b = effect(*t)
        return a * a * b**3

    results = {
        key: [classify(ts, f, key) for f in (moment2, moment3, cross)]
        for key in (alternate, difference)
    }
    print(
        n,
        "档、方块数",
        cell_counts,
        "按 CE 与 D 分组的组数及不一致组数",
        *results.values(),
    )
    assert [v[1] for v in results[alternate]] == {
        2: [0, 0, 0],
        3: [0, 5, 1],
        4: [0, 21, 8],
    }[n]
    assert [v[1] for v in results[difference]] == {
        2: [0, 0, 0],
        3: [0, 3, 1],
        4: [0, 7, 3],
    }[n]
    assert all(v[0] == (2 * n - 3) ** 2 for v in results[alternate])
    assert all(v[0] == 4 * n - 7 for v in results[difference])
    # 独立以三列边际和所给的额外整表做精确消元。
    support = list(product(range(n), repeat=4))
    assert dimension(support) == cell_counts
    assert dimension(support, (alternate,)) == cell_counts - (2 * n - 3) ** 2
    assert dimension(support, (difference,)) == cell_counts - (4 * n - 7)
    # ker(AB)+ker(CE) 与 ker(D) 的比较，核里都已要求三列边际为零。
    both = dimension(support, (alternate, effect))
    assert 2 * (cell_counts - (2 * n - 3) ** 2) - both == cell_counts - (4 * n - 7)
    print("共同给出 AB、CE 后自由度", both)


if __name__ == "__main__":
    if not __debug__ or len(argv) > 3:
        raise SystemExit(__doc__)
    if len(argv) > 1:
        verify(read_report(*map(Path, argv[1:])))
    manuscript()
    for t, dims in (((0, 0, 0, 0), [1, 1, 1, 0]), ((0, 0, 1, 1), [1, 1, 0, 0])):
        p, q = compare(t, (1, 0, 1, 0), dims)
        assert (sum(map(cross, p)), sum(map(cross, q))) == (1, 0)
    for n in (2, 3, 4):
        grid(n)
    print("OK")
