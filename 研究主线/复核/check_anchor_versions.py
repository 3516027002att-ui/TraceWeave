"""换一版作起点，核对原词证据能确认的范围。只用四份引文、两种排版及三个编号。
python -B -X utf8 check_anchor_versions.py 梁文.html 阳货.html 卫灵公.html tokenizer.json
无参数只检查几个极小构造。材料约定见 check_cut_gap.py，不读取模型权重。
"""

from itertools import combinations, product
from pathlib import Path
from sys import argv
from check_cut_gap import layouts, quotes, load_sources
from check_quote_switches import joints, read_bits


def indices(n):
    return range(n)


def differences(rows):
    assert len(set(rows)) == len(rows)
    return [
        [
            frozenset(k for k, (a, b) in enumerate(zip(x, y, strict=True)) if a != b)
            for y in rows
        ]
        for x in rows
    ]


def minimal(coll):
    return frozenset(d for d in coll if not any(e < d for e in coll))


def signatures(d, u):
    # 原答案加全部包含极小的变值范围，等价于原答案加全部极小充分组。
    return tuple(
        (u[i], minimal({s for j, s in enumerate(ds) if u[j] != u[i]}))
        for i, ds in enumerate(d)
    )


def fibers(d):
    # 最大固定集合取两版相同处。每行存所有这类候选。
    return [[frozenset(j for j, z in enumerate(ds) if z <= s) for s in ds] for ds in d]


def cover(d):
    return [{j for j, p in enumerate(ps) if len(p) <= 2} for ps in fibers(d)]


def hide(d, a, y):
    # 构造只在 y 作答不同的两个读法，核实在全部已查处给出相同证据。
    p = fibers(d)[y]
    assert y not in a and all(len(p[i]) >= 3 for i in a)
    smallest = minimal({q for q in p if len(q) > 1})
    first = [1] * len(d)
    for q in smallest:
        first[min(q - {y})] = 0
    second = list(first)
    second[y] = 0
    assert all(signatures(d, first)[i] == signatures(d, second)[i] for i in a)
    return tuple(first), tuple(second)


def compare(rows, sty, true=None):
    # 两种核法。直接比较变值范围，另查每一处只剩两版的取证条件。
    n = len(rows)
    assert len(sty) == n
    d = differences(rows)
    neigh = cover(d)
    labels = sorted(set(sty))
    all_f = [
        tuple(z[labels.index(k)] for k in sty)
        for z in product((0, 1), repeat=len(labels))
    ]
    sigs = {f: signatures(d, f) for f in all_f}
    if true is not None:
        print(
            "第一版证据下相容的回答数",
            sum(s[0] == sigs[true][0] for s in sigs.values()),
        )
    winners = []
    for width in range(1, n + 1):
        for a in combinations(indices(n), width):
            distinct = len({tuple(s[i] for i in a) for s in sigs.values()}) == len(
                all_f
            )
            if len(labels) == n:
                unseen = set(range(n)).difference(*(neigh[i] for i in a))
                assert distinct == (not unseen)
                if unseen:
                    hide(d, a, min(unseen))
            if distinct:
                winners.append(a)
        if winners:
            break
    print(
        "版本数，等价类数，最少起点数，最优组数",
        n,
        len(labels),
        len(winners[0]),
        len(winners),
    )
    return winners


def examples():
    ids = list(product("ab", repeat=3))
    pair = compare(ids, range(8))
    assert pair == [(i, 7 - i) for i in range(4)]
    d = differences(ids)
    s = signatures(d, [x[:2] == ("a", "b") for x in ids])
    g = signatures(d, [x[0] == "a" and "b" in x for x in ids])
    assert s[2] == g[2] and s[1][0] != g[1][0]
    # 一个地址三种写法。任意两个不同版本的共同取值处都留下第三种。
    assert compare(["a", "b", "c"], range(3)) == [(0, 1, 2)]
    # 多种答案时，知道“变”不能得到变成什么。
    assert signatures(d, [2] + [0] * 7)[1:] == signatures(d, [1] + [0] * 7)[1:]
    # 归并写法后，不存在两类独处，却可由三组合读确认第四类。
    rows = ["ax", "ay", "az", "bx", "by", "bz", "cx", "cy", "cz"]
    style = [0, 1, 3, 1, 2, 3, 2, 0, 3]
    a = (0, 3, 6)
    columns = [
        tuple({i for i, u in enumerate(rows) if u[k] == rows[j][k]})
        for j in a
        for k in [0]
    ]
    assert [{style[i] for i in t} for t in columns] == [{0, 1, 3}, {1, 2, 3}, {2, 0, 3}]
    assert all(
        len({style[i] for i in fibers(differences(rows))[j][z]}) >= 3
        for j in a
        for z in [2, 5, 8]
    )
    ss = [
        signatures(differences(rows), [f[i] for i in style])
        for f in product([0, 1], repeat=4)
    ]
    assert len({tuple(s[j] for j in a) for s in ss}) == 16
    # 以下删去矩形的一格，查不完整二值域，无需补出禁止的版本。
    assert compare(["00", "10", "11"], range(3)) == [(1,)]


def liang(paths):
    src, a, b, tok = paths
    tk, raw, rows = layouts(src, tok)
    group = joints(raw[0])
    labels = [read_bits(raw[0], group, w) for w in raw]
    assert labels == [0, 3, 5, 6]
    docs = load_sources(a, b)

    def both(r):
        return int(
            all(any(q in p for _, _, p in docs) for q in quotes(tk.decode(r))[0])
        )

    true = tuple(map(both, raw))
    assert true == (1, 0, 1, 0) and tuple(map(both, rows)) == true * 2
    fixed = tuple(int(r == raw[0]) for r in raw)
    d = differences(raw)
    assert d[0][2] == d[0][1] | d[0][3]
    assert signatures(d, true)[0] == signatures(d, fixed)[0]
    assert cover(d) == [{0, 1, 3}, {0, 1, 2}, {1, 2, 3}, {0, 2, 3}]
    assert len(compare(raw, labels, true)) == 6
    p = compare(rows, range(8), true * 2)
    assert p == [(0, 1), (0, 6), (1, 7), (2, 4), (3, 5), (6, 7)]
    q = compare(rows, labels * 2, true * 2)
    assert q == [(i, j) for i, j in combinations(range(8), 2) if i % 4 != j % 4]
    # 换成原文中三种相邻接法的地址后，任意两版都可单列。
    alt = [tuple((t >> j) & 1 for j in range(3)) for t in labels]
    assert compare(alt, labels, true) == [(i,) for i in range(4)]
    print("原词和接法的闭邻域", cover(d), cover(differences(alt)))


if __name__ == "__main__":
    if not __debug__ or len(argv) not in (1, 5):
        raise SystemExit(__doc__)
    examples()
    if len(argv) == 5:
        liang(list(map(Path, argv[1:])))
