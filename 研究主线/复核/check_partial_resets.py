"""完整状态、路经相消与局部覆盖。只用小整数，无模型和外部文件。
python -B -X utf8 check_partial_resets.py
"""

from itertools import combinations, pairwise
from math import prod


def subsets(items):
    items = tuple(sorted(items))
    return [frozenset(s) for k in range(len(items) + 1) for s in combinations(items, k)]


def mins(sets):
    return {s for s in sets if not any(t < s for t in sets)}


def replay(subset, ops, nonlinear):
    x, y = 1, 0
    for i, (a, b, z, weight) in enumerate(ops):
        x = z if i in subset else a * x + b
        if nonlinear:
            x = x % 13
        y += weight * (x * x if nonlinear else x)
    return y, x


def full(ops, nonlinear):
    domain = frozenset(range(len(ops)))
    cases = subsets(domain)
    f0, x0 = replay((), ops, nonlinear)
    delta = {}
    for s in cases:
        y, x = replay(s, ops, nonlinear)
        assert x == (replay({max(s)}, ops, nonlinear)[1] if s else x0)
        delta[s] = y - f0
    a = [delta[frozenset([i])] for i in sorted(domain)]
    cross = {
        (i, j): delta[frozenset([i, j])] - a[i] - a[j]
        for i, j in combinations(sorted(domain), 2)
    }
    for s in cases:
        d = sum(a[i] for i in s) + sum(cross[p] for p in pairwise(sorted(s)))
        assert d == delta[s]
        if len(s) >= 2:
            assert d == sum(delta[frozenset(p)] for p in pairwise(sorted(s))) - sum(
                a[i] for i in sorted(s)[1:-1]
            )
        if len(s) == 3:
            assert (
                sum((-1) ** (3 - len(t)) * delta[t] for t in subsets(s))
                == -cross[min(s), max(s)]
            )
    bad = mins({s for s in cases if delta[s]})
    forced = frozenset(i for i in domain if a[i])
    edges = {frozenset(p) for p, c in cross.items() if c and not forced.intersection(p)}
    assert bad == edges | {frozenset([i]) for i in forced}
    sufficient = {s for s in cases if all(not delta[t] for t in subsets(domain - s))}
    assert sufficient == {s for s in cases if forced <= s and all(s & e for e in edges)}
    if nonlinear:
        return
    # 检验式 (2)，一维情形仍对每种允许集合计算平方和。
    r = [0] * len(ops)
    for i in reversed(range(len(ops))):
        r[i] = ops[i][3] + (ops[i + 1][0] * r[i + 1] if i + 1 < len(ops) else 0)
    for free in cases:
        x, g = 1, 0
        for j, (alpha, beta, z, weight) in enumerate(ops):
            x = alpha * x + beta
            d = z - x
            assert a[j] == r[j] * d
            for i in range(j):
                dx = ops[i][2] - replay((), ops[: i + 1], False)[1]
                assert cross[i, j] == -r[j] * dx * prod(
                    op[0] for op in ops[i + 1 : j + 1]
                )
            p = alpha**2 * g
            assert p * r[j] ** 2 == sum(cross[i, j] ** 2 for i in free if i < j)
            g = p + (d * d if j in free else 0)


def invert(s, values):
    # 对所有子集求出不被截断项的系数。不预设稀疏性。
    b = {}
    for t in subsets(s):
        b[t] = values[s - t] - sum(w for h, w in b.items() if h < t)
    return b


def paths():
    for n in range(1, 6):
        domain = frozenset(range(n))
        sets = subsets(domain)
        values = {s: int(s == domain) for s in sets}
        b = invert(domain, values)
        assert len(b) == 2**n and all(c == (-1) ** len(t) for t, c in b.items())
        for s in sets:
            x = int(0 in s)
            for j in range(1, n):
                x = x - (0 if j in s else x)
            assert x == int(s == domain)
            assert x == sum(c for t, c in b.items() if t.isdisjoint(s))
        # 有一个交集模式分属两条不同来路，常数由减去原值产生。
        coeff = {t: c for t, c in b.items() if t}
        coeff[domain] += 3
        coeff[domain | {n}] = -3
        assert sum(coeff.values()) == -1
        centered = {s: 1 + sum(c for t, c in coeff.items() if not s & t) for s in sets}
        assert centered == values
        coeff[frozenset()] = 1
        assert all(
            sum(c for t, c in coeff.items() if t & domain == u) == b[u] for u in sets
        )
    # 全补与单处的组合差异。按第 5 和第 6 行的列分别传递。
    trials = [
        2 * int(not s & {0, 1}) - 2 * int(not s & {2, 3}) for s in subsets(range(4))
    ]
    assert trials.count(2) == trials.count(-2) == 3 and trials.count(0) == 10
    print("路径：1 至 5 处，每一阶达到 2^k 种交集。两列 16 种补写中 6 种读数改变。")


def main():
    ops = [(2, 1, 3, -1), (1, -2, 5, 2), (-2, 1, 0, 1), (3, -4, 8, 1), (1, 1, 9, -1)]
    for nonlinear in (True, False):
        full(ops, nonlinear)
    # 先消掉初态。两个可选位置单独均无效，合起来有作用。
    pair = [(0, 0, 1, 1), (1, 0, 0, -1)]
    full(pair, False)
    assert [replay(s, pair, False)[0] for s in subsets(range(2))] == [0, 0, 0, 1]
    # 三阶非零却有单处见证。
    triple = [(1, 0, 0, 0), (1, 0, 0, 0), (1, 0, 0, 1)]
    full(triple, False)
    assert all(replay(s, triple, False)[0] == int(not s) for s in subsets(range(3)))
    print(
        "整段重置：5 步线性及非线性、2 步相消、3 步遮蔽，单处、双处、合计与证据均通过。"
    )
    paths()
    print("OK")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("请启用断言")
    main()
