"""MatchIt 的符号后果与合法改法。独立的有理数核算，不执行 R。
python -B -X utf8 check_matchit_signs.py
示例向量均为构造，不含作者的模拟数值。
"""

from fractions import Fraction as F
from itertools import product
from collections import defaultdict


def mean(xs):
    return F(sum(xs), len(xs))


def variance(xs):
    m = mean(xs)
    return sum((x - m) ** 2 for x in xs) / (len(xs) - 1)


def q7(xs, q):
    # R 默认连续样本分位数的实数版本，忽略浮点误差和属性
    ordered = sorted(xs)
    i, w = divmod(q * (len(xs) - 1), 1)
    return (1 - w) * ordered[i] + w * ordered[min(i + 1, len(xs) - 1)]


def stats(xs):
    return mean(xs), variance(xs), q7(xs, F(1, 40)), q7(xs, F(39, 40))


def neg(xs):
    return tuple(-x for x in xs)


def check_values():
    examples = [
        ((4, 6), (1, 2, 3)),
        ((2, 3), (-3, -1, 4)),
        ((-1, 1), (2, 2, 5)),
        ((2, 3), (-4, 4, 0)),
        ((2, 3), (2, 3)),
        ((-5, 5), (-2, 2)),
        ((1, 2, 4, 5), (-2, -1, 0, 3)),
        ((-8, -5, 5, 8), (-2, -1, 0, 3)),
    ]
    for a, b in examples:
        x = a + neg(b)
        y = a + b
        z = neg(a) + b
        n = len(x)
        u, v, lq, hq = stats(x)
        assert stats(z) == (-u, v, -hq, -lq)
        assert stats(neg(b) + a) == stats(x)
        assert mean(y) - u == F(2 * sum(b), n)
        assert variance(y) - v == -F(4 * sum(a) * sum(b), n * (n - 1))
        assert (sorted(x) == sorted(y)) == (sorted(b) == sorted(neg(b)))
        assert (stats(x) == stats(z)) == (u == 0 and lq == -hq)
        print(
            a,
            b,
            "原与漏反号四项相等",
            tuple(i == j for i, j in zip(stats(x), stats(y), strict=True)),
            "换支后四项全同",
            stats(x) == stats(z),
        )
    a, b = examples[-1]
    assert stats(a + b) == stats(a + neg(b)) and sorted(a + b) != sorted(a + neg(b))
    assert stats(a + b) == stats(neg(a) + b)
    print("两种不等的向量多重集，四个汇总相同", stats(a + b))


def information():
    # u=处理者+1或对照者-1，o=观察减插补+1，反之-1
    # 拟合取另一组或共用全部。仍给两组各出一份反事实量。
    states = [
        (u, fit, o, u * o) for u, o in product((1, -1), repeat=2) for fit in (-u, 0)
    ]

    def correct(inputs, collection):
        groups = defaultdict(list)
        for row in collection:
            groups[tuple(row[j] for j in inputs)].append(row[-1])
        return sum(max(y.count(1), y.count(-1)) for y in groups.values())

    for shared, expected in [(False, (4, 4, 2, 2)), (True, (8, 6, 4, 4))]:
        worlds = [w for w in states if shared or w[1] != 0]
        scores = tuple(correct(keys, worlds) for keys in ((0, 2), (1, 2), (0,), (2,)))
        print(
            "允许共用拟合",
            shared,
            "总格",
            len(worlds),
            "目标+顺序，拟合+顺序，目标，顺序",
            scores,
        )
        assert scores == expected
        for u, f, o, sign in worlds:
            assert sign * o == u
            if f != 0:
                assert sign == -f * o
    # 只用一种固定拟合和同一顺序也足以分开。两项中一项正确。
    pair = [s for s in states if s[1] == 0 and s[2] == 1]
    assert correct((1, 2), pair) == 1 and correct((0,), pair) == 2


def repairs():
    # 原合并符号 (+,-)。把第二项的输出改成相反方向。
    # 允许在合并前转换原输入、改合并运算符、对拼接整体反号。
    def allowed(free):
        good = set()
        for choice in product((0, 1), repeat=len(free)):
            steps = frozenset(t for t, b in zip(free, choice, strict=True) if b)

            def m(t):
                return -1 if t in steps else 1

            # 第二项的原始方向刚被改过，所以仍用旧负号后还需要奇数次修复
            if (m("g") * m("a") * m("p"), m("g") * m("b") * m("q")) == (1, -1):
                good.add(steps)
        return {t for t in good if not any(u < t for u in good)}

    for permitted, expected in [
        ("q", ["q"]),
        ("bq", ["b", "q"]),
        ("pqg", ["q", "pg"]),
        ("abpqg", ["q", "b", "ag", "pg"]),
    ]:
        mini = allowed(permitted)
        assert mini == {frozenset(x) for x in expected}
        print("可动", permitted, "极小调整", sorted("".join(sorted(z)) for z in mini))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("保留断言")
    check_values()
    information()
    repairs()
