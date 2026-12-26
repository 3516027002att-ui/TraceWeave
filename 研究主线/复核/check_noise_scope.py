"""改变车侧的局部比较，保持已指定的表与范围。仅纸面反例的精确算术，不增加试验文章。"""

from fractions import Fraction as F
from itertools import combinations, product
from math import isqrt
from check_noise_data import original, GRID, quantities, anova, margins, LEVELS
from check_pair_attempt import frozen


def counts(rows):
    c, grp, _, _ = quantities(rows)
    return (
        sum(min(v[:2]) > 0 for v in grp.values()),
        sum(all(min(c[t, z][:2]) > 0 for z in LEVELS[2]) for t in LEVELS[1]),
        sum(any(min(c[t, z][:2]) > 0 for z in LEVELS[2]) for t in LEVELS[1]),
    )


def marginal_rows(rows):
    return [margins(rows, axes) for axes in combinations(range(3), 2)]


def changed(rows):
    # 前两项尺寸小、中，末项大。类型和侧别每换一个，所加的偏移反号。
    i = (19, 10, -29)
    j = (26, -1, -25)
    assert (
        sum(i) == sum(j) == 0 and sum(x * x for x in i) == sum(x * x for x in j) == 1302
    )
    m = margins(rows, (0, 1, 2))
    v = [
        (m[s, "Octel", "R"] - m[s, "Octel", "L"] - m[s, "Std", "R"] + m[s, "Std", "L"])
        / 4
        for s in LEVELS[0]
    ]
    assert [x - sum(v) / 3 for x in v] == [F(x, 72) for x in i]
    out = {}
    for s, t, z in GRID:
        k = LEVELS[0].index(s)
        bias = (
            F(j[k] - i[k], 72) * (1 if t == "Octel" else -1) * (1 if z == "R" else -1)
        )
        out[s, t, z] = tuple(y + bias for y in rows[s, t, z])
    assert marginal_rows(out) == marginal_rows(rows)
    assert anova(out) == anova(rows)
    assert counts(out) == (1, 1, 1)
    assert all(quantities(out)[0]["Octel", z][0] == -F(1, 12) for z in LEVELS[2])
    return out


def integer_example(rows):
    # 依次 S/M/L，每个尺寸下依次标准左、标准右、Octel 左、Octel 右。单位是原读数除 5。
    triples = [
        (167, 168, 168),
        (161, 163, 164),
        (165, 165, 166),
        (163, 164, 164),
        (167, 168, 168),
        (170, 171, 171),
        (163, 164, 165),
        (164, 165, 165),
        (154, 154, 155),
        (155, 156, 156),
        (152, 153, 154),
        (155, 155, 155),
    ]
    other = {
        k: tuple(F(x, 2) for x in row) for k, row in zip(GRID, triples, strict=True)
    }
    assert (min(map(min, other.values())), max(map(max, other.values()))) == (
        76,
        F(171, 2),
    )
    assert quantities(rows)[1:] == quantities(other)[1:]
    assert anova(rows) == anova(other)
    assert counts(other) == (1, 0, 2)
    assert [
        axis
        for axis in combinations(range(3), 2)
        if margins(other, axis) != margins(rows, axis)
    ] == [(0, 2)]
    return other


def lattice(rows):
    """固定全部两因素均值与三阶交互平方和。只需必要界，不将全体候选声称为已实现的记录。"""
    values = []
    for i, j in product(range(-isqrt(1302), isqrt(1302) + 1), repeat=2):
        k = -i - j
        if i * i + j * j + k * k != 1302:
            continue
        if any((w - u) % 12 for w, u in zip((i, j, k), (19, 10, -29), strict=True)):
            continue
        x = F(3, 8) + F(j - i, 72)
        values.append(((i, j, k), x))
    assert values == [((-29, 10, 19), F(11, 12)), ((19, 10, -29), F(1, 4))]
    assert all(-F(1, 12) + x > 0 for _, x in values)
    # 对两套可能的三阶项核定所有局部方向。它们是保留条件下的必要候选。
    observed = margins(rows, (0, 1, 2))
    for h, _ in values:
        means = {}
        for s, t, z in GRID:
            k = LEVELS[0].index(s)
            shift = (
                F(h[k] - (19, 10, -29)[k], 72)
                * (1 if t == "Octel" else -1)
                * (1 if z == "R" else -1)
            )
            means[s, t, z] = (observed[s, t, z] + shift,) * 3
        assert counts(means) == (1, 1, 2)
    return values


def check_balanced_bound():
    # 等权/不等权的公式只作数值核对。解析证明见正文。
    for weights in (
        (F(1, 2), F(1, 2)),
        (F(1, 6), F(1, 3), F(1, 2)),
        (F(1, 10), F(9, 10)),
    ):
        w = weights[0]
        for e in (F(1, 10), F(1, 10000)):
            c = (1 + 2 * e) / 6
            means = (-1, 0, -e)
            groups = [
                tuple(
                    v + (1 if k == 0 else -w / (1 - w)) * c * t
                    for v, t in zip(means, (1, -2, 1), strict=True)
                )
                for k in range(len(weights))
            ]
            assert all(
                sum(z * g[i] for z, g in zip(weights, groups, strict=True)) == means[i]
                for i in range(3)
            )
            a = sum((v - sum(means) / 3) ** 2 for v in means)
            b = sum(
                z * sum((x - y) ** 2 for x, y in zip(g, means, strict=True))
                for z, g in zip(weights, groups, strict=True)
            )
            factor = 4 * (1 - w) / w
            assert a / b == factor * (1 - e + e * e) / (1 + 2 * e) ** 2 < factor
            assert groups[0][0] - 2 * groups[0][1] + groups[0][2] == e
    # 换权反例。两个组的中型相对两端差为 1/2、-1，第二组权重 1/4。
    curves = [(0, F(1, 2), 0), (0, -1, 0)]
    mix = [F(3, 4) * x + F(1, 4) * y for x, y in zip(*curves, strict=True)]
    assert mix[1] > max(mix[0], mix[2])
    signed = [x - 2 * y + z for x, y, z in curves]
    assert signed == [-1, 2] and abs(signed[0]) < abs(signed[1])


def run():
    rows = original()
    assert counts(rows) == (1, 1, 2)
    alt = changed(rows)
    exact = integer_example(rows)
    assert anova(rows) == anova(alt) == anova(exact)
    for tag, x in [("原表", rows), ("连续", alt), ("半格", exact)]:
        cells = quantities(x)[0]
        print(
            tag, counts(x), "中减小", *(str(cells[k][0]) for k in product(*LEVELS[1:]))
        )
    print("半格、固定全部两因素的必要候选", lattice(rows))
    check_balanced_bound()


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("keep assertions")
    frozen()
    run()
