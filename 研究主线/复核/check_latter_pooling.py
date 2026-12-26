"""仅用已读出的正范数，复核跨读点合并。无模型依赖。
python -B -X utf8 check_latter_pooling.py
"""

from math import log10, sqrt

# 每行依次为 74 的 latter、former，75 的 latter、former。保留 10 位有效数字。
TABLE = {
    (0, "p"): (2.564180648e-86, 1.074794557e-85, 1.327896594e-87, 2.068548205e-87),
    (0, "f"): (2.845300603e-22, 9.617548375e-22, 1.387805390e-23, 3.100723753e-23),
    (0, "n"): (1.637993552e-57, 2.180525002e-56, 4.347185080e-58, 9.624911607e-58),
    (1, "p"): (1.570284954e-30, 8.792157776e-30, 1.269134549e-31, 2.867021829e-31),
    (1, "f"): (4.755950942e-64, 8.995298061e-64, 1.431397668e-65, 5.715966139e-65),
    (1, "n"): (1.961502071e-99, 3.263115377e-98, 6.800916058e-100, 1.495804160e-99),
    (2, "n"): (1.456251089e-61, 1.109988630e-61, 1.957286844e-62, 3.600371449e-62),
}


def bounds(t):
    quot = {key: (a / b, c / d) for key, (a, b, c, d) in t.items()}
    r = {key: tuple(map(log10, p)) for key, p in quot.items()}

    def diff(k, i, j):
        return tuple(x - y for x, y in zip(r[k, i], r[k, j], strict=True))

    a, b = diff(0, "f", "p")
    c, d = diff(1, "p", "f")
    assert b < 0 < a and c < 0 < d
    low = -b / (a - b)
    high = d / (d - c)
    assert low > high
    w = (d - b) / (a - b - c + d)
    best = w * a + (1 - w) * b
    assert 0 < w < 1 and abs(best - (w * c + (1 - w) * d)) < 1e-12 and best < 0
    print("两项说明的对数差", (a, b), (c, d))
    print("权重须超过、又须低于；最佳共同最小差", low, high, w, best)
    x = max(quot[0, "n"])
    y = min(quot[2, "n"])
    z = sqrt(y / x)
    assert x < y
    print("原名称上界、提及下界、后者/前者、相对容差", x, y, y / x, (z - 1) / (z + 1))
    # 事后找能配对两项说明的幂次及权重。此例不用于声称在未见材料上的成功。
    for weight in (1, 24000):

        def h(row):
            a, b, c, d = (x / row[1] for x in row)
            return log10((a**3 + weight * c**3) / (b**3 + weight * d**3)) / 3

        y = {k: h(row) for k, row in t.items()}
        u, v, m = y[0, "f"] - y[0, "p"], y[1, "p"] - y[1, "f"], y[0, "n"] - y[2, "n"]
        assert (u > 0 and v > 0) == (weight == 24000) and m < 0
        print("事后立方合并", weight, u, v, m)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit(__doc__)
    bounds(TABLE)
