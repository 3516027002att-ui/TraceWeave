"""用归档十进制摘要作精确代数核验。检查上游数据时可附 --csv。"""

from fractions import Fraction as F
from itertools import product, combinations
from pathlib import Path
import argparse
import json

ROOT = Path(__file__).resolve().parent
PAT = list(product((0, 1), repeat=3))
X, Y, Z = map(list, zip(*PAT))
ALT = [(-1) ** sum(s) for s in PAT]


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def moments(p):
    return [dot(p, v) for v in (X, Y, Z)]


def rows(b):
    return [(Y, X), (Z, Y), (Z, X), (X, b), (Z, b)]


def D(p, b):
    def diff(h, t):
        pos, neg = [
            sum(w * v for w, x, v in zip(p, h, t, strict=True) if x == k)
            / sum(w for w, x in zip(p, h, strict=True) if x == k)
            for k in (1, 0)
        ]
        return pos - neg

    return [diff(h, t) for h, t in rows(b)]


def jac(p, b):
    # 以 cov(H,T)/var(H) 求导，最后一格补足总和。
    out = []
    for (h, t), d in zip(rows(b), D(p, b), strict=True):
        x, y = dot(p, h), dot(p, t)
        v = [
            (a * c - a * y - c * x - d * a * (1 - 2 * x)) / (x * (1 - x))
            for a, c in zip(h, t, strict=True)
        ]
        out.append([z - v[7] for z in v[:7]])
    return out


def determinant(rows):
    a = [list(map(F, v)) for v in rows]
    det = F(1)
    for j in range(len(a)):
        k = next((i for i in range(j, len(a)) if a[i][j]), None)
        if k is None:
            return F(0)
        if k != j:
            a[j], a[k] = a[k], a[j]
            det = -det
        lead = a[j][j]
        det *= lead
        for k in range(j + 1, len(a)):
            c = a[k][j] / lead
            a[k] = [x - c * y for x, y in zip(a[k], a[j], strict=True)]
    return det


def cells(u, v, w, t, d):
    m = u * v + d[0] * v * (1 - v)
    n = v * w + d[1] * w * (1 - w)
    h = u * w + d[2] * w * (1 - w)
    return [
        1 - u - v - w + m + n + h - t,
        w - h - n + t,
        v - m - n + t,
        n - t,
        u - m - h + t,
        h - t,
        m - t,
        t,
    ]


def certify(p, b):
    d = D(p, b)
    m = moments(p)
    assert cells(*m, p[-1], d) == p
    for idx in range(3):

        def residual(x, t):
            s = m.copy()
            s[idx] = F(x)
            q = cells(*s, t, d)
            return [
                dot(q, [v * (w - s[k]) for w, v in zip(axis, b, strict=True)])
                - d[j + 3] * s[k] * (1 - s[k])
                for j, (k, axis) in enumerate(((0, X), (2, Z)))
            ]

        def poly(x):
            a, c = residual(x, 0)
            r, s = residual(x, 1)
            return a * s - c * r

        # 常数项，两种动一次比例时最高二次，动第三期时最高三次。
        base = poly(0)
        v0, v1, v2 = poly(-1), poly(1), poly(2)
        quad = (v0 + v1 - 2 * base) / 2
        cubic = (v2 - base - 4 * quad - v1 + v0) / 6
        linear = (v1 - v0) / 2 - cubic
        co = [base, linear, quad, cubic]
        for k in [F(1, 2), F(3), F(5), m[idx]]:
            assert poly(k) == sum(k**j * a for j, a in enumerate(co))
        assert poly(m[idx]) == 0
        # 全局严格单调。第三个情形的一阶导数是凸二次，端点均负。
        if idx == 0:
            assert not cubic and linear < 0 and quad < 0
        if idx == 1:
            assert not cubic and linear > 0 and quad > 0
        if idx == 2:
            assert cubic > 0 and linear < 0 and linear + 2 * quad + 3 * cubic < 0
        a, c = residual(m[idx], 0)
        r, s = residual(m[idx], 1)
        assert r != a and -a / (r - a) == p[-1] and c + (s - c) * p[-1] == 0
        print(
            "未给期",
            idx + 1,
            "低至高次系数",
            [f"{float(v):.9g}" for v in co],
            "恢复111",
            float(-a / (r - a)),
        )
    j = jac(p, b)
    J = [[F(x - r[-1]) for x in r[:7]] for r in (X, Y, Z)]
    vals = [determinant(j + [J[a], J[c]]) for a, c in combinations(range(3), 2)]
    assert all(vals)
    print("两项补查的三个七阶行列式", [float(t) for t in vals])
    return j


def check_csv(csv_path, g):
    import numpy as np
    from check_data import observed, load
    from hashlib import sha256

    assert sha256(csv_path.read_bytes()).hexdigest() == load("读数固定.json")["input"]
    x = np.loadtxt(csv_path, dtype=int, delimiter=",", skiprows=1)
    groups, wt = observed(x, load("result.json"))
    w = wt["st"]
    raw = np.bincount(groups, weights=w)
    mean = np.bincount(groups, weights=w * x[:, 1]) / raw
    np.testing.assert_allclose(
        raw / sum(w), list(map(float, g["p"])), atol=1e-13, rtol=0
    )
    np.testing.assert_allclose(mean, list(map(float, g["b"])), atol=1e-13, rtol=0)
    for a, h in zip(["12", "13", "23"], [(X, Y), (X, Z), (Y, Z)]):
        matrix = np.array(jac(g["unit_p"], g["b"]), dtype=float)
        np.testing.assert_allclose(
            np.linalg.svd(matrix, compute_uv=False),
            list(map(float, g["sv5"])),
            rtol=1e-10,
        )
        matrix = np.vstack((matrix, np.array(h)[:, :-1] - 1))
        np.testing.assert_allclose(
            np.linalg.svd(matrix, compute_uv=False),
            list(map(float, g["sv7"][a])),
            rtol=1e-10,
        )
    print("按原分组验算 p、b 与奇异值通过")


def check_round(p, b, data):
    def convert(a):
        return [F(k) for k in a]

    d = D(p, b)
    assert d == convert(data["d0"])
    slope = [dot(r, ALT[:7]) for r in jac(p, b)]
    assert slope == convert(data["derivative"])
    for digits, edge in enumerate(data["endpoints"], 3):
        scale = 10**digits
        lo = max(-v for a, v in zip(ALT, p, strict=True) if a > 0)
        hi = min(v for a, v in zip(ALT, p, strict=True) if a < 0)
        for z, dz in zip(d, slope, strict=True):
            assert (z * scale).denominator != 2
            rounded = F(round(z * scale), scale)
            if not dz:
                continue
            e = sorted(
                (
                    (rounded - z - F(1, 2 * scale)) / dz,
                    (rounded - z + F(1, 2 * scale)) / dz,
                )
            )
            lo, hi = max(lo, e[0]), min(hi, e[1])
        assert [lo, hi] == convert(edge) and lo < 0 < hi
        if digits == 3:
            assert lo == F(data["lo"]) and hi == F(data["hi"])
            for u, item in zip([lo / 2, hi / 2], data["examples"], strict=True):
                assert F(item["t"]) == u
                q = [a + c * u for a, c in zip(p, ALT, strict=True)]
                assert q == convert(item["q"]) and D(q, b) == convert(item["d"])
                assert all(
                    sum(a for a, k in zip(p, PAT, strict=True) if (k[i], k[j]) == xy)
                    == sum(a for a, k in zip(q, PAT, strict=True) if (k[i], k[j]) == xy)
                    for i, j in combinations(range(3), 2)
                    for xy in product((0, 1), repeat=2)
                )
        print("小数位", digits, "开区间", float(lo), float(hi))
    assert len(data["endpoints"]) == 6


if __name__ == "__main__":
    assert __debug__
    cli = argparse.ArgumentParser()
    cli.add_argument("--csv", type=Path)
    cli.add_argument("--rounded", type=Path)
    args = cli.parse_args()
    g = json.loads((ROOT / "五项/groups.json").read_bytes(), parse_float=F)
    p = [x / sum(g["p"]) for x in g["p"]]
    b = g["b"]
    q = [x / sum(g["q"]) for x in g["q"]]
    assert g["success"] and g["chosen"] == "12" and min(p + q) > 0
    g["unit_p"] = p

    def difference(a, c):
        return max(abs(x - y) for x, y in zip(a, c, strict=True))

    assert difference(D(p, b), g["d0"]) < F(1, 10**12)
    assert difference(D(q, b), g["d1"]) < F(1, 10**12)
    assert difference(D(q, b), D(p, b)) < F(1, 10**9)
    assert difference([a / c for a, c in zip(q, p, strict=True)], g["ratio"]) < F(
        1, 10**12
    )
    assert max(abs(x - 1) for x in g["ratio"]) > F(1, 1000)
    assert abs(moments(q)[0] - moments(p)[0] - F(1, 500)) < F(1, 10**9)
    assert abs(moments(q)[1] - moments(p)[1]) < F(1, 10**9)
    J = certify(p, b)
    assert max(difference(a, c) for a, c in zip(J, g["jacobian"], strict=True)) < F(
        1, 10**12
    )
    assert difference([dot(t, ALT[:7]) for t in J], g["alternating"]) < F(1, 10**12)
    print("正数重构的五差最大误差", float(difference(D(q, b), D(p, b))))
    if args.csv:
        check_csv(args.csv, g)
    if args.rounded:
        check_round(p, b, json.loads(args.rounded.read_bytes()))
