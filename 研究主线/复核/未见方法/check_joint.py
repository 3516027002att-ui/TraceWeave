"""对同一份 y 追查两条式子。以原表十进制数为有理数。"""

from check_equations import ROOT, R, tr, mm, mv, inv, dot, minus, close
import json
import csv


def plus(v, w):
    return [x + y for x, y in zip(v, w, strict=True)]


def times(c, v):
    return [c * x for x in v]


def sq(v):
    return dot(v, v)


def check():
    data = [
        list(map(R, r))
        for r in list(csv.reader((ROOT / "回代/data.csv").read_text().splitlines()))[1:]
    ]
    _, y, P, D, F, A = tr(data)
    one = [R(1)] * len(y)
    Z = tr([one, D, F, A])
    project = mm(Z, mm(inv(mm(tr(Z), Z)), tr(Z)))
    u = minus(P, mv(project, P))
    U = sq(u)
    assert U and all(u) and not any(mv(tr(Z), u))
    fit = {}
    actual = json.loads((ROOT / "回代/solve.json").read_bytes())
    for k, x in [("demand", [one, P, D]), ("supply", [one, P, F, A])]:
        X = tr(x)
        H = mm(project, X)
        T = mm(inv(mm(tr(H), H)), tr(H))
        b = mv(T, y)
        close(b, actual[k]["b"])
        mu, nu = mv(X, b), mv(H, b)
        assert minus(mu, nu) == times(b[1], u)
        fit[k] = (T, b, mu, nu)
    a, b0 = [v[1][1] for v in fit.values()]
    assert a < 0 < b0
    bound = U * abs(a * b0)
    assert bound == U * abs(a * b0 * (a - b0)) / (abs(a) + abs(b0))
    print("价格正交分量平方和", float(U), "两个价格系数", float(a), float(b0))
    print("两方程中较大绝对平方和差的下界", float(bound))
    print("相应残差方差绝对差至少", float(bound / 17))
    T, b, mu, nu = fit["supply"]
    ymid = times(R(1, 2), plus(mu, nu))
    assert mv(project, y) == nu and mv(tr(Z), ymid) == mv(tr(Z), y)
    print("供给中点的范围", float(min(ymid)), float(max(ymid)))

    def test(w):
        assert mv(tr(Z), w) == mv(tr(Z), y)
        v = dot(u, w) / U
        out = []
        for k, (T, c, m, n) in fit.items():
            assert mv(T, w) == c
            r, s = minus(w, m), minus(w, n)
            delta = sq(r) - sq(s)
            assert delta == c[1] * U * (c[1] - 2 * v)
            assert dot(u, s) - dot(u, r) == U * c[1]
            out.append(abs(delta))
        assert max(out) >= bound
        return out

    r, s = minus(ymid, mu), minus(ymid, nu)
    assert times(-1, r) == s and all(r) and all(x * x == z * z for x, z in zip(r, s))
    assert dot(u, r) < 0 < dot(u, s)
    assert test(ymid)[1] == 0
    # 同时达到最大绝对误差的下界
    w = plus(y, times((a + b0) / 2 - dot(u, y) / U, u))
    assert test(w) == [bound, bound]
    print("下界可达，响应范围", float(min(w)), float(max(w)))
    for label, resp in [("原文", y), ("供给逐项等幅", ymid), ("共同下界", w)]:
        print(label, "两条平方和绝对差", list(map(float, test(resp))))
    # 逐实测值核单点定位，不涉及改变作者的计算
    print("供给中点首个带符号例", float(r[0]), float(s[0]))


if __name__ == "__main__":
    assert __debug__
    check()
