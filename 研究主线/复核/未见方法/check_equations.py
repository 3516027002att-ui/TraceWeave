"""从公开文章印刷数独立核算。精确有理数走工具变量矩阵，浮点仅作输出及平方根对照。"""

from fractions import Fraction as R
from pathlib import Path
from hashlib import sha256
import argparse
import csv
import math
import json
import re
import sys
import tarfile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from prepare_pair_article import read_blocks
from prepare import PKGS


def dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


def tr(x):
    return list(zip(*x, strict=True))


def mv(A, x):
    return [dot(r, x) for r in A]


def mm(A, B):
    return [mv(tr(B), r) for r in A]


def minus(a, b):
    return [x - y for x, y in zip(a, b, strict=True)]


def inv(A):
    n = len(A)
    z = [list(row) + [R(i == j) for j in range(n)] for i, row in enumerate(A)]
    for j in range(n):
        k = next(i for i in range(j, n) if z[i][j])
        z[j], z[k] = z[k], z[j]
        pivot = z[j][j]
        z[j] = [a / pivot for a in z[j]]
        for i in range(n):
            if i == j:
                continue
            z[i] = minus(z[i], [v * z[i][j] for v in z[j]])
    return [row[n:] for row in z]


def close(a, b):
    assert len(a) == len(b)
    assert max(abs(float(u) - float(v)) for u, v in zip(a, b, strict=True)) < 1e-8


def quartiles(x):
    a = sorted(x)
    vals = []
    for i in range(5):
        j, r = divmod(i * (len(x) - 1), 4)
        vals.append(((4 - r) * a[j] + r * a[min(j + 1, len(x) - 1)]) / 4)
    return vals


def printed(a, s):
    y = R(s)
    return abs(float(a) - float(y)) < 0.5 * 10 ** (-len(s.split(".")[1]))


def check_eq(data, d):
    q, p = [list(map(R, d["mean"][k])) for k in ("Q", "P")]
    assert [a + b / 4 for a, b in zip(q, p)] == [R("96.5"), R(".30"), 0, 0]
    assert [a - b * R(".15") for a, b in zip(q, p)] == [
        R("62.5"),
        0,
        R(".20"),
        R(".36"),
    ]
    assert q[1] == R("0.1125") and R("11.25") == 100 * q[1]
    wrong = q[:]
    wrong[1] = R("11.25")
    e = [
        max(abs(row[k] - dot([R(1)] + row[3:], v)) for row in data)
        for v, k in [(q, 1), (p, 2), (wrong, 1)]
    ]
    close(e[:2], d["maxresid"])
    print("均值与印刷数据最大绝对偏差，Q、P、按11.25的Q", list(map(float, e)))


def second(name, X, Z, y, d, table):
    ZZ = mm(tr(Z), Z)
    # H = P_Z X。用 IV 方程 H'X b = H'y 求系数。
    H = mm(Z, mm(inv(ZZ), mm(tr(Z), X)))
    assert mm(tr(H), X) == mm(tr(H), H)
    G = inv(mm(tr(H), X))
    b = mv(G, mv(tr(H), y))
    close(b, d["b"])
    df = len(y) - len(b)
    fitx, fith = mv(X, b), mv(H, b)
    r, s = minus(y, fitx), minus(y, fith)
    delta = minus(fitx, fith)
    assert any(delta) and minus(s, r) == delta
    assert mv(tr(Z), r) == mv(tr(Z), s) and not any(mv(tr(H), r))
    # 改响应的正交分量，令两种残差同范数，保留Z'y及系数。
    D = dot(delta, delta)
    step = (dot(r, r) - dot(s, s)) / (2 * D)
    y1 = [a + step * z for a, z in zip(y, delta)]
    assert mv(tr(Z), y1) == mv(tr(Z), y) and mv(G, mv(tr(H), y1)) == b
    r1, s1 = minus(y1, fitx), minus(y1, fith)
    assert dot(r1, r1) == dot(s1, s1)
    assert dot(delta, r1) / D == R(-1, 2) and dot(delta, s1) / D == R(1, 2)
    print(
        name,
        "观测20项差非零数",
        sum(a != 0 for a in delta),
        "差平方和",
        float(D),
        "构造步长",
        float(step),
        "新响应范围",
        float(min(y1)),
        float(max(y1)),
    )
    if table:
        lines = table.splitlines()
        obs_q = lines[6].split()[1:]
        pairs = [t.split()[2:4] for t in lines[10 : 10 + len(b)]]
        obs_b, obs_se = tr(pairs)
        obs_sig = re.search("Residual standard error: ([.0-9]+)", table)[1]
        assert len(obs_q) == 5 and all(
            printed(a, c) for a, c in zip(b, obs_b, strict=True)
        )
    for k, v in [("r", r), ("s", s)]:
        R2 = dot(v, v) / df
        se = [math.sqrt(G[i][i] * R2) for i in range(len(b))]
        sigma = math.sqrt(R2)
        quant = quartiles(v)
        close([sigma], [d[k]["sigma"]])
        close(se, d[k]["se"])
        close(quant, d[k]["q"])
        close(v, d[k]["values"])
        if table:
            res = [
                sum(printed(a, c) for a, c in zip(vals, ref, strict=True))
                for vals, ref in [(se, obs_se), (quant, obs_q), ([sigma], [obs_sig])]
            ]
            if k == "r":
                assert res == [len(b), 5, 1]
            print(name, k, "与表相符[标准误,五分位,残差标准差]", res, "sigma", sigma)
    print("原版方向读数", float(dot(delta, r) / D), float(dot(delta, s) / D))


def main(pkg, compare):
    data = list(csv.reader((ROOT / "回代/data.csv").read_text().splitlines()))
    assert data[0] == ["year", "Q", "P", "D", "F", "A"]
    xy = [list(map(R, row)) for row in data[1:]]
    d = json.loads((ROOT / "回代/solve.json").read_bytes())
    table = [None, None]
    if pkg:
        assert sha256(pkg.read_bytes()).hexdigest() == PKGS["ivreg_0.6-8"][0]
        with tarfile.open(pkg) as t:
            raw = t.extractfile(
                "ivreg/inst/doc/Diagnostics-for-2SLS-Regression.html"
            ).read()
            words = (
                t.extractfile("ivreg/inst/doc/Diagnostics-for-2SLS-Regression.Rmd")
                .read()
                .decode()
                .splitlines()
            )
            code = t.extractfile("ivreg/R/ivreg.fit.R").read().decode().splitlines()
            src = t.extractfile("ivreg/data/Kmenta.RData").read()
        assert "11.25 D" in words[149] and "0.1125*D" in words[353]
        assert (
            "lm.fit(z, x" in code[114]
            and "xz <- as.matrix(auxreg$fitted.values)" in code[116]
        )
        assert (
            "lm.fit(xz, y" in code[178]
            and "x[, ok" in code[199]
            and "res <- y - yhat" in code[201]
        )
        assert (
            "residuals = res" in code[213] and "residuals2 = fit$residuals" in code[215]
        )
        rows = read_blocks(raw)
        assert [s.split()[1:] for s in rows[40][1].splitlines()[1:]] == data[1:]
        assert "11.25 D" in rows[45][1] and "0.1125*D" in rows[161][1]
        table = [rows[i][1] for i in [49, 51]]
        if compare:
            import tempfile
            import pyreadr

            with tempfile.TemporaryDirectory() as tmp:
                f = Path(tmp) / "Kmenta.RData"
                f.write_bytes(src)
                frame = pyreadr.read_r(str(f))["Kmenta"]
                assert list(frame) == data[0][1:] and len(frame) == 20
                for a, b in zip(frame.values, xy, strict=True):
                    close(a, b[1:])
                print("包内Kmenta与印刷表的100个数值一致，容差1e-8")
    check_eq(xy, d)
    year, y, P, D, F, A = tr(xy)
    assert list(year) == list(range(1922, 1942))
    ones = [R(1)] * 20
    Z = tr([ones, D, F, A])
    for label, columns, s in zip(
        ["demand", "supply"], [[D], [F, A]], table, strict=True
    ):
        second(label, tr([ones, P, *columns]), Z, y, d[label], s)


if __name__ == "__main__":
    assert __debug__
    ap = argparse.ArgumentParser()
    ap.add_argument("--package", type=Path)
    ap.add_argument("--compare", action="store_true")
    args = ap.parse_args()
    if args.compare and not args.package:
        ap.error("compare requires package")
    main(args.package, args.compare)
