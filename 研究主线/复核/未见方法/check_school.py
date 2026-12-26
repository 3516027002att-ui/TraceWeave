"""用发布表、恰好识别的工具变量方程、分块正交投影核对执行摘要。不写原始个体记录。"""

import argparse
import json
import gzip
import math
import tarfile
import tempfile
from pathlib import Path
from hashlib import sha256
from prepare import PKGS

ROOT = Path(__file__).resolve().parent
DF = 3003
labels = {3: "经验二次", 4: "族裔变量"}


def read(p):
    return json.loads(p.read_bytes())


def close(a, b, tol=5e-8):
    if isinstance(a, (float, int)):
        assert math.isclose(a, b, rel_tol=tol, abs_tol=tol), (a, b)
    else:
        for x, y in zip(a, b, strict=True):
            close(x, y, tol)


def table():
    x = json.loads(gzip.decompress((ROOT / "c/verify.json.gz").read_bytes()))
    out = {}
    for k, i in (("ols", 24), ("iv", 33)):
        s = x["rows"][i][1].split("Coefficients:")[1].split("---")[0]
        # 第二张表先列额外诊断，末尾才有显著性图例。
        s = s.split("Diagnostic tests:")[0]
        t = []
        for line in s.splitlines():
            cells = line.replace("poly(experience, 2)", "poly").split()
            if len(cells) < 5 or cells[1] == "Estimate":
                continue
            if cells[0] != "##":
                continue
            t.append(cells[1:4])
        assert [v[0] for v in t] == [
            "(Intercept)",
            "education",
            "poly1",
            "poly2",
            "ethnicityafam",
            "smsayes",
            "southyes",
        ]
        out[k] = t
    return out


def fits(a):
    assert a["n"] == 3010 and a["rank"][:3] == [7, 7, 7]
    known = table()
    for k in ["ols", "iv"]:
        q = a[k]
        for j, (_, bs, ss) in enumerate(known[k]):
            for value, literal in ((q["b"][j], bs), (q["se"][j], ss)):
                err = 0.5 * 10 ** (-len(literal.split(".")[1]))
                assert abs(float(literal) - value) < err, (j, value, literal)
        assert min(q["v"]) > 0 and q["base"] >= 0
        close(q["rss"], q["base"] + a["T"])
        close(q["se"], [math.sqrt(v * q["rss"] / DF) for v in q["v"]])
        for line, r in zip(q["grid"], [0, 0.25, 0.5, 1, 1.5, 2, 4, 8], strict=True):
            r0, b, rss, se = (
                [line[key] for key in ("r", "b", "rss", "se")]
                if isinstance(line, dict)
                else line
            )
            assert r0 == r
            close(b, q["b"])
            close(rss, q["base"] + r * r * a["T"])
            close(se, [math.sqrt(v * rss / DF) for v in q["v"]])
    print("印刷系数和标准误共28格、两种拟合各8个剖面均通过")


def derive(a):
    A, B = a["ols"], a["iv"]
    C = B["base"] - A["base"]
    close(C, B["rss"] - A["rss"])
    assert C > 0 and all(v >= u - 1.0e-9 for u, v in zip(A["v"], B["v"]))
    print("秩", a["rank"], "基准平方和", A["base"], B["base"], "差", C, "T", a["T"])
    cuts = []
    stats = {}
    for i, name in labels.items():
        u, v = abs(A["b"][i]), abs(B["b"][i])
        s, t = A["se"][i], B["se"][i]
        coeff = math.log(u / v)
        error = math.log(t / s)
        close(coeff + error, math.log((u / s) / (v / t)))
        assert (
            u / s > 1.96
            and v / s > 1.96
            and v / t < 1.96
            and (u / t > 1.96) == (i == 4)
        )
        ratio = math.sqrt(B["v"][i] / A["v"][i])
        q0 = C / (ratio**2 - 1)
        stats[name] = dict(
            cross=[u / s, u / t, v / s, v / t],
            logs=[coeff, error, coeff + error],
            k=ratio,
            stationary_S=q0,
        )
        for lab, q in [("ols", A), ("iv", B)]:
            z = (q["b"][i] / 1.96) ** 2 * DF / q["v"][i] - q["base"]
            cuts.append((z, lab, name))
    print("两处交叉比值、对数变化、比例因子、绝对差转折点", stats)
    print("T临界点", sorted(cuts))
    rows = []
    test_points = sorted(set([0, a["T"]] + [z for z, _, _ in cuts if z > 0]))
    for z in sorted(
        set(
            [0, a["T"]]
            + [(x + y) / 2 for x, y in zip(test_points, test_points[1:])]
            + [max(test_points) * 2]
        )
    ):
        tt = [
            abs(q["b"][i]) / math.sqrt((q["base"] + z) * q["v"][i] / DF)
            for i in labels
            for q in [A, B]
        ]
        rows.append([z, tt])
        print("T、经验OLS/IV、族裔OLS/IV", round(z, 5), [round(t, 6) for t in tt])
    return json.loads(
        json.dumps(
            dict(
                ranks=a["rank"],
                bases=[A["base"], B["base"]],
                C=C,
                T=a["T"],
                statistics=stats,
                cuts=sorted(cuts),
                rows=rows,
            )
        )
    )


def original(a, arc):
    import numpy as np
    import rdata

    assert sha256(arc.read_bytes()).hexdigest() == PKGS["ivreg_0.6-8"][0]
    with tarfile.open(arc) as tar:
        raw = tar.extractfile("ivreg/data/SchoolingReturns.RData").read()
    assert (
        sha256(raw).hexdigest()
        == "65e8ea397609785afd04ee72ff60b2bae1022200cb527c9906d3870a0eb6ce3c"
    )
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "SchoolingReturns.RData"
        p.write_bytes(raw)
        # 直接解析归档的 ALTREP 字段。与执行者使用的 pyreadr 路径独立。
        df = rdata.read_rda(p)["SchoolingReturns"]
    n = len(df)
    assert n == 3010 and not df.iloc[:, :8].isna().any().any()
    assert ((df.age - df.education - 6) == df.experience).all()
    ones = np.ones(n)
    columns = [
        (df[k] == v).to_numpy(float)
        for k, v in (
            ("ethnicity", "afam"),
            ("smsa", "yes"),
            ("south", "yes"),
            ("nearcollege", "yes"),
        )
    ]
    assert [sum(c) for c in columns] == [703, 2146, 1215, 2053]

    def poly(v):
        v = np.array(v, dtype=float)
        Q, R = np.linalg.qr(np.column_stack([ones, v, v * v]))
        return Q[:, 1:] * np.sign(np.diag(R)[1:])

    X = np.column_stack([ones, df.education, poly(df.experience), *columns[:3]])
    Z = np.column_stack([ones, columns[3], poly(df.age), *columns[:3]])
    y = np.log(df.wage.to_numpy(float))
    # 该资料有同样多的工具与解释列，可直接解 Z'Xb = Z'y。
    ox = np.linalg.inv(X.T @ X)
    oz = np.linalg.inv(Z.T @ X)
    co = ox @ (X.T @ y)
    ci = oz @ (Z.T @ y)
    V = oz @ (Z.T @ Z) @ oz.T
    assert min(np.linalg.eigvalsh(V - ox)) > -1.0e-9
    assert np.linalg.matrix_rank(Z.T @ X) == 7
    # X 已含常数、经验一次与教育，故年龄一次落在 X 中。新方向由邻近和年龄平方给出。
    ext = Z[:, [1, 3]]
    E = ext - X @ (ox @ (X.T @ ext))
    assert np.linalg.matrix_rank(E) == 2
    place = np.column_stack((X, Z))
    assert np.linalg.matrix_rank(place) == 9 == a["rank"][3]
    common = X @ co + E @ np.linalg.solve(E.T @ E, E.T @ y)
    close(float(np.sum((y - common) ** 2)), a["T"])
    assert np.max(abs(place.T @ (y - common))) < 1.0e-6
    for k, coef, mat in (("ols", co, ox), ("iv", ci, V)):
        q = a[k]
        close(coef.tolist(), q["b"])
        close(np.diag(mat).tolist(), q["v"])
        close(float(np.sum((common - X @ coef) ** 2)), q["base"])
        close(float(np.sum((y - X @ coef) ** 2)), q["rss"])
    close(float(np.sum((X @ (co - ci)) ** 2)), a["iv"]["rss"] - a["ols"]["rss"])
    print("给定原件，工具方程和两列补空间独立复算通过")


if __name__ == "__main__":
    assert __debug__
    p = argparse.ArgumentParser()
    p.add_argument("--agg", type=Path, default=ROOT / "两表/agg.json")
    p.add_argument("--package", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--check", type=Path)
    args = p.parse_args()
    a = read(args.agg)
    fits(a)
    if args.package:
        original(a, args.package)
    x = derive(a)
    if args.out:
        with args.out.open("x", encoding="utf8") as f:
            json.dump(x, f, indent=1, ensure_ascii=False)
    if args.check:
        assert x == read(args.check)
