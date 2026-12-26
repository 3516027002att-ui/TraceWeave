"""按原测量顺序验收系数，不重拟合。需原始包及 pyreadr，或从该包导出的整数 CSV。"""

from pathlib import Path
import argparse
from hashlib import sha256
import json
import math
import sys
import tarfile
import tempfile
import re

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from prepare_pair_article import read_blocks  # noqa: E402

DATA = "43b5c1aeeb87de52537b9c094c0a1510344693c9f5f5c0d0721d92cc63327a8b"
BASIS = (0, 4, 2, 1, 6, 5, 3, 7)
names = "X1_0 X2_0 A_1 X1_1 X2_1 A_2 X1_2 X2_2 A_3 Y_B".split()


def load(f):
    return json.loads((HERE / f).read_bytes())


def digest(raw):
    return sha256(raw).hexdigest()


def source(pkg, csv_path=None):
    meta = load("../freeze.json")
    assert digest(pkg.read_bytes()) == meta["package"]
    with tarfile.open(pkg) as tar:
        raw = tar.extractfile("WeightIt/data/msmdata.rda").read()
        article = tar.extractfile(meta["member"]).read()
    assert digest(raw) == DATA
    assert digest(article) == load("../首轮/input.json")["article"]
    if csv_path:
        table = csv_path.read_bytes()
    else:
        import pyreadr

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "msmdata.rda"
            path.write_bytes(raw)
            df = pyreadr.read_r(str(path))["msmdata"]
            assert list(df) == names and df.shape == (7500, 10)
            assert (df.values.astype(int) == df.values).all()
            table = (
                df.astype(int).to_csv(index=False, lineterminator="\n").encode("ascii")
            )
    assert table.splitlines()[0].decode().split(",") == names
    assert (
        digest(table)
        == load("读数固定.json")["input"]
        == load("result.json")["data_sha256"]
    )
    x = np.array([list(map(int, row.split(b","))) for row in table.splitlines()[1:]])
    rows = read_blocks(article)
    assert rows[41][1].split() == names + [str(v) for v in x[:6].ravel()]
    return x, rows, table


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=3e-12, atol=5e-13)


def prob(z):
    return (1 + np.tanh(z / 2)) / 2


def grad(X, y, w, eta):
    assert np.linalg.matrix_rank(X) == X.shape[1]
    assert (w > 0).all() and np.all(np.isfinite(eta))
    p = prob(eta)
    assert np.all((p > 0) & (p < 1))
    score = np.max(abs(X.T @ (w * (y - p))))
    assert score < 1e-7, score
    return float(score)


def observed(x, d):
    # 1 / sigmoid(s z) = 1 + exp(-s z)。直接从整段频数取稳定化乘数。
    w = np.ones(len(x))
    errors = []
    for eq, col in zip(d["treatment"], (2, 5, 8), strict=True):
        X = np.column_stack((np.ones(len(x)), x[:, :col]))
        eta = X @ eq["coef"]
        y = x[:, col]
        errors.append(grad(X, y, np.ones(len(x)), eta))
        w *= 1 + np.exp((1 - 2 * y) * eta)
    print("三期处理方程最大得分残差", max(errors))
    g = x[:, [2, 5, 8]] @ np.array([4, 2, 1])
    counts = np.bincount(g)
    assert counts.tolist() == [d["counts"][f"{t:03b}"] for t in range(8)]
    return g, {"un": w, "st": w * counts[g] / len(x), "one": np.ones(len(x))}


def validate(x, d, g, weights):
    # 24列模型改按每个历史的3个参数验收。每人的预测用所在历史的单独系数。
    B = np.column_stack((np.ones(len(x)), x[:, :2]))
    X = np.column_stack((np.ones(len(x)), x[:, [2, 5, 8, 0, 1]]))
    y = x[:, -1]
    scores = []
    allpred = {}
    for name, w in weights.items():
        s = d[name]
        close(
            [sum(w), min(w), max(w), w @ w], [s["sum"], s["min"], s["max"], s["sum_sq"]]
        )
        calc = []
        for by, col in [(5, 2), (8, 5), (8, 2), (2, 1), (8, 1)]:
            means = [
                np.average(x[x[:, by] == v, col], weights=w[x[:, by] == v])
                for v in [0, 1]
            ]
            calc.append(means[1] - means[0])
        close(calc, s["balance"])
        coef = np.asarray(s["full"]["coef"]).reshape((3, 8))
        small = np.asarray(s["small"]["coef"])
        scores.append(grad(X, y, w, X @ small))
        preds = []
        for pattern in range(8):
            ix = g == pattern
            beta = coef @ np.array([(mask & pattern) == mask for mask in BASIS])
            eta = B @ beta
            scores.append(grad(B[ix], y[ix], w[ix], eta[ix]))
            preds.append(prob(eta))
            close(np.mean(preds[-1]), s["full"]["pred"][pattern])
            simplified = B @ small[[0, 4, 5]] + sum(
                b
                for mask, b in zip((4, 2, 1), small[1:4], strict=True)
                if mask & pattern
            )
            close(np.mean(prob(simplified)), s["small"]["pred"][pattern])
        allpred[name] = np.asarray(preds)
    print("按八个独立组复查，结局方程最大得分残差", max(scores))
    err = np.max(abs(allpred["un"] - allpred["st"]))
    print("60,000 对逐行预测最大差", err)
    assert err < 1e-7


def check_printed(d, rows):
    assert (
        "weightit = W," in rows[86][1]
        and "A_1 * A_2 * A_3 * (X1_0 + X2_0)" in rows[86][1]
    )
    assert "avg_predictions(fit," in rows[88][1]
    assert "bal.tab(W," in rows[68][1] and "which.time = .all" in rows[68][1]
    yy = re.findall(r"^##\s+([01])\s+([01])\s+([01])\s+(0\.\d+)", rows[89][1], re.M)
    assert ["".join(i[:3]) for i in yy] == [f"{j:03b}" for j in range(8)]
    est = [float(v[-1]) for v in yy]
    diff = list(
        map(
            float,
            re.findall(r"^##\s+\(b\d\) - \(b1\)\s+(-?\d+\.\d+)", rows[94][1], re.M),
        )
    )
    assert len(diff) == 7
    bal = rows[69][1].split("Treatment: ")[1:]
    assert len(bal) == 3
    val = [
        float(re.search(r"^## " + v + r"\s+Binary\s+(-?\d+\.\d+)", bal[i], re.M)[1])
        for i, v in [(1, "A_1"), (2, "A_2"), (2, "A_1"), (0, "X2_0"), (2, "X2_0")]
    ]
    for name in ("un", "st", "one"):
        a = np.array(d[name]["full"]["pred"])
        found = [
            int(sum(abs(a - est) <= 0.0005)),
            int(sum(abs(a[1:] - a[0] - diff) <= 0.00005)),
            int(sum(abs(np.array(d[name]["balance"]) - val) <= 0.0005)),
        ]
        print(name, "印刷概率、差、平衡吻合数", found)
        if name in ("st", "un"):
            assert found[:2] == [8, 7]
        if name == "st":
            assert found[2] == 5
            assert abs(math.log(a[7] / a[0]) + 0.487) <= 0.0005
            assert abs(a[7] - a[0] + 0.265) <= 0.0005
        if name == "un":
            assert found[2] == 0
    for model in ("full", "small"):
        dmax = max(
            abs(u - v)
            for u, v in zip(d["un"][model]["pred"], d["st"][model]["pred"], strict=True)
        )
        assert dmax < 1e-7 if model == "full" else dmax > 1e-5
        print(model, "平均预测最大差", dmax)
    assert (
        min(abs(d["un"]["balance"][0] - 0.130), abs(d["st"]["balance"][0] - 0.130))
        < 0.0005
    )


if __name__ == "__main__":
    assert __debug__
    cli = argparse.ArgumentParser()
    cli.add_argument("package", type=Path)
    cli.add_argument("--csv", type=Path)
    cli.add_argument("--export", type=Path)
    args = cli.parse_args()
    for f, h in load("读数固定.json")["files"].items():
        assert digest((HERE / f).read_bytes()) == h
    x, rows, table = source(args.package, args.csv)
    if args.export:
        with args.export.open("xb") as out:
            out.write(table)
    d = load("result.json")
    g, weights = observed(x, d)
    validate(x, d, g, weights)
    check_printed(d, rows)
