"""从 R 原件制作只含汇总矩阵的重算输入。无逐人输出。"""

import argparse
import io
import json
import tarfile
from hashlib import sha256
from pathlib import Path
import numpy as np
import rdata
from prepare import PKGS

ROOT = Path(__file__).resolve().parent
ORDER = [
    "constant",
    "education",
    "experience1",
    "experience2",
    "ethnicity",
    "smsa",
    "south",
]


def original(path):
    assert sha256(path.read_bytes()).hexdigest() == PKGS["ivreg_0.6-8"][0]
    with tarfile.open(path) as pkg:
        src = pkg.extractfile("ivreg/data/SchoolingReturns.RData").read()
    assert (
        sha256(src).hexdigest()
        == "65e8ea397609785afd04ee72ff60b2bae1022200cb527c9906d3870a0eb6ce3c"
    )
    df = rdata.read_rda(io.BytesIO(src))["SchoolingReturns"]
    assert len(df) == 3010 and not df.iloc[:, :8].isna().any().any()
    one = np.ones(len(df))
    indicators = [
        (df[k] == s).to_numpy(float)
        for k, s in [
            ("ethnicity", "afam"),
            ("smsa", "yes"),
            ("south", "yes"),
            ("nearcollege", "yes"),
        ]
    ]
    assert [int(t.sum()) for t in indicators] == [703, 2146, 1215, 2053]

    def orthogonal(series):
        v = series.to_numpy(float)
        centered = v - v.mean()
        basis = centered / np.linalg.norm(centered)
        sq = centered**2
        poly = sq - sq.mean() - (sq @ basis) * basis
        return basis, poly / np.linalg.norm(poly)

    X = np.column_stack(
        [one, df.education, *orthogonal(df.experience), *indicators[:3]]
    )
    Z = np.column_stack([one, indicators[3], *orthogonal(df.age), *indicators[:3]])
    y = np.log(df.wage.to_numpy(float))
    assert np.linalg.matrix_rank(np.column_stack([X, Z])) == 9
    return X, Z, y


def release(pkg):
    X, Z, y = original(pkg)
    x = X.T @ X
    a = np.linalg.solve(x, X.T @ y)
    b = np.linalg.solve(Z.T @ X, Z.T @ y)
    z = np.linalg.solve(Z.T @ X, Z.T @ Z)
    V = np.linalg.solve(Z.T @ X, z.T)
    V = (V + V.T) / 2
    assert np.linalg.eigvalsh(V)[0] > 0
    old = json.loads((ROOT / "两表/agg.json").read_bytes())
    for name, coef, var in [("ols", a, np.linalg.inv(x)), ("iv", b, V)]:
        q = old[name]
        assert np.allclose(q["b"], coef, rtol=1e-9, atol=1e-9)
        assert np.allclose(q["v"], var.diagonal(), rtol=1e-9, atol=1e-9)
        assert np.isclose(q["rss"], np.sum((y - X @ coef) ** 2), rtol=1e-9)
    return dict(
        n=len(y),
        columns=ORDER,
        Gram=x.tolist(),
        V=V.tolist(),
        a=a.tolist(),
        b=b.tolist(),
        S=float(np.sum((y - X @ a) ** 2)),
        C=float(np.sum((X @ (a - b)) ** 2)),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--package", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--check", type=Path)
    args = ap.parse_args()
    assert __debug__
    stats = release(args.package)
    if args.out:
        with args.out.open("x", encoding="utf8", newline="\n") as f:
            json.dump(stats, f, indent=1, allow_nan=False)
    if args.check:
        assert stats == json.loads(args.check.read_bytes())
    print("两张汇总矩阵、两组系数、两个平方和已核")
