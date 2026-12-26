"""按圆周上的边界解析分段，独立于执行者网格。可选原数据回代，不写逐人输出。"""

import argparse
from pathlib import Path
import json
import math
from itertools import pairwise
import numpy as np
from numpy.polynomial import Polynomial as Poly

ROOT = Path(__file__).resolve().parent
FULL = math.tau
J = [3, 4]
BOUND = np.array([1.96, 1.96, 5.991])


def chk(x, y, eps=1e-8):
    np.testing.assert_allclose(x, y, atol=eps, rtol=eps)


def data(path):
    return json.loads(path.read_bytes())


def vec(t):
    return np.array([math.cos(t), math.sin(t)])


def unit(y):
    return y / np.linalg.norm(y)


def turn(y):
    return np.array([-y[1], y[0]])


def arc(n, c):
    r = np.linalg.norm(n)
    if abs(c) > r + 1e-10:
        return []
    t = math.atan2(n[1], n[0])
    dt = math.acos(np.clip(c / r, -1, 1))
    return sorted({(t + j * dt) % FULL for j in (-1, 1)})


def sorted_unique(angles):
    keep = []
    for t in sorted([0.0, FULL] + list(angles)):
        if not keep or t - keep[-1] > 1e-10:
            keep.append(t)
    return keep


def roots(p):
    # 用单位圆有理参数 x=tan(t/2)，另行单查 t=pi。
    ans = []
    for v in p.roots():
        if abs(v.imag) < 1e-9:
            ans.append((2 * math.atan(v.real)) % FULL)
        else:
            assert abs(v.imag) > 1e-6
    return ans


def run(stats, verification=None, grid=None):
    G, V, a, b = (np.array(stats[k]) for k in ["Gram", "V", "a", "b"])
    S, C = stats["S"], stats["C"]
    df = stats["n"] - len(a)
    O = np.linalg.inv(G)
    D = (V + V.T) / 2 - O
    # 直接取所问两行构造秩二因子，避免与网格用同一对特征向量。
    block = D[np.ix_(J, J)]
    L = np.linalg.solve(np.linalg.cholesky(block), D[J]).T
    chk(L @ L.T, D)
    M = L.T @ G @ L
    m = np.linalg.eigvalsh(M)
    R = np.linalg.solve(np.linalg.cholesky(M).T, np.eye(2)) * math.sqrt(C)
    assert 0 < C / m[1] <= C / m[0] < S
    A0 = L @ R
    t0 = np.linalg.solve(A0[J], (b - a)[J])
    chk(t0 @ t0, 1.0)
    A = A0 @ np.column_stack([t0, turn(t0)])
    chk(A.T @ G @ A, C * np.eye(2))
    chk(a + A[:, 0], b)
    U = V * ((S + C) / df)
    se = np.sqrt(U.diagonal())
    H = np.linalg.inv(U[np.ix_(J, J)])
    z0, Z = a[J] / se[J], A[J] / se[J, None]

    def evaluate(x):
        return np.r_[x[J] / se[J], x[J] @ H @ x[J]]

    def value(t):
        return evaluate(a + A @ vec(t))

    def label(t):
        return "".join(str(int(flag)) for flag in (abs(value(t)) > BOUND + 1e-9))

    # Wald(t)=P(x)/d(x)^2，寻找全部穿越点和驻点。
    den, cosine, sine = Poly([1, 0, 1]), Poly([1, 0, -1]), Poly([0, 2])
    fn = [a[j] * den + A[j, 0] * cosine + A[j, 1] * sine for j in J]
    P = sum(H[i, j] * fn[i] * fn[j] for i in range(2) for j in range(2))
    switches = roots(P - BOUND[2] * den**2)
    extrema = roots((P.deriv() * den - 2 * P * den.deriv()).trim(1e-10))
    assert abs(value(math.pi)[2] - BOUND[2]) > 1e-6
    for t in switches:
        chk(value(t)[2], BOUND[2])
    for i in range(2):
        for sign in (-1, 1):
            switches += arc(Z[i], sign * BOUND[i] - z0[i])
        extrema += arc(turn(Z[i]), 0.0)
    extrema += [math.pi, 0.0]

    def region(lo=None, hi=None):
        def inside(t):
            return lo is None or lo - 1e-12 <= a[1] + A[1] @ vec(t) <= hi + 1e-12

        extra = (
            [] if lo is None else [t for lim in (lo, hi) for t in arc(A[1], lim - a[1])]
        )
        ends = sorted_unique(switches + extra)
        tests = [t for t in ends if inside(t)]
        cells = []
        for s, t in pairwise(ends):
            r = (s + t) / 2
            if inside(r):
                assert np.min(np.abs(np.abs(value(r)) - BOUND)) > 1e-7
                tests.append(r)
                cells.append([s, t, label(r)])
        critical = [value(t) for t in ends + extrema if inside(t)]
        return dict(
            cells=cells,
            attainable=sorted(set(map(label, tests))),
            lo=np.min(critical, axis=0).tolist(),
            hi=np.max(critical, axis=0).tolist(),
        )

    areas = dict(
        unrestricted=region(),
        five=region(0.132945, 0.132955),
        percent=region(0.1325, 0.1335),
    )
    tests = [b, 2 * a - b]
    exact = {}
    for j, name in enumerate(stats["columns"]):
        n = unit(A[j])
        w = 2 * n * n[0] - np.array([1.0, 0.0])
        x = a + A @ w
        chk(x[j], b[j])
        chk((x - a) @ G @ (x - a), C)
        assert np.linalg.norm(x - b) > 1e-4
        exact[name] = dict(coef=x.tolist(), tW=evaluate(x).tolist())
        tests.append(x)
    cross = {}
    assert abs(np.linalg.det(A[J])) > 0.1
    for i in J:
        x = a + A @ turn(unit(A[i]))
        chk(x[i], a[i])
        cross[stats["columns"][i]] = [
            evaluate(x).tolist(),
            evaluate(2 * a - x).tolist(),
        ]
        tests.extend([x, 2 * a - x])
    for s, t, _ in areas["unrestricted"]["cells"]:
        tests.append(a + A @ vec((s + t) / 2))
    print("M eigenvalues", m, "u2 range", C / m[::-1], "S", S)
    print("original", value(0), "opposite", value(math.pi))
    print("exact education second", exact["education"])
    for k, row in areas.items():
        print(k, row["attainable"], row["lo"], row["hi"])
    print("zero shift one component", cross)

    if grid is not None:
        r = data(grid)
        chk(sorted(r["mevals"]), m)
        chk(sorted(r["evals"]), np.linalg.eigvalsh(D))
        assert sum(r["counts"].values()) == 262144
        assert (
            set(r["counts"])
            == set(r["example"])
            == set(areas["unrestricted"]["attainable"])
        )
        assert 0 < r["peak_bytes"] < 150 * 2**20
        for label_, example in r["example"].items():
            x = np.asarray(example["x"])
            u = np.linalg.solve(L[J], (x - a)[J])
            chk(x - a, L @ u)
            chk(u @ u, example["u2"])
            chk(u @ M @ u, C)
            chk(evaluate(x), [*example["z"], example["W"]])
            assert "".join(str(int(hit)) for hit in abs(evaluate(x)) > BOUND) == label_
            tests.append(x)
        for k, u2 in (("lo", C / m[1]), ("hi", C / m[0])):
            chk(r[k], areas["unrestricted"][k] + [u2], 1e-7)
        for key, count in r["counts"].items():
            intervals = [
                (s, t) for s, t, kind in areas["unrestricted"]["cells"] if key == kind
            ]
            expected = sum(t - s for s, t in intervals) * 262144 / FULL
            assert abs(count - expected) <= len(intervals) + 1e-7
        print("网格范围、分段长度和逐项例子相符", r["counts"])
    if verification:
        from prepare_joint import original

        X, T, y = original(verification)
        B = np.linalg.solve(T.T @ X, T.T)
        Q = np.linalg.solve(X.T @ X, X.T)
        E = B - Q
        chk(E @ E.T, D)
        w = y - X @ a
        tail = w - E[J].T @ np.linalg.solve(block, E[J] @ w)
        chk(X.T @ tail, np.zeros(7), 1e-6)
        chk(T.T @ tail, np.zeros(7), 1e-6)
        for x in tests:
            h = E[J].T @ np.linalg.solve(block, (x - a)[J])
            # 真实 3010 维向量，余项沿原来的共同正交分量。
            ynew = X @ a + h + unit(tail) * math.sqrt(S - h @ h)
            chk(Q @ ynew, a)
            chk(B @ ynew, x)
            chk(np.linalg.norm(ynew - X @ a) ** 2, S)
            chk(np.linalg.norm(ynew - X @ x) ** 2, S + C)
            if x is b:
                chk(ynew, y)
        print("共同响应逐项回代", len(tests))
    return dict(
        eigen=m.tolist(),
        S=S,
        C=C,
        areas=areas,
        original=value(0).tolist(),
        reflection=value(math.pi).tolist(),
        exact=exact,
        zero=cross,
    )


if __name__ == "__main__":
    assert __debug__
    p = argparse.ArgumentParser()
    p.add_argument("--package", type=Path)
    p.add_argument("--grid", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--check", type=Path)
    args = p.parse_args()
    result = run(data(ROOT / "矩阵.json"), args.package, args.grid)
    if args.out:
        with args.out.open("x", encoding="utf8") as f:
            json.dump(result, f, indent=1, allow_nan=False)
    if args.check:
        assert data(args.check) == result
