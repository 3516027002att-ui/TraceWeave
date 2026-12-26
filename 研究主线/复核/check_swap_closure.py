"""互换、交叉原文和实际使用的界限。在既有一组 16 句的四处标点上只查第 12 层。
python -B -X utf8 check_swap_closure.py [--cache DIR] [--bmj pmc.json]
无模型、无训练、无样本扩充。向量距离用历史缓存自身的欧氏坐标。
"""

import argparse
from fractions import Fraction as F
import json
from itertools import product
import os
from pathlib import Path
import re

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np

BMJ = "7b2d271ad0a9fcd4c2ef7e3c77b9d7bf3b55d66c073bc03999cb4d1be59b416c"
OLD = "f1bb72283548738fa91c869126bc55fed102521f163e495bb930074997a345df"


def norm2(h):
    return np.sum(h * h)


def optimal(u, v):
    """不构造 1024 阶方阵。行是所需移走的 u 及所需留下的 v。"""
    q, r = np.linalg.qr(np.r_[u, v].T, mode="reduced")
    k = u.shape[0]
    vals, vec = np.linalg.eigh(r[:, :k] @ r[:, :k].T - r[:, k:] @ r[:, k:].T)
    basis = q @ vec[:, vals > 1e-12]
    err = norm2(u) - np.sum(vals[vals > 0])
    check = norm2(u - (u @ basis) @ basis.T) + norm2(v @ basis)
    np.testing.assert_allclose(err, check, atol=1e-12, rtol=1e-11)
    return basis, check


def audit(root):
    from check_cached_contrasts import read

    h = read(root, "scope", 16, OLD)
    assert h.shape == (16, 4, 1024)
    by_name = np.empty((2, 2, 2, 2, 4, 1024))
    for row, (vote, take, rev, f) in zip(h, product(range(2), repeat=4), strict=True):
        g = rev ^ f
        p, q = vote ^ f, take ^ g
        assert (p == q) == (1 ^ vote ^ take ^ rev)
        by_name[p, q, f, g] = row
    assert np.array_equal(by_name[:, 0, :, :, :2], by_name[:, 1, :, :, :2])
    for j in (2, 3):
        a, b, c, d = [
            by_name[p, q, :, :, j].reshape(4, -1)
            for p, q in product(range(2), repeat=2)
        ]
        # a、d 的正确答案均为同意。交换 p 后，目标分别为 c、b。
        u, v, w = (a + b - c - d) / 4, (a - b + c - d) / 4, (a - b - c + d) / 4
        # 同一正交子空间用于四种书写次序。
        basis, gap = optimal(u, v)
        moved = ((d - a) @ basis) @ basis.T
        e0, e1 = a + moved - c, d - moved - b
        np.testing.assert_allclose(e0 + e1, 4 * w, atol=1e-12)
        rms = np.sqrt((norm2(e0) + norm2(e1)) / 8)
        common = np.sqrt(norm2(w))
        np.testing.assert_allclose(rms**2, norm2(w) + gap, atol=1e-12)
        plain = np.sqrt(np.minimum((u * u).sum(0), (v * v).sum(0)).sum() + norm2(w))
        base = np.sqrt(min(norm2(u), norm2(v)) + norm2(w))
        separate = np.sqrt(
            norm2(w)
            + sum(optimal(x[None], y[None])[1] for x, y in zip(u, v, strict=True))
        )
        expected = {2: (0.321489519, 0.324144659), 3: (0.194146517, 0.206862125)}
        np.testing.assert_allclose([common, rms], expected[j], atol=1e-8)
        print(
            j,
            "不交换或全交换的较好者、单坐标选择、共同正交、分开正交、任意线性下界",
            base,
            plain,
            rms,
            separate,
            common,
        )
        print(
            "共享投影上正特征值的数目",
            basis.shape[1],
            "交互平方占最优误差",
            norm2(w) / rms**2,
        )
        assert common <= separate <= rms <= plain <= base

        # 允许非正交投影时，四项单向都能精确插值。通过八行的左逆在张成空间上直接验证。
        def oblique(first, second):
            blocks = np.r_[first, second]
            assert np.linalg.matrix_rank(blocks) == 8
            q, r = np.linalg.qr(blocks.T, mode="reduced")

            def move(z):
                return np.linalg.solve(r, (z @ q).T).T[:, :4] @ first

            np.testing.assert_allclose(move(first), first, atol=1e-12)
            np.testing.assert_allclose(move(second), 0, atol=1e-12)
            return move(d - a)

        change = oblique(c - a, d - c)
        assert np.max(abs(a + change - c)) < 1e-12
        np.testing.assert_allclose(d - change - b, 4 * w, atol=1e-12)
        print("事后单向斜投影，反向四个误差", np.linalg.norm(d - change - b, axis=1))
        best = oblique(u, v)
        np.testing.assert_allclose(best, -2 * u, atol=1e-12)
        np.testing.assert_allclose(a + best - c, 2 * w, atol=1e-12)
        np.testing.assert_allclose(d - best - b, 2 * w, atol=1e-12)

        # 对每幅四格各取一份直径球，核单向正交投影的最小误差。
        mid = (a + d) / 2
        radius = np.linalg.norm(a - mid, axis=1)
        to_c = c - mid
        reach = np.linalg.norm(to_c, axis=1)
        nearest = mid + to_c * (radius / reach)[:, None]
        s = nearest - a
        np.testing.assert_allclose((s * (nearest - d)).sum(1), 0, atol=1e-12)
        assert np.all(np.abs(radius - reach) > 0.01)
        print("单向且四格分开选正交投影，最小误差", np.abs(radius - reach))


def bmj(path):
    from check_bmj_mentions import verified

    p = json.loads(verified(path, BMJ))[0]["documents"][0]["passages"]
    rows = [
        (n, t["text"])
        for n, t in enumerate(p)
        if "average cost" in t.get("text", "").lower()
        and "marginal cost" in t.get("text", "").lower()
    ]
    print("平均、边际成本同时出现", [n for n, _ in rows])
    n, s = next(
        (n, s) for n, s in rows if "respectively" in s and "to Seva Mandir" in s
    )
    a, b = s.split("The marginal cost")
    assert "with incentives" in a and "without incentives" in a
    assert a.index("with incentives") < a.index("without incentives")
    assert "with and without incentive" in b
    x, y = map(F, re.findall(r"\$(\d+\.\d+)", a))
    r, t = map(F, re.findall(r"\$(\d+\.\d+)", b.split(". The ")[0]))
    assert (n, x, y, r, t) == (73, F("27.94"), F("55.83"), F("6.60"), F("1.30"))
    delta = y + r - x - t
    assert delta == F("33.19")
    print(
        "原刊美元",
        *[float(z) for z in (x, y, r, t)],
        "对角差、半差、四分之一差",
        float(delta),
        float(delta / 2),
        float(delta / 4),
    )


def example():
    # 一维局部交换与二次读出。取 p=(1,0),r=(0,1) 达到混合曲率界。
    a = np.array([0.0, 0.0])
    d = np.array([1.0, 1.0])
    p = np.array([1.0, 0.0])
    r = d - a - p

    def read(z):
        return z[0] * z[1]

    diff = read(a) + read(d) - read(a + p) - read(a + r)
    assert diff == np.linalg.norm(p) * np.linalg.norm(r) == norm2(d - a) / 2
    # 方向一次条件不足的精确反例。单向两次各自可行但不能共用。
    u = np.array([[1.0, 0.0], [0.0, 1.0]])
    v = np.array([[0.0, 1.0], [1.0, 0.0]])
    assert sum(optimal(x[None], y[None])[1] for x, y in zip(u, v, strict=True)) < 1e-12
    assert abs(optimal(u, v)[1] - 2) < 1e-12
    print("交叉曲率等号与两次各可行但不共用检查通过")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--bmj", type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error("须打开断言")
    example()
    if args.bmj:
        bmj(args.bmj)
    if args.cache:
        audit(args.cache)
