"""第 4.44 节。检验共同交换的反例，及相同的旧 16 句两个位置的精确界。
python -B -X utf8 check_swap_readout.py [--cache DIR] [--bmj JSON]
没有模型前向和训练。所有构造都在所需的低维空间，未存改写后的向量。
"""

from argparse import ArgumentParser
from fractions import Fraction
from itertools import combinations, product
import json
from math import hypot
import os
from pathlib import Path
import re

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np

from check_swap_closure import OLD, BMJ


def close(x, y):
    np.testing.assert_allclose(x, y, atol=2e-12, rtol=1e-11)


def lift(a):
    """在两倍空间上将对称压缩还原成正交投影。"""
    e, u = np.linalg.eigh(a)
    assert e.min() >= -1e-13 and e.max() <= 1 + 1e-13
    c = (u * np.sqrt(np.maximum(0, e * (1 - e)))) @ u.T
    p = np.block([[a, c], [c, np.eye(len(a)) - a]])
    close(p @ p, p)
    close(p.T, p)
    return p


def joint():
    # X=I, U=(I+J)/2, V=(I-J)/2 时，共同的 2P-I 需在平面上实现 90 度旋转。
    eye = np.eye(2)
    j = np.array([[0.0, -1.0], [1.0, 0.0]])
    u, v = (eye + j) / 2, (eye - j) / 2
    a, b, c, d = u + v, u - v, v - u, -u - v
    close(a + d, b + c)
    for w in (eye[0], eye[1], np.array([2.0, -3.0])):
        # 对每一个单独的读出，另挑一次反射。
        n = w - j.T @ w
        r = eye - 2 * np.outer(n, n) / (n @ n)
        p = (eye + r) / 2
        close(p @ p, p)
        close(w @ r, w @ j)
        close(w @ (a + p @ (d - a) - c), 0)
        close(w @ (d - p @ (d - a) - b), 0)
    assert not np.array_equal(j.T, j)
    # 升到四维，允许读出看不到的额外方向。R 在前两维上的压缩为 0 可达最佳。
    p = lift(eye / 2)
    r = 2 * p - np.eye(4)
    close(r[:2, :2], 0)
    close(np.linalg.norm(r[:2, :2] - j) ** 2, 2)
    # 用忽略额外交互坐标的两项固定读出，整状态不回原位，读出仍正确。
    a, b, c, d = np.array([[0, 0, 0], [0, 1, 0], [1, 0, 0], [1, 1, 1]])
    p = np.diag([1, 0, 0])
    assert not np.array_equal(a + d, b + c)
    close((a + p @ (d - a))[:2], c[:2])
    close((d - p @ (d - a))[:2], b[:2])
    print("共同反射反例、压缩投影与后用正确但状态未还原通过")


def costs(path):
    from check_bmj_mentions import verified

    para = json.loads(verified(path, BMJ))[0]["documents"][0]["passages"][73]["text"]
    avg, rest = para.split("The marginal cost")
    margin = rest.split(". The ")[0]
    assert "with and without incentive" in margin
    assert avg.index("with incentives") < avg.index("without incentives")
    prices = r"\$(\d+\.\d+)"
    c, a = [Fraction(t) for t in re.findall(prices, avg)]
    d, b = [Fraction(t) for t in re.findall(prices, margin)]
    donor = max(abs(a - c), abs(b - d))
    receiver = max(abs(a - b), abs(c - d))
    diagonal = max(abs(a - d), abs(b - c))
    assert (donor, receiver, diagonal) == tuple(
        Fraction(t) for t in ("27.89", "54.53", "49.23")
    )
    bound = max(float(diagonal), hypot(donor, receiver))
    share = float(donor**2 / (donor**2 + receiver**2))
    v = np.sqrt([share, 1 - share])
    p = np.outer(v, v)
    x, y = p[:, 0], (np.eye(2) - p)[:, 0]
    points = np.array([[0, 0], x, y, x + y])
    target = np.array([a, c, b, d], dtype=float)
    sols = np.array(
        [abs(target[i] - target[j]) / np.linalg.norm(points[i] - points[j])
         for i, j in combinations(range(4), 2)]
    )
    close(sols.max(), bound)
    dist = np.linalg.norm(points[None] - points[:, None], axis=2)
    close((target[None] + bound * dist).min(1), target)
    print("BMJ 方案、口径、对角的最大差", *map(float, [donor, receiver, diagonal]),
          "最低放大倍数乘以距离", bound, "用于方案的平方份额", share)


def audit(root):
    from check_cached_contrasts import read

    h = read(root, "scope", 16, OLD)
    assert h.shape == (16, 4, 1024)
    bits = np.array([(v ^ f, t ^ r ^ f) for v, t, r, f in product(range(2), repeat=4)])
    left, right = np.array(list(combinations(range(16), 2))).T
    p, q = (bits[left] != bits[right]).T
    cases = {
        2: ((2, 3), (9, 11), 3.774068251190576, 3.815188357917349),
        3: ((6, 7), (6, 14), 4.460170273722897, 4.539032869845874),
    }
    for pos, (both, single, expected, plain) in cases.items():
        z = h[:, pos]
        z -= z[0].copy()
        # 16 项仿射秩 15。任何 15 维压缩均可在当前维数里用额外 15 维实现。
        assert np.linalg.matrix_rank(z) == 15
        r = np.linalg.qr(z[1:].T, mode="reduced")[0]
        close(z @ r @ r.T, z)
        d = (z[left] - z[right]) @ r
        ds = (d * d).sum(1)

        def near(ok):
            return int(np.argmin(np.where(ok, ds, np.inf)))

        b, m = near(p & q), near(p | q)
        assert (left[b], right[b]) == both and (left[m], right[m]) == single
        assert p[m] != q[m]
        radius2 = ds[b] / 2
        # 从均分开始，在与双变最紧差向量正交的方向微调一次。
        t = d[m] - d[b] * ((d[m] @ d[b]) / ds[b])
        t /= np.linalg.norm(t)
        a = (radius2 - ds[m] / 2) / (d[m] @ t) ** 2 * (1 if p[m] else -1)
        k = np.eye(15) / 2 + a * np.outer(t, t)
        proj = lift(k)
        pad = np.pad(d, ((0, 0), (0, 15)))
        dx = ((pad @ proj) ** 2).sum(1)
        dy = ((pad - pad @ proj) ** 2).sum(1)
        close(dx + dy, ds)
        close(dx, ds / 2 + a * (d @ t) ** 2)
        close(dx[p].min(), radius2)
        close(dy[q].min(), radius2)
        assert np.linalg.eigvalsh(k).min() > 0.48
        assert np.linalg.eigvalsh(k).max() < 0.52
        lower = 1 / np.sqrt(radius2)
        equal = np.sqrt(2 / ds[m])
        iso = np.sqrt(1 / ds[near(p)] + 1 / ds[near(q)])
        close(lower, expected)
        close(equal, plain)
        assert lower <= iso <= equal
        print(pos, "最近双变与最近单变", both, single, "微调", a,
              "最优、固定比例最佳、均分", lower, iso, equal,
              "均分相对多需", 100 * (equal / lower - 1), "%")
        print("投影两份都保留全部原始差，最小与最大份额",
              min(dx / ds), max(dx / ds))


if __name__ == "__main__":
    arg = ArgumentParser(description=__doc__)
    arg.add_argument("--cache", type=Path)
    arg.add_argument("--bmj", type=Path)
    args = arg.parse_args()
    if not __debug__:
        arg.error("开启断言后复核")
    joint()
    if args.bmj:
        costs(args.bmj)
    if args.cache:
        audit(args.cache)
