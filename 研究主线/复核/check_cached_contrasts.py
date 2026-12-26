"""只读两个已有缓存的第 12 层、各一个基础场景，不生成新模型结果。
python -B check_cached_contrasts.py [缓存目录]
只用 NumPy。文件不存在或所取切片摘要不同时停止。
"""
from hashlib import sha256
from pathlib import Path
from sys import argv
from tempfile import gettempdir

import numpy as np


def read(root, name, count, expected):
    cache = np.load(root/f"{name}_dec.npy", mmap_mode="r", allow_pickle=False)
    piece = cache[5, :count].copy()
    if sha256(piece.tobytes()).hexdigest() != expected:
        raise ValueError(f"缓存切片不同 {name}")
    return piece.astype(np.float64)


def scope(records):
    h = records[:, -1]
    original = h[[0, 4, 8, 12]]
    c = np.array([1, -1, -1, 1]) @ original / 4
    s = (h - original.mean(0)) @ (c / np.linalg.norm(c))
    misses = []
    for i in range(len(s)):
        v, a, r, f = map(int, f"{i:04b}")
        correct = 1 ^ v ^ a ^ r
        predicted = int(s[i] > 0) ^ r
        if predicted != correct:
            misses.append((i, v, a, r, f, correct, predicted))
    assert misses == [(11, 1, 0, 1, 1, 1, 0)]
    print("先报云组的原八句", s[::2].round(6))
    print("先报山组的另八句", s[1::2].round(6))
    print("加上相对顺序后的错误", misses)


def squared(x):
    return float(np.sum(x*x))


def binding(records):
    assert np.array_equal(records[::2, [0, 1, 3, 4]], records[1::2, [0, 1, 3, 4]])
    # 同一前缀中交换采用对象。每行由金组来源减风组来源。
    x = np.column_stack((np.ones(4), [0, 1, -1, 0]))
    for j, anchor in ((2, "所选组名"), (5, "句末")):
        delta = records[1::2, j]-records[::2, j]
        a, b, c, d = delta
        U, B, G, K = delta.mean(0), (b-c)/2, (d-a)/2, (a+d-b-c)/4
        assert np.allclose(delta, [U-G+K, U+B-K, U-B-K, U+G+K], rtol=0, atol=1e-12)
        print(anchor, "四种长度", np.linalg.norm(delta, axis=1).round(6))
        ss = np.array([squared(U), squared(B)/2, squared(G)/2, squared(K)])
        assert np.isclose(ss.sum(), squared(delta)/4)
        print("平均平方中各项所占百分比", (100*ss/ss.sum()).round(4))
        print("扣掉均值后按正确答案变化拟合的份额", ss[1]/sum(ss[1:]))
        e0, e1 = 0., 0.
        for i in range(4):
            rest = np.arange(4) != i
            pred = x[i] @ np.linalg.lstsq(x[rest], delta[rest], rcond=None)[0]
            e0 += squared(delta[i] - delta[rest].mean(0))
            e1 += squared(delta[i] - pred)
        assert np.isclose(e0, (16/9)*squared(delta-U))
        assert np.isclose(e1, (32/9)*(squared(G)+10*squared(K)))
        assert np.isclose(e0-e1, (32/9)*(squared(B)-8*squared(K)))
        assert (e0 > e1) == (j == 2)
        print("逐对留出的误差和与相对改善", e0, e1, 1-e1/e0)
        print("平方长度比较", squared(B), 8*squared(K))


if __name__ == "__main__":
    root = Path(argv[1]) if len(argv) > 1 else Path(gettempdir()) / "openo1-evidence-181217"
    scope(read(root, "scope", 16, "f1bb72283548738fa91c869126bc55fed102521f163e495bb930074997a345df"))
    binding(read(root, "bind", 8, "6ce9bc9d68ec1646d98e136220335416e995850b49d1afb7d9078acfb142c71d"))
