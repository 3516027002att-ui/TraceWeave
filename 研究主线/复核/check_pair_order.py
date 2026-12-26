"""只读同一场景的第 12 层历史记录与两段已见原文。无权重、训练或生成。
python -B -X utf8 check_pair_order.py [--cache DIR] [--huwen HTML] [--fine PDF] [--tokenizer JSON]
无参数时只核算公式。所有坐标从零起，页码从一开始。
"""
import os
from argparse import ArgumentParser
from collections import Counter
from itertools import product
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np

SGN = np.array([[1, -1], [-1, 1]])
TWO = list(product(range(2), repeat=2))


def contrast(y):
    return y[0, 0] - y[0, 1] - y[1, 0] + y[1, 1]


def center(r):
    return r - r.mean(0, keepdims=True) - r.mean(1, keepdims=True) + r.mean()


def cumulative(d):
    """一条整圈。返回 F，满足 F[i]-F[i+1]=d[i]，要求 d 的均值为零。"""
    assert np.max(np.abs(d.sum(0))) < 1e-10
    f = np.zeros_like(d)
    f[1:] = -d[:-1].cumsum(0)
    return f - f.mean(0, keepdims=True)


def algebra():
    m, n = 4, 5
    r = (np.arange(m * n).reshape(m, n) ** 2 + 2) % 13
    x, y = np.indices((m, n))
    # 每个物理位置对有自己的一侧影响。可跨整端变化。
    z = np.array([[r[(x + s) % m, (y + t) % n] + (1 + s) * (x+y)**2 - t*x*y
                   for t in range(2)] for s in range(2)])
    d = contrast(z)
    assert np.array_equal(d, r - np.roll(r, -1, 0) - np.roll(r, -1, 1)
                          + np.roll(np.roll(r, -1, 0), -1, 1))
    got = cumulative(cumulative(d).T).T
    assert np.allclose(got, center(r), atol=1e-12, rtol=0)
    assert np.max(abs(d.sum(0))) == np.max(abs(d.sum(1))) == 0
    # 原表加只依赖一端的固定项，配对差不变。
    assert np.allclose(center(r + x*x + 7*y), got)
    # 两个短圈会漏一个相邻轨道之间的配对差。
    v = np.outer([1, -1, 1, -1], [1, -1, 0, 0, 0])
    assert np.array_equal(v, np.roll(v, 2, axis=0))
    assert contrast(v) == 4
    # 四版矩形中任意三格均可由两个主效应解释。按删掉的格构造完整预测。
    for s, t in TWO:
        candidate = z.copy()
        candidate[s, t] = z[1-s, t] + z[s, 1-t] - z[1-s, 1-t]
        assert not contrast(candidate).any()
    # 矩阵只提供低秩因子时，积分前先将各列去均值。
    u = np.column_stack((x[:, 0], x[:, 0]**2))
    v = np.column_stack((y[0]**2, 1-y[0]))
    a = u - np.roll(u, -1, 0)
    b = v - np.roll(v, -1, 0)
    extra_u = np.column_stack((a, np.ones(m), x[:, 0]))
    extra_v = np.column_stack((b, y[0], np.ones(n)))
    left = cumulative(extra_u - extra_u.mean(0))
    right = cumulative(extra_v - extra_v.mean(0))
    assert np.allclose(left @ right.T, center(u @ v.T))
    # 方向差已知，标量读数误差半径恰好能解释所有格。
    raw = np.array([[0.7, -1.2], [-1.5, 0.8]])
    signed = SGN * raw
    radius = np.ptp(signed)/8
    mid = (signed.min() + signed.max())/2
    repair = SGN * (SGN*mid - raw)[:, :, None, None]/4
    assert abs(np.abs(repair).max()-radius) < 1e-12
    assert np.allclose(raw + np.einsum("ij,abij->ab", SGN, repair), SGN*mid)
    # 对齐稳定的同词优先也通过交叉检查。给两个位置分别填同名或异名。
    echo = np.array([[np.eye(2)[np.ix_([f, 1-f], [g, 1-g])] for g in range(2)] for f in range(2)])
    assert np.array_equal(contrast(echo), 2*SGN)
    print("4×5 读数去单侧影响、短圈反例、低秩计算与 2×2 可容误差检查通过")


def check_cache(root):
    from check_cached_contrasts import read

    digest = "f1bb72283548738fa91c869126bc55fed102521f163e495bb930074997a345df"
    original = read(root, "scope", 16, digest)
    assert original.shape == (16, 4, 1024)
    h = np.empty((2, 2, 2, 2, 4, original.shape[-1]))
    by_name = np.empty_like(h)
    # v,a 以首次提及为准。p,q 以固定的云组为准。f,g 是两列表各自先提山组。
    for row, (v, a, rev, f) in zip(original, product(range(2), repeat=4), strict=True):
        g = rev ^ f
        p, q = v ^ f, a ^ g
        assert 1 ^ v ^ a ^ rev == int(p == q)
        h[v, a, f, g] = by_name[p, q, f, g] = row
    d = contrast(by_name)/4
    z = contrast(h.transpose(2, 3, 0, 1, 4, 5))*SGN[:, :, None, None]/4
    assert np.allclose(d.mean((0, 1)), z.mean((0, 1)), rtol=0, atol=1e-12)
    assert not np.any(d[:, :, :2]) and not np.any(z[:, :, :2])
    order = np.array([[1, 1, 1, 1], [1, 1, -1, -1], [1, -1, 1, -1], [1, -1, -1, 1]])
    np.testing.assert_array_equal(order.T@order, 4*np.eye(4))
    for t in (2, 3):
        a = d[:, :, t].reshape(4, -1)
        b = z[:, :, t].reshape(4, -1)
        modes = order @ a / 4
        frac = np.sum(modes**2, axis=1) / (np.sum(a**2)/4)
        np.testing.assert_allclose(frac.sum(), 1)
        unit = a[0]/np.linalg.norm(a[0])
        first = a @ unit
        # 与上文候选相反或有不同排列的对照。
        same = a[[0, 3]].mean(0)
        reverse = a[[1, 2]].mean(0)
        cosine = same @ reverse / (np.linalg.norm(same)*np.linalg.norm(reverse))
        assert np.isclose(same@reverse, modes[0]@modes[0] - modes[3]@modes[3])
        leave = np.array([row @ a[np.arange(4) != i].mean(0) for i, row in enumerate(a)])
        pooled = np.linalg.norm(b.mean(0))
        radius_floor = np.max(np.linalg.norm(b[:, None] - b[None, :], axis=2))/2
        scalar = b @ unit
        print("标点", t, "四个份额", frac.round(8), "同序异序均值余弦", cosine)
        print("固定 00 读向", first.round(7), "留一内积", leave.round(9))
        print("共同模长、误差下界、比值", pooled, radius_floor, radius_floor/pooled)
        print("固定 00 方向逐格响应", scalar.round(7), "最小标量半径", np.ptp(scalar)/2)
        np.testing.assert_array_equal(np.sign(first), [1, -1, -1, 1])
        np.testing.assert_array_equal(np.sign(leave), [-1]*4 if t == 2 else [1, -1, 1, 1])
        assert np.isclose(frac[0], [0.114213716, 0.26583658][t-2])
        assert np.isclose(frac[3], [0.77978324, 0.64160873][t-2])
        assert np.isclose(radius_floor/pooled, [3.8223983, 3.0752542][t-2])


def check_huwen(path, tk):
    from check_huwen_frames import other_uses, proposals
    from check_huwen_gaps import anthology

    ps, _ = anthology(path)
    [(j, names, points)] = [(j, names, pos) for j, p in enumerate(ps)
                            for names, pos, bindings in proposals(p)
                            if not bindings and len(set(other_uses(p))) == 1 and
                            all(p.count(label) == 2 for label in names[-2:])]
    assert j == 76 and names[:2] == ("面是", "便是")
    p = ps[j]
    print("本例候选坐标", j, names, points)
    assert points == (143, 133, 210, 194)
    tags = [p[133:136], p[143:146]]
    cond = [p[178:191], p[198:207]]
    assert tags == ["目的熱", "方法盲"]
    assert cond == ["只管提出「涵蓋力大」的主義", "不管實行的方法如何"]
    seen = {}
    for f, g, k in product(range(2), repeat=3):
        tail = "；".join(cond[i] + "，便是" + tags[i ^ k] for i in (g, 1-g)) + "。"
        q = p[:133]+tags[f]+p[136:143]+tags[1-f]+p[146:178]+tail
        assert Counter(p) == Counter(q)
        assert list(other_uses(q)) == [("便是", 169, "便是犯了這兩種病")]
        [(labels, _, _)] = proposals(q)
        assert labels == names
        assert all((cond[i]+"，便是"+tags[i^k]) in q for i in (0, 1))
        if not tk:
            continue
        e = tk.encode(q, add_special_tokens=False)
        ids = e.ids
        seen[f, g, k] = ids
        assert len(ids) == 141 and Counter(ids) == Counter(seen[0, 0, 0])
        assert tk.decode(ids[87:89]) == tags[f] and tk.decode(ids[93:95]) == tags[1-f]
        pos = 128 - 4*g
        assert tk.decode(ids[pos-1:pos]) == tk.decode(ids[137:138]) == "便是"
        assert tk.decode(ids[pos:pos+2]) == tags[g^k]
        assert tk.decode(ids[138:140]) == tags[1^g^k]
        if k:
            delta = [i for i, ab in enumerate(zip(ids, seen[f, g, 0], strict=True)) if ab[0] != ab[1]]
            assert delta == [pos, pos+1, 138, 139]
            print("同前缀的最后读位", f, g, pos-1, "首个异位和余异位", delta)
    if tk:
        assert len({tuple(x) for x in seen.values()}) == 8
        assert len({tuple(x[:117]) for x in seen.values()}) == 2
    # 先提的标签与先解释的标签若相同，按原行号查能把两项全对。另一半两项全错。
    for k in (0, 1):
        assert [int(f == g^k) for f, g in TWO] == ([1, 0, 0, 1] if not k else [0, 1, 1, 0])


def check_fine(path, tk):
    from trace_address import covered_laws, find, read

    pages = read(path)
    _, (row,) = find(pages)
    a, b = row["parent"], row["ordinal"]
    law = [p.read(pages) for p in covered_laws(pages, a)]
    assert len(law) == 2 and a.page == b.page == 14
    out = []
    for f, g in TWO:
        s = pages[a.page-1]
        q = (s[:a.start]+law[f]+". "+law[1-f]+"."+s[a.end:b.start]
             + ["second", "first"][g]+s[b.end:])
        varied = pages.copy()
        varied[a.page-1] = q
        _, (alt,) = find(varied)
        text = dict(alt["parts"])["按句切"].read(varied)
        assert text == law[1^f^g]
        out.append(int(text == law[1]))
        if tk:
            ids = tk.encode(q, add_special_tokens=False).ids
            assert len(ids) == 623 and tk.decode([ids[439]]).strip() == ["second", "first"][g]
            assert tk.decode([ids[443]]).strip() == "first"
    assert out == [1, 0, 0, 1]
    print("仅按明确的句款次序是否仍指付费一款", out)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("cache", "huwen", "fine", "tokenizer"):
        parser.add_argument("--"+name, type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error("请启用断言。")
    algebra()
    if args.cache:
        check_cache(args.cache)
    tk = None
    if args.tokenizer:
        from check_hu import checked
        from tokenizers import Tokenizer

        tk = Tokenizer.from_file(str(checked(args.tokenizer, 2)))
    if args.huwen:
        check_huwen(args.huwen, tk)
    if args.fine:
        check_fine(args.fine, tk)
    print("OK")
