"""第 4.49 节。只读已见的第 12 层 8 句和 16 句。无训练、生成或权重。
python -B -X utf8 check_joint_messages.py [--cache DIR]
无参数只跑一个三行对照。闭球比较用原始半精度向量的整数平方距离。
"""
from argparse import ArgumentParser
from itertools import combinations, product
from fractions import Fraction as F
from pathlib import Path
from math import sqrt


def pairs(n):
    return combinations(range(n), 2)


def components(n, edges):
    ids = list(range(n))
    for a, b in edges:
        lo, hi = sorted((ids[a], ids[b]))
        ids = [lo if z == hi else z for z in ids]
    return tuple(ids)


def same_columns(columns, n):
    return [tuple(c[i] for c in columns) for i in range(n)]


def critical(labels, rest):
    return {(i, j) for i, j in pairs(len(labels)) if labels[i] != labels[j] and (i, j) in rest}


def bit_possible(n, conflicts, overlap):
    """其他消息的混淆关系已定。一个额外二值标记有无解。"""
    active = {x for p in conflicts for x in p}
    ids = components(n, [(i, j) for i, j in overlap if i in active and j in active])
    adj = {ids[i]: set() for i in active}
    for i, j in conflicts:
        adj[ids[i]].add(ids[j])
        adj[ids[j]].add(ids[i])
    colors = {}
    for a in adj:
        if a not in colors:
            colors[a] = 0
            todo = [a]
            while todo:
                t = todo.pop()
                for b in adj[t]:
                    if b in colors:
                        if colors[b] == colors[t]:
                            return None
                    else:
                        colors[b] = 1 - colors[t]
                        todo.append(b)
    return {i: colors[ids[i]] for i in active}


def check_candidate(messages, target):
    """逐一查实际可能同时抵达的消息。仅适用于给定情形后各路可自由组合。"""
    table = {}
    for i, y in enumerate(target):
        for combo in product(*(col[i] for col in messages)):
            if table.setdefault(combo, y) != y:
                return False
    return True


def maximal_sets(sets):
    full = {frozenset(x) for x in sets if x}
    return sorted((x for x in full if not any(x < y for y in full)), key=lambda z: sorted(z))


def compressed(cols, colors, n):
    return [[{c for s, c in zip(col, tag, strict=True) if i in s} for i in range(n)]
            for col, tag in zip(cols, colors, strict=True)]


def basic():
    cols = [maximal_sets([{0, 1}, {1, 2}, {0}, {2}]), maximal_sets([{0, 2}, {1}])]
    target = [0, 1, 1]
    y = compressed(cols, [[0, 1], [0, 1]], 3)
    assert check_candidate(y, target)
    assert y[0] == [{0}, {0, 1}, {1}]
    assert not check_candidate(compressed(cols, [[0, 0], [0, 1]], 3), target)
    bit = bit_possible(3, {(0, 2)}, {(0, 1), (1, 2)})
    assert set(bit) == {0, 2} and bit[0] != bit[2]
    assert bit_possible(3, set(pairs(3)), set()) is None
    assert bit_possible(3, {(0, 1), (1, 2)}, {(0, 1)}) is None
    print("三个局部读法的对照通过")


def squared(record, sites):
    """所有有限 float16 均为 2^-24 的整数倍。返回距平方的 2^48 倍。"""
    import numpy as np
    assert np.isfinite(record).all() and np.array_equal(record, record.astype(np.float16))
    cols = []
    for site in sites:
        h = record[:, site] * (2**24)
        assert np.max(abs(h)) < 2**24
        a = h.astype(np.int64)
        assert np.array_equal(h, a)
        assert a.shape[1] * (2*int(np.max(abs(a))))**2 < 2**63
        g = a @ a.T
        d = g.diagonal()[None, :] + g.diagonal()[:, None] - 2*g
        assert np.all(d >= 0)
        cols.append(d.tolist())
    return cols


def rho(w):
    return sqrt(w)/2**25


def threshold(q):
    return F(q)**2 * 2**50


def closure(d):
    v = [row.copy() for row in d]
    for row in v:
        for i, x in enumerate(row):
            for j, y in enumerate(row):
                v[i][j] = min(v[i][j], max(x, y))
    return v


def overlap(d, lim):
    return {(i, j) for i, j in pairs(len(d)) if d[i][j] <= lim}


def merges(cols, n):
    return [[max(p[i][j] for p in cols) for j in range(n)] for i in range(n)]


def detail(record, sites, target):
    n = len(target)
    ds = squared(record, sites)
    us = [closure(d) for d in ds]
    same = [[0 if a == b else float("inf") for b in target] for a in target]
    # 只传目标函数的稳定消息，相同目标的行也必须合并。
    restricted = [closure([[min(x, y) for x, y in zip(row, p)]
                           for row, p in zip(d, same)]) for d in ds]
    crit = critical(target, pairs(n))
    result = []
    for mode, cols in [("只传答案的函数", restricted), ("分别稳定", us), ("合读", ds)]:
        m = merges(cols, n)
        best = min((m[i][j], i, j) for i, j in crit)
        identity = "不适用" if cols is restricted else f"{rho(min(m[i][j] for i, j in pairs(n))):.9f}"
        print(mode, "目标、最早碰撞、整句身份", f"{rho(best[0]):.9f}", best[1:], identity)
        result.append(best[0])
    assert result == sorted(result)
    return ds, us, result


def binding(h):
    target = [(a, b)[s] for a, b, s in product(range(2), repeat=3)]
    assert target == [0, 0, 0, 1, 1, 0, 1, 1]
    print("八句，两个分句结束和选择组名")
    ds, us, r = detail(h, [3, 4, 2], target)
    assert r == [ds[2][0][6], ds[0][0][4], ds[0][0][4]]
    print("八句，选择组名、最后句号")
    ds, us, r = detail(h, [2, 5], target)
    a, b = ds
    lo, hi = a[0][6], a[2][6]
    assert r == [lo, lo, hi] and lo < threshold("0.33") < hi < b[0][6]
    assert all(not (lo < d[i][j] < hi) for i, j in pairs(8) for d in ds)
    oa, ob = overlap(a, lo), overlap(b, lo)
    assert oa == {(0, 2), (0, 6), (3, 7), (4, 6)}
    assert set(pairs(8)) - ob == {(0, 6), (0, 7), (1, 6), (1, 7)}
    # 放宽另一端为原观察仍不可能只给 A 两种消息。
    f = critical(target, ob)
    assert {(0, 4), (2, 4), (2, 6)} <= f and (0, 6) in oa
    assert bit_possible(8, f, oa) is None
    assert critical(target, oa) == {(0, 6)}
    assert bit_possible(8, critical(target, oa), ob) is not None
    # 仅 0 与 6 可能在 A 上异答相撞。列出保守的全部输出。
    m = [{v} | ({2} if k in (0, 6) else set()) for k, v in enumerate(target)]
    v = [{0} if k == 0 else {1} if k == 6 else {0, 1} for k in range(8)]
    assert check_candidate([m, v], target)
    assert len(set(components(8, oa))) == 4 and len(set(components(8, ob))) == 1
    # 将闭球重叠的传递闭包错当作原始观测的混淆会多出这些冲突。
    assert critical(target, overlap(merges(us, 8), lo)) == {(0, 4), (0, 6), (2, 4), (2, 6)}
    print("三种和两种消息分别必要，且共同可达。误差半径", rho(lo), rho(hi))
    print("两侧临界对", [(i, j, rho(a[i][j]), rho(b[i][j])) for i, j in ((0, 6), (2, 6))])


def scope(h):
    target = [1 ^ v ^ a ^ rev for v, a, rev, first in product(range(2), repeat=4)]
    print("十六句，四个标点")
    ds, us, r = detail(h, [0, 1, 2, 3], target)
    last = ds[3]
    stable = merges(us, 16)
    raw = merges(ds, 16)
    lo, mid, hi = stable[8][10], stable[9][11], raw[1][3]
    assert lo < threshold("0.21") < mid < threshold("0.215") < hi
    assert r == [ds[2][9][11], lo, hi] and lo == last[1][2]
    assert min(raw[i][j] for i, j in pairs(16)) == hi
    assert {(i, j) for i, j in pairs(16) if stable[i][j] < mid} == {(8, 10)}
    assert {(i, j) for i, j in pairs(16) if stable[i][j] < hi} == {(8, 10), (9, 11)}
    assert max(ds[k][i][j] for k in range(3) for i, j in [(8, 10), (9, 11)]) < lo
    path = [8, 0, 1, 2, 10]
    assert max(last[i][j] for i, j in zip(path, path[1:])) == lo
    assert lo < hi < min(last[i][j] for i in [8, 9] for j in [10, 11])
    assert last[8][9] <= lo and ds[2][8][10] <= lo
    for lim in [lo, mid]:
        conflicts = critical(target, overlap(stable, lim))
        colors = bit_possible(16, conflicts, overlap(last, lim))
        assert colors is not None
        local = [[{c} for c in components(16, overlap(d, lim))] for d in ds]
        assert not check_candidate(local, target)
        bit = [{colors[i]} if i in colors else {0, 1} for i in range(16)]
        assert check_candidate(local+[bit], target)
    # 只比较中点即可否定单超平面。精确地查两中点间距不足两倍半径。
    pts = [[int(x*2**24) for x in h[i, 3]] for i in [8, 9, 10, 11]]
    num = sum((a+b-c-d)**2 for a, b, c, d in zip(*pts))
    assert num < 4*lo
    print("两个碰撞依次发生、所有合读失败", *map(rho, [lo, mid, hi]))
    print("句末最短路之一", path, [rho(last[i][j]) for i, j in zip(path, path[1:])])
    print("中点距离的一半", rho(num)/2, "8、9 半距", rho(last[8][9]))
    print("两对各自半距", rho(last[8][10]), rho(last[9][11]))
    print("跨两边的最小半距", min(rho(last[i][j]) for i in [8, 9] for j in [10, 11]))


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("--cache", type=Path)
    arg = ap.parse_args()
    basic()
    if arg.cache:
        from check_cached_contrasts import read
        binding(read(arg.cache, "bind", 8, "6ce9bc9d68ec1646d98e136220335416e995850b49d1afb7d9078acfb142c71d"))
        scope(read(arg.cache, "scope", 16, "f1bb72283548738fa91c869126bc55fed102521f163e495bb930074997a345df"))
