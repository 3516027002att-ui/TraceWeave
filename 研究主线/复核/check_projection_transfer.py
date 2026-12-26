"""只读一份已使用过的历史缓存和既有四段材料。没有训练或推理。
python -B -X utf8 check_projection_transfer.py [缓存目录]
"""
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import product
from pathlib import Path
from sys import argv
from tempfile import gettempdir

import numpy as np

from check_cached_contrasts import read


def dis(keys, labels):
    cells = Counter(zip(keys, labels))
    counts = Counter(keys)
    return 1-sum(F(u*u, counts[x]) for (x, _), u in cells.items())/len(keys)


def messages(xs, mask):
    return [tuple(v for j, v in enumerate(row) if mask >> j & 1) for row in xs]


def norm(x, y):
    return F(sum(a != b for a, b in zip(x, y, strict=True)), len(x))


def transfer(xs, target, pred):
    err = [int(a != b) for a, b in zip(target, pred, strict=True)]
    rate = norm(target, pred)
    d = len(xs[0])
    table = {}
    for m in range(2**d):
        keys = messages(xs, m)
        y, p, e = (dis(keys, f) for f in (target, pred, err))
        cells = defaultdict(list)
        for i, k in enumerate(keys):
            cells[k].append(i)
        plus = minus = 0
        for ids in cells.values():
            for i, j in product(ids, repeat=2):
                scale = F(1, len(ids)*len(xs))
                plus += scale*((target[i] != target[j]) and (pred[i] == pred[j]))
                minus += scale*((target[i] == target[j]) and (pred[i] != pred[j]))
        assert plus-minus == y-p and plus+minus == e
        assert abs(y-p) <= e <= 2*rate*(1-rate)
        table[m] = y, p, e
    for a in table:
        for b in table:
            if a & b != a:
                continue
            y, p, e = [x-z for x, z in zip(table[a], table[b])]
            assert e >= 0 and p >= 0 and y >= 0
            assert (y+p-2*rate <= 0) or (y+p-2*rate)**2 <= 4*y*p
    for count in range(d+1):
        choices = [m for m in table if m.bit_count() == count]
        ybest = min(table[m][0] for m in choices)
        pbest = min(table[m][1] for m in choices)
        for m in choices:
            if table[m][1] != pbest:
                continue
            regret = table[m][0]-ybest
            assert regret <= 4*rate*(1-rate)
            # 用代理标签的条件分布作预测器，超出真标签最优恢复风险的平方损失。
            groups = defaultdict(list)
            for i, key in enumerate(messages(xs, m)):
                groups[key].append(i)
            excess = sum(F(2*len(ix), len(xs)) *
                         F(sum(int(target[i])-int(pred[i]) for i in ix), len(ix))**2
                         for ix in groups.values())
            assert excess == 2*rate-table[m][0]-table[m][1]+2*sum(
                F(2, len(xs))*sum((int(target[i])-F(sum(target[j] for j in ix), len(ix)))*
                                          (int(pred[i])-F(sum(pred[j] for j in ix), len(ix))) for i in ix)
                for ix in groups.values())
            assert abs(table[m][0]-table[m][1])+excess <= 2*rate
            direct = sum(2*(int(target[i])-F(sum(int(pred[j]) for j in ix), len(ix)))**2
                         for ix in groups.values() for i in ix)/len(xs)
            assert direct == table[m][0]+excess
            assert direct-ybest <= 4*rate
    return table


def audit_cache(root):
    h = read(root, "scope", 16, "f1bb72283548738fa91c869126bc55fed102521f163e495bb930074997a345df")[:, -1]
    original = h[[0, 4, 8, 12]]
    c = np.array([1, -1, -1, 1]) @ original / 4
    scores = (h-original.mean(0))@(c/np.linalg.norm(c))
    xs = list(product(range(2), repeat=4))
    gold = [1 ^ v ^ a ^ r for v, a, r, _ in xs]
    raw = [int(v > 0) for v in scores]
    order = [x[2] for x in xs]
    fixed = [s ^ r for s, r in zip(raw, order)]
    assert [i for i in range(16) if gold[i] != fixed[i]] == [11]
    assert [norm(gold, a) for a in (raw, fixed)] == [F(7, 16), F(1, 16)]
    assert [dis(keys, gold) for keys in (raw, order, list(zip(raw, order)), fixed)] == [
        F(31, 63), F(1, 2), F(1, 10), F(1, 9)]
    for tag, g in (("原符号", raw), ("补顺序", fixed), ("全部反报", [1-x for x in gold])):
        rec = transfer(xs, gold, g)
        print(tag, "错率", norm(gold, g), "依次藏 v a r f，各为真值、代理、错误分歧")
        print([tuple(str(j) for j in rec[15 ^ (1 << i)]) for i in range(4)])
        names = "varf"
        threes = [m for m in rec if m.bit_count() == 3]
        print("最小代理损失三项",
              ["".join(names[i] for i in range(4) if m>>i & 1) for m in threes
               if rec[m][1] == min(rec[z][1] for z in threes)])
        print("只给 v、a", list(map(str, rec[3])), "只给 v、a、r", list(map(str, rec[7])))


def audit_tables():
    # x=(一均、一边、二均、二边、存档表、采用表)。0 表示复核或一号。
    original = [(a, 1-a, 1-a, a, 1-r, r) for a, r in product(range(2), repeat=2)]
    # 拓展时前四格来源任意，末两处仍然互补。
    free = [z+(1-r, r) for z in product(range(2), repeat=4) for r in range(2)]
    worlds = (original, free)
    for xs in worlds:
        y = [x[2*x[5]] for x in xs]
        fs = [[x[2*(1-x[4])] for x in xs], [1-x[2*x[5]+1] for x in xs],
              [x[0]^x[5] for x in xs]]
        losses = [norm(y, pred) for pred in fs]
        print(len(xs), "份的三种简化规则错误率", list(map(str, losses)))
        for pred in fs:
            transfer(xs, y, pred)
        assert losses == ([0, 0, 0] if len(xs) == 4 else [0, F(1, 2), F(1, 4)])
        assert dis(messages(xs, 1 | 32), y) == (0 if len(xs) == 4 else F(1, 4))
        assert dis(messages(xs, 1 | 4 | 16), y) == 0


def sharpness():
    # 只用符号权重，跳过重复取样。A 只看第一项，B 只看第二项，均可见场景。
    q = F(1, 100)
    for bump in [F(0), F(1, 100000)]:
        lam = 1/(1+4*q*(1-q))+bump
        rows = []
        for a, b in product(range(2), repeat=2):
            rows.append((lam*(q if a != b else 1-q)/2, (0, a), (0, b), a, b))
            rows.append(((1-lam)/4, (1, a), (1, b), a, a))
        def loss(mx, label):
            p, r = Counter(), Counter()
            for row in rows:
                p[row[mx]] += row[0]
                r[row[mx], row[label]] += row[0]
            return 1-sum(w*w/p[z] for (z, _), w in r.items())
        e = sum(row[0] for row in rows if row[3] != row[4])
        assert e == lam*q
        ya, yb, pa, pb = [loss(m, t) for t in [3, 4] for m in [1, 2]]
        assert ya == 0 and yb == pa+pb and pa >= pb
        if not bump:
            assert pa == pb and yb == 4*e*(1-q)
        else:
            assert pa > pb
        print("两类情况，错率、A/B真损失、A/B代理损失、损失比",
              [round(float(x), 8) for x in (e, ya, yb, pa, pb, yb/e)])


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("请启用断言")
    audit_cache(Path(argv[1]) if len(argv) > 1 else Path(gettempdir()) / "openo1-evidence-181217")
    audit_tables()
    sharpness()
