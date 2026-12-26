"""有限路径中先锁定中段再交换两端。直接枚举、条件均值及最小二乘三路核对。
python -B -X utf8 check_interval_use.py [小取.html tokenizer.json]
仅标准库。可选的文字检查另需既有的 tokenizers 和 bs4。
"""

from collections import defaultdict
from fractions import Fraction as Q
from itertools import combinations, product
from pathlib import Path
from functools import cache
import sys


def average(items):
    return sum(items, Q(0)) / len(items)


def dot(a, b, weights):
    return sum(x * y * w for x, y, w in zip(a, b, weights, strict=True))


def residual(variables, y, w):
    basis = []
    r = y.copy()
    for col in variables:
        a = list(map(Q, col))
        for v in basis:
            c = dot(v, a, w) / dot(v, v, w)
            a = [x - c * b for x, b in zip(a, v, strict=True)]
        if any(a):
            basis.append(a)
            c = dot(r, a, w) / dot(a, a, w)
            r = [x - c * b for x, b in zip(r, a, strict=True)]
    return dot(r, r, w)


def variables(rows, k):
    yield [1] * len(rows)
    for t in range(len(rows[0]) - k + 1):
        cols = [r[t : t + k] for r in rows]
        for val in sorted(set(cols))[1:]:
            yield [int(s == val) for s in cols]


def project(rows, y, prob, state):
    # t 两侧切口，半开区间 [i,j)。空区间只给边界状态。
    @cache
    def p(i, j):
        labels = [r[i:j] if i != j else state(r, i) for r in rows]
        mass = defaultdict(Q)
        total = defaultdict(Q)
        for k, v, w in zip(labels, y, prob, strict=True):
            mass[k] += w
            total[k] += w * v
        return [total[t] / mass[t] for t in labels]

    return p


def effects(rows, y, w, state):
    n = len(rows[0])
    p = project(rows, y, w, state)
    terms = {}
    for j in range(n):
        terms[j, j] = [b - a for b, a in zip(p(j, j + 1), p(j, j), strict=True)]
        for i in range(j):
            terms[i, j] = [
                a - b - c + d
                for a, b, c, d in zip(
                    p(i, j + 1), p(i, j), p(i + 1, j + 1), p(i + 1, j), strict=True
                )
            ]
    return {k: v for k, v in terms.items() if any(v)}


def split_direct(rows, y, weights, state, i, j):
    group = defaultdict(list)
    all_y = dict(zip(rows, y, strict=True))
    for r in rows:
        group[r[i + 1 : j] if j > i + 1 else state(r, j)].append(r)
    prob = dict(zip(rows, weights, strict=True))
    total = Q(0)
    for parts in group.values():
        mass = sum(prob[r] for r in parts)
        for a, b in combinations(parts, 2):
            x, y = a[:j] + b[j:], b[:j] + a[j:]
            assert x in all_y and y in all_y
            assert prob[a] * prob[b] == prob[x] * prob[y]
            d = all_y[a] + all_y[b] - all_y[x] - all_y[y]
            total += d * d * prob[a] * prob[b] / (2 * mass)
    return total


def check(rows, y, w, state, ks=None):
    n = len(rows[0])
    assert len(set(rows)) == len(w) == len(y) and all(k > 0 for k in w)
    w = [Q(k, sum(w)) for k in w]
    y = list(map(Q, y))
    terms = effects(rows, y, w, state)
    mean = dot(y, [1] * len(w), w)
    assert [mean + sum(a[k] for a in terms.values()) for k in range(len(w))] == y
    assert not any(dot(a, b, w) for a, b in combinations(terms.values(), 2))
    masses = {k: dot(v, v, w) for k, v in terms.items()}
    assert sum(masses.values()) == dot(y, y, w) - mean * mean
    for k in ks or range(1, n + 1):
        error = residual(variables(rows, k), y, w)
        assert error == sum(mass for (a, b), mass in masses.items() if b - a >= k)
    swap = {}
    for i, j in combinations(range(n), 2):
        swap[i, j] = split_direct(rows, y, w, state, i, j)
        assert swap[i, j] == sum(m for (a, b), m in masses.items() if a <= i and b >= j)
    for i, j in combinations(range(n), 2):
        both = (
            swap[i, j]
            - swap.get((i - 1, j), 0)
            - swap.get((i, j + 1), 0)
            + swap.get((i - 1, j + 1), 0)
        )
        assert both == masses.get((i, j), 0)
    return terms, masses, swap


def constrained():
    # 同一个状态下将来只看此状态。禁止两个 1 连用，非均匀。
    rows, w, y = [], [], []
    for bits in product((0, 1), repeat=5):
        if any(a * b for a, b in zip(bits, bits[1:])):
            continue
        seq = (0,) + bits
        rows.append(tuple(zip(seq[:-1], bits, strict=True)))
        prob = Q(1)
        for i, (a, b) in enumerate(rows[-1]):
            p = Q(i + 1, i + 3) if not a else Q(0)
            prob *= p if b else 1 - p
        w.append(prob)
        y.append(
            5 * bits[0] * bits[4]
            + 3 * bits[1] * bits[3]
            - 2 * bits[2]
            + bits[0] * bits[2] * bits[4]
        )
    assert sum(w) == 1

    def state(r, i):
        return r[i - 1][1] if i else 0

    terms, masses, swap = check(rows, y, w, state)
    print("有禁配，五步路径、非零项、变差", len(rows), len(terms), sum(masses.values()))
    print(
        "非局部合计及重复跨切口",
        sum(m for (i, j), m in masses.items() if j > i),
        sum(swap[i, i + 1] for i in range(4)),
    )
    # 只有相同的两份拷贝，错用独立入口。
    copies = [(0, 0), (1, 1)]
    forces = effects(copies, [0, 1], [Q(1, 2)] * 2, lambda r, i: 0)
    assert forces[0, 1] == [Q(1, 2), Q(-1, 2)]
    assert residual(variables(copies, 1), [Q(0), Q(1)], [Q(1, 2)] * 2) == 0
    print("联动两份文字，拿掉边界状态会冒出一个多余项", forces[0, 1])
    # 真的交叉。发现随后一项比对两端的关系，只算一次。
    series = [(a, 0, 0, b) for a, b in product((0, 1), repeat=2)]
    _, m, swap = check(
        series, [int(v[0] == v[3]) for v in series], [1] * 4, lambda r, i: 0
    )
    assert m == {(0, 3): Q(1, 4)} and sum(swap[i, i + 1] for i in range(3)) == Q(3, 4)


def mo(path, tok):
    from check_balanced_readings import read_four

    rows, info, tk = read_four(path, tok)
    values = [int(item["partition"]) for item in info]

    def state(r, i):
        # 两个变化区各自内部保持同一个选择。进入和离开时恢复公共状态。
        return r[i - 1] if 3 < i < 19 or 56 < i < 76 else None

    # 边界必须能由任一相邻 token 在本组中认出。前一枚词号作状态名。
    for i in range(1, len(rows[0])):
        assert all(
            r[i] != s[i] or state(r, i) == state(s, i) for r, s in combinations(rows, 2)
        )
    _, m, swap = check(rows, values, [1] * 4, state, [1, 4, 38, 39])
    assert m == {(18, 56): Q(1, 4)}
    assert sum(swap[i, i + 1] for i in range(86)) == Q(38, 4)
    print(
        "原始词位区间项",
        m,
        "跨切口非零数",
        sum(bool(swap[i, i + 1]) for i in range(86)),
    )
    print("端点", [(i, tk.decode([rows[0][i]])) for i in (18, 56)])
    # 改为判断与原版相同的有向配对，双换后不通过。
    precise = [
        int(item["left"] == info[0]["left"] and item["right"] == info[0]["right"])
        for item in info
    ]
    assert precise == [1, 0, 0, 0]
    _, m2, _ = check(rows, precise, [1] * 4, state, [1, 38, 39])
    assert m2 == {(3, 3): Q(1, 16), (56, 56): Q(1, 16), (18, 56): Q(1, 16)}
    print("补上方向", m2)


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) not in (1, 3):
        raise SystemExit(__doc__)
    constrained()
    if len(sys.argv) == 3:
        mo(*map(Path, sys.argv[1:]))
    print("OK")
