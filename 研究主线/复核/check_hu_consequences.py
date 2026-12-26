"""Hu 等第 22 页的条件反例。只读成稿、可选分词器。没有后验重算。
python -B -X utf8 check_hu_consequences.py manuscript.pdf [tokenizer.json]
所有数值以毫秒计。Counter 的整数值表示质量，不展开成样本。
"""

from collections import Counter
from fractions import Fraction as Q
from itertools import combinations, product
from math import factorial
from pathlib import Path
import re
from statistics import median
from sys import argv

import fitz
from check_hu import checked
from check_hu_roles import norm


def read_report(path, tok=None):
    with fitz.open(checked(path, 1)) as doc:
        p = norm(doc[21].get_text())
    section = p.split("RTs in matched trials.")[1].split("In experiment 4b")[0]
    vals = tuple(map(int, re.findall(r"median = (-?\d+),", section)))
    levels = tuple(
        int(z.replace(".", "")) for z in re.findall(r"(\d+\.\d\d)%", section)
    )
    signs = re.findall(r"\(\s*([<>]) (-?\d+(?:\.\d+)?)\)", section)
    # 版面行号有时出现在 HDI 之前，有时在后面。
    assert len(re.findall(r"95% HDI \[(-?\d+),? (-?\d+)\]", section)) == 4
    intervals = tuple(
        (int(x), int(y))
        for x, y in re.findall(
            r"95% (?:\d{3} )?HDI (?:\d{3} )?\[(-?\d+),? (-?\d+)\]", section
        )
    )
    assert vals == (633, 647, -8, 733, 713, 12, -19)
    assert intervals == (
        (614, 654),
        (628, 666),
        (-17, 2),
        (707, 756),
        (691, 734),
        (-4, 28),
        (-43, 4),
    )
    assert levels == (9455, 9450, 9300, 9283, 9490, 9488)
    assert signs == [
        ("<", "0"),
        ("<", "-0.05"),
        (">", "0"),
        (">", "0.05"),
        ("<", "0"),
        ("<", "-0.05"),
    ]
    if tok:
        from tokenizers import Tokenizer

        tk = Tokenizer.from_file(str(checked(tok, 2)))
        replaced = p.replace("median = -19,", "median = -18,")
        a, b = [tk.encode(q, add_special_tokens=False) for q in (p, replaced)]
        assert a.offsets == b.offsets
        changes = [
            (i, x, y)
            for i, (x, y) in enumerate(zip(a.ids, b.ids, strict=True))
            if x != y
        ]
        assert changes == [(768, 24, 23)]
        lo, hi = a.offsets[768]
        assert p[lo:hi] == "9" and replaced[lo:hi] == "8"
        print("页内 token 改动（从零起）", changes, "字符", lo, hi)
    return vals, intervals, levels


def project(law, fn):
    out = Counter()
    for row, n in law.items():
        out[fn(*row)] += n
    return out


def effect(x, y, z, w):
    return x - y, z - w


def alternate(x, y, z, w):
    return x - z, y - w


def difference(x, y, z, w):
    return x - y - z + w


def columns(x, y, z, w):
    return x, y, x - y, z, w, z - w, difference(x, y, z, w)


def triple(law, index):
    return project(law, lambda *r: tuple(r[k] for k in range(4) if k != index))


def common():
    data = [
        (510, 614, 631, 733, 707),
        (510, 614, 629, 756, 728),
        (510, 654, 666, 756, 734),
        (510, 614, 628, 707, 691),
        (1360, 633, 647, 733, 713),
        (1000, 633, 640, 733, 722),
        (660, 640, 647, 724, 713),
        (343, 641, 647, 725, 713),
        (1400, 639, 647, 725, 713),
    ]
    rest = [
        (400, 200, -400),
        (102, 200, -200),
        (27, 200, 400),
        (5, -2, 100),
        (17, -100, 2),
        (148, -600, -400),
        (2, -402, -400),
    ]
    data.extend((n, 647 + Q(a, 100), 647, 713 + Q(b, 100), 713) for n, a, b in rest)
    return Counter({tuple(t): n for n, *t in data})


def changes(row, dimension):
    """保留偶数端与奇数端的质量差。相同支点先抵消。"""
    diff = Counter()
    for t in product(range(2), repeat=dimension):
        diff[row(*t)] += (-1) ** sum(t)
    return +diff, -diff


def components():
    first = changes(lambda i, j, k, h: (633 + i, 641 - j, 733 - k, 722 + h), 4)
    second = changes(
        lambda i, j, k, h, r: (
            646 + i + r,
            Q(2595, 4) - j,
            Q(1465, 2) + k + r,
            734 - h,
        ),
        5,
    )
    for pair, m in ((first, 8), (second, 12)):
        a, b = pair
        assert a.total() == b.total() == len(a) == len(b) == m
        assert all(triple(a, j) == triple(b, j) for j in range(4))
        assert all(
            sum(n * d**u for d, n in project(a, difference).items())
            == sum(n * d**u for d, n in project(b, difference).items())
            for u in range(4)
        )
    a, b = second
    assert project(a, alternate) == project(b, alternate)
    assert project(a, difference) == project(b, difference)
    assert project(a, effect) != project(b, effect)
    return first, second


def quantile(h, k):
    for x, n in sorted(h.items()):
        k -= n
        if k <= 0:
            return x
    raise AssertionError("不足指定质量")


def interval(h, target):
    """约定覆盖至少 95% 的最短闭区间。独立复查端点与直接搜索。"""
    lo, hi = target
    assert sum(n for v, n in h.items() if lo <= v <= hi) >= 9500
    assert sum(n for v, n in h.items() if v <= lo) > 500
    assert sum(n for v, n in h.items() if v >= hi) > 500
    spans = sorted(
        (y - x, x, y)
        for x, y in combinations(sorted(h), 2)
        if sum(n for t, n in h.items() if x <= t <= y) >= 9500
    )
    assert max(h.values()) < 9500
    assert spans[0][1:] == target
    assert len(spans) == 1 or spans[1][0] > spans[0][0]


def verify(report):
    vals, intervals, levels = report
    a, b = components()
    shared = common()
    assert len(shared) == 16 and shared.total() == 7504
    worlds = {}
    for e, f in product(range(2), repeat=2):
        law = shared.copy()
        for x, k in ((a[e], 300), (b[f], 8)):
            law.update({r: n * k for r, n in x.items()})
        assert set(shared) & set(a[e]) == ({(633, 640, 733, 722)} if e else set())
        assert (
            len(law) == 36 - e and law.total() == 10000 and all(min(t) > 0 for t in law)
        )
        worlds[e, f] = law
        h = [project(law, lambda *r: columns(*r)[i]) for i in range(7)]
        med = tuple(quantile(row, 5000) for row in h)
        assert (
            med
            == tuple(quantile(row, 5001) for row in h)
            == vals[:-1] + (vals[-1] + e,)
        )
        for row, ci in zip(h, intervals, strict=True):
            interval(row, ci)
        probs = tuple(
            sum(n for t, n in h[j].items() if t * sign > m)
            for j, sign in ((2, -1), (5, 1), (6, -1))
            for m in (0, Q(1, 20))
        )
        assert probs == levels
        negative = sum(n for value, n in h[6].items() if value < -19)
        assert negative == 4800 and h[6][-19] == (0 if e else 300)
        together = sum(n for (x, y), n in project(law, effect).items() if x < 0 < y)
        assert together == 9257 + 8 * f
        print(
            (e, f),
            "7 项中位数",
            med,
            "区间合格",
            len(intervals),
            "万分数",
            probs,
            "同次",
            together,
        )
    base = worlds[0, 0]
    for (e, f), law in worlds.items():
        assert all(triple(law, i) == triple(base, i) for i in range(4))
        assert project(law, alternate) == project(worlds[e, 0], alternate)
        assert project(law, difference) == project(worlds[e, 0], difference)
        for r in range(5):
            diff = sum(n * d**r for d, n in project(base, difference).items()) - sum(
                n * d**r for d, n in project(law, difference).items()
            )
            assert diff == (7200 * e if r == 4 else 0)
    print("任意三列边际相同。固定第一项后，另一算法的二维联合分布相同。")


def smallest():
    for m in range(1, 8):
        xs, ys = changes(lambda *bits: bits, m)
        n = 2 ** (m - 1)
        assert xs.total() == ys.total() == n
        left, right = [[sum(2 * v - 1 for v in x) for x in table] for table in (xs, ys)]
        assert all(
            sum(v**k for v in left) == sum(v**k for v in right) for k in range(m)
        )
        assert sum(v**m for v in left) - sum(v**m for v in right) == (
            -2
        ) ** m * factorial(m)
        if m % 2:
            assert sorted([median(left), median(right)]) == [-1, 1]
        else:
            assert median(left) == median(right) == 0
            both = ([1 + v for v in seq] + [-m - 1] for seq in (left, right))
            assert sorted(median(seq) for seq in both) == [-1, 1]
    print("奇偶构造及低阶矩、中心两项、共同额外行已核到 7 列")


if __name__ == "__main__":
    if not __debug__ or len(argv) not in (2, 3):
        raise SystemExit(__doc__)
    smallest()
    verify(read_report(*map(Path, argv[1:])))
