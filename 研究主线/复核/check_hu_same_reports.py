"""第 18–23 项报告的另一份构造，补回早稿链接冲突后缺失的核对。
python -B -X utf8 check_hu_same_reports.py [成稿.pdf]
解读和单位见 check_weaker_bounds.py。这里 C、C' 保持原稿负向。
"""

from collections import Counter
from fractions import Fraction as Q
from itertools import accumulate, pairwise
from pathlib import Path
from sys import argv

from check_weaker_bounds import (
    EXPECTED,
    complete,
    marginal,
    read_report,
    scaled,
    six,
    summary,
)

# 质量、U=-X、V=Y、T=Z。这里只输入原单位毫秒。再按另一张短表给 B=-E。
UVT = [
    (135, 39, -112, 268),
    (260, 39, -112, -146),
    (389, 22, -15, -146),
    (1, 22, "0.02", -146),
    (4, 22, "40.02", "0.02"),
    (1347, 22, 50, -59),
    (3100, "62.99", "85.01", 44),
    (3164, 59, 153, 44),
    (100, 115, 153, 44),
    (500, 85, 328, 101),
    (500, 114, 299, 268),
    (113, -300, 900, 791),
    (22, 200, 900, 791),
    (365, 200, 900, 400),
]
B = [(2009, -182), (3, "0.02"), (5488, 47), (2000, 280), (500, 700)]


def cumulative(rows):
    ends = list(accumulate(r[0] for r in rows))
    assert ends[-1] == 10000

    def get(t):
        return next(
            tuple(map(scaled, r[1:])) for h, r in zip(ends, rows, strict=True) if t < h
        )

    return set(ends), get


def verify(expected):
    a, first = cumulative(UVT)
    b, second = cumulative(B)
    tab = []
    for low, high in pairwise(sorted(a | b | {0})):
        u, v, z = first(low)
        e = -second(low)[0]
        tab.append((high - low, z - v, u, v, z, e))
    tab.sort(key=lambda r: r[1])
    bins = list(accumulate(r[0] for r in tab))

    def cell(t):
        return next(r[1:] for h, r in zip(bins, tab, strict=True) if t < h)

    cuts = sorted({0, *bins, *[(x + 5000) % 10000 for x in bins]})
    law = Counter()
    for low, high in pairwise(cuts):
        cp, u, v, z, e = cell(low)
        c = cell((low + 5000) % 10000)[0]
        assert c != cp
        on = 200000
        og = on + v
        sg = og + c
        sn = sg + u
        obs = complete((sg, sn, sn + z + e, og, on, on + z))
        assert six(obs) == (u + v, -e, u, -c, v, z)
        assert obs[5] - obs[3] == cp
        law[obs] += high - low
    real = marginal(law, lambda r: r[10])
    other = marginal(law, lambda r: r[5] - r[3])
    assert real == other and max(other.values()) < 5000
    for i, target in enumerate(expected):
        assert summary(marginal(law, lambda r: six(r)[i])) == target

    def moment(f):
        return Q(sum(w * f(r) for r, w in law.items()), 10000 * 100**2)

    zero = moment(lambda r: (r[5] - r[3] + r[8] - r[9]) ** 2)
    pos = moment(lambda r: (r[10] + r[8] - r[9]) ** 2)
    expanded = moment(
        lambda r: r[10] ** 2 + (r[9] - r[8]) ** 2 - 2 * r[10] * (r[9] - r[8])
    )
    assert zero == 0 < pos == expanded
    print(
        "原段、合切段、最大同值质量（万分数）",
        len(tab),
        len(cuts) - 1,
        max(other.values()),
    )
    print("同分布、逐点不同、六行与三十项吻合，J", zero, pos)


if __name__ == "__main__":
    if not __debug__ or len(argv) > 2:
        raise SystemExit(__doc__)
    verify(read_report(Path(argv[1])) if len(argv) == 2 else EXPECTED)
