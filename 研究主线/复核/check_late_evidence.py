"""只对已印出的数和受限位数复核。用分组求和，既不拟合也不列举十万份原表。
python -B -X utf8 check_late_evidence.py article.pdf [tokenizer.json]
"""

from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations
from math import prod
from pathlib import Path
import re
import sys
from unicodedata import normalize

import fitz
from propose_year_uses import HASH


def pick(pdf, tok):
    assert sha256(pdf.read_bytes()).hexdigest() == HASH
    with fitz.open(pdf) as doc:
        texts = [
            " ".join(normalize("NFKC", doc[j - 1].get_text()).split()) for j in (8, 11)
        ]
    matches = [list(re.finditer(r"school\.([a-z.]+) (\d+\.\d+)", s)) for s in texts]
    assert [[m[1] for m in rows] for rows in matches] == [
        ["illit", "prim", "med", "high", "post.high"],
        ["illit", "prim", "med", "high"],
    ]
    if tok:
        from tokenizers import Tokenizer

        assert (
            sha256(tok.read_bytes()).hexdigest()
            == "fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927"
        )
        tk = Tokenizer.from_file(str(tok))
        for j, (s, rows) in enumerate(zip(texts, matches)):
            z = tk.encode(s, add_special_tokens=False)
            coords = []
            for m in rows:
                a = m.start(2) if j else s.index(".", m.start(2)) - 1
                b = m.end(2) if j else a + 1
                idx = [i for i, (x, y) in enumerate(z.offsets) if x < b and y > a]
                coords.append((min(idx), max(idx) + 1))
            print("第", (8, 11)[j], "页", coords)
            assert (
                coords
                == [
                    [(290, 291), (305, 306), (317, 318), (329, 330), (342, 343)],
                    [(181, 186), (203, 209), (226, 231), (246, 251)],
                ][j]
            )
    return [[F(m[2]) for m in row] for row in matches]


def histogram(allowed):
    h = Counter({0: 1})
    for choices in allowed:
        updated = Counter()
        for n, w in h.items():
            for y in choices:
                updated[n + y] += w
        h = updated
    return h


def subsets(g):
    return [frozenset(t) for s in range(len(g) + 1) for t in combinations(sorted(g), s)]


def minimum(g):
    return {a for a in g if not any(b < a for b in g)}


def patterns(g):
    return sorted("".join(str(i + 1) for i in sorted(e)) or "-" for e in g)


def changes(v, p, unit=F(1), tol=F(1, 2000000)):
    # 每组的指定数位可以取 0 到 9，其余位不变。前 3 项各单独成组，最后两项合组。
    d = [int(x / unit) % 10 for x in v]
    g = [(0,), (1,), (2,), (3, 4)]
    totals = range(-sum(d), 46 - sum(d))
    numerators = [sum(v[i] for i in block) for block in g]
    # 按总变化 k 计算每一组与印刷比例相容的局部变化。给原量半个末位误差。
    allowed = []
    for j, grp in enumerate(g):
        ok = set()
        for k in totals:
            t = sum(v) + unit * k
            assert t - 5 * tol > 0
            for a in range(
                -sum(d[i] for i in grp), 9 * len(grp) - sum(d[i] for i in grp) + 1
            ):
                z = numerators[j] + a * unit
                # 分母与分子误差相关。这里先用包住所有真值的保守区间排除不相交。
                low = 100 * (z - len(grp) * tol) / (t + 5 * tol)
                high = 100 * (z + len(grp) * tol) / (t - 5 * tol)
                if low <= p[j] + F(1, 2000) and high >= p[j] - F(1, 2000):
                    # 保留的每一项在取印刷中心时也成立，因而可同时实现。
                    assert abs(100 * z / t - p[j]) < F(1, 2000)
                    ok.add((k, a))
        allowed.append(ok)
    profiles = [Counter() for _ in range(5)]
    for mask in subsets(range(5)):
        delta = [
            {x - y for x in range(10) if (x != y) == (i in mask)}
            for i, y in enumerate(d)
        ]
        h = [histogram([delta[i] for i in grp]) for grp in g]
        available = histogram(delta)
        profiles[0][mask] = sum(available.values())
        for k in available:
            part = Counter({0: 1})
            for j, counts in enumerate(h):
                curr = Counter()
                for old, w in part.items():
                    for a, c in counts.items():
                        if (k, a) in allowed[j]:
                            curr[old + a] += w * c
                part = curr
                # 余下组未约束，按可取和补齐。
                tail = histogram(delta[max(g[j]) + 1 :])
                vcount = sum(w * tail[k - a] for a, w in part.items())
                if vcount:
                    profiles[j + 1][mask] += vcount
    assert sum(profiles[0].values()) == prod(10 for _ in d)
    assert all(not (profiles[t + 1] - profiles[t]) for t in range(4))
    return allowed, profiles


def timeline(profiles, target):
    # 对每种不同的改动位置组，留最后仍可行的时刻。t 表示已读入前 t 份百分比。
    death = {
        s: max(t for t, p in enumerate(profiles) if s in p) + 1
        for s in profiles[0]
        if target in s
    }
    born = {s: max((v for e, v in death.items() if e < s), default=0) for s in death}
    compact = {s: (born[s], k) for s, k in death.items() if born[s] < k}
    for t, p in enumerate(profiles):
        mistakes = {s for s in p if target in s}
        frontier = {s for s, (a, b) in compact.items() if a <= t < b}
        assert minimum(mistakes) == frontier
        sufficient = {s for s in subsets(range(5)) if all(s & d for d in mistakes)}
        assert sufficient == {
            s for s in subsets(range(5)) if all(s & d for d in frontier)
        }
        minimal = minimum(sufficient)
        assert set().union(*minimal) == set().union(*frontier)
        yield minimal, frontier, compact


def run(pdf, tok=None):
    v, p = pick(pdf, tok)
    print("原量与百分比", list(map(float, v)), list(map(float, p)))
    allowed, profiles = changes(v, p)
    print("百分比1容许的合计、分子变化", sorted(allowed[0]))
    assert allowed[0] == {(0, 0)}
    assert [s for s in allowed if (0, 0) not in s] == []
    assert all({z for k, z in pairs if k == 0} == {0} for pairs in allowed)
    counts = [sum(c.values()) for c in profiles]
    assert counts == [100000, 220, 45, 9, 9]
    print("逐次相容数量", counts)
    for i in range(5):
        rows = list(timeline(profiles, i))
        print(
            "恢复第",
            i + 1,
            "个旧原量",
            "极小组",
            [patterns(row[0]) for row in rows],
            "需留反例组",
            len(rows[0][2]),
        )
        if i == 2:
            assert [patterns(s) for s, _, _ in rows] == [
                ["3"],
                ["245", "3"],
                ["3", "45"],
                ["-"],
                ["-"],
            ]
            print(
                "第三项，反例活跃区间",
                {patterns([k])[0]: val for k, val in rows[0][2].items()},
            )
        if i == 3:
            assert [patterns(s) for s, _, _ in rows][-1] == ["4", "5"]
    print(
        "同一位数假设下，算至第 4 项与算至第 3 项的改动位置分布相同",
        profiles[4] == profiles[3],
    )
    assert profiles[4] == profiles[3]
    print(
        "保住第一个百分比时的极小非空改动",
        patterns(minimum({s for s in profiles[1] if s})),
    )
    for scale, counts, where in [
        (10, [100000, 1885, 75, 8, 8], [["3"], ["3"], ["3", "45"], ["-"], ["-"]]),
        (
            100,
            [100000, 13290, 1644, 230, 140],
            [["3"], ["3"], ["245", "3"], ["245", "3"], ["2", "3"]],
        ),
        (10**6, [100000] * 5, [["3"]] * 5),
    ]:
        _, other = changes(v, p, F(1, scale))
        record = [patterns(res[0]) for res in timeline(other, 2)]
        assert [sum(c.values()) for c in other] == counts and record == where
        print("改动单位", F(1, scale), "逐次相容数量", counts, "第三项的极小组", record)


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) not in (2, 3):
        raise SystemExit(__doc__)
    run(*map(Path, sys.argv[1:]))
