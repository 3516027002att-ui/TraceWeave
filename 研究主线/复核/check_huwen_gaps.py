"""《问题与主义》一份合编本。开发核对，只做字符串检索和最小编辑代价，不推断作者。
python -B check_huwen_gaps.py [local.html]。版本与 check_huwen_roles.py 相同。
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import re
from tempfile import gettempdir

from bs4 import BeautifulSoup
from check_huwen_roles import DIGEST, SOURCE


def anthology(path):
    root = BeautifulSoup(path.read_text(encoding="utf-8"), "html.parser").select_one("div.mw-parser-output")
    tags = root.find_all("p")
    ps = [p.get_text().strip() for p in tags]
    headings = root.find_all("h2")
    ix = {id(h): j for j, h in enumerate(headings)}
    sect = [ix[id(p.find_previous("h2"))] for p in tags]
    if (sha256("\n".join(ps).encode()).hexdigest() != DIGEST or
            Counter(sect) != {0: 19, 1: 30, 2: 10, 3: 25, 4: 13} or sect != sorted(sect)):
        raise ValueError("Unexpected text or section layout")
    return ps, sect


def candidates(ps, sect, width):
    # A match is an old paragraph and an offset. No word, source or paragraph selector.
    idx = defaultdict(list)
    for i, p in enumerate(ps):
        for j in range(len(p)-width+1):
            idx[p[j:j+width]].append((i, j))
    for n, p in enumerate(ps):
        for m in re.finditer(r"「([^「」]+)」", p):
            q = m[1]
            if len(q) < 2 * width:
                continue
            by = defaultdict(list)
            for t in range(len(q)-width+1):
                for i, j in idx[q[t:t+width]]:
                    if sect[i] < sect[n]:
                        by[i, j-t].append(t)
            yield (n, m.start(1)), q, by


def predict_fixed(ps, by, h, w):
    # Equivalent to removing the held-out character BEFORE querying every legal window.
    for (i, j), ts in by.items():
        if not 0 <= j+h < len(ps[i]):
            continue
        rest = [u for u in ts if not u <= h < u+w]
        if rest and rest[-1]-rest[0] >= w:
            yield i, j+h


def locate(ps, sect, w=6):
    hits = Counter()
    groups = defaultdict(list)
    qs = {}
    sides = {}
    for (n, k), q, by in candidates(ps, sect, w):
        qs[n, k] = q
        for (i, j), ts in by.items():
            if 0 in ts:
                groups[n, i, j].append(k)
        middle = len(q)//2
        left = {i for (i, _), ts in by.items() if ts[0]+w <= middle}
        right = {i for (i, _), ts in by.items() if ts[-1] >= middle}
        sides[n, k] = (left, right)
        for h, c in enumerate(q):
            src = list(predict_fixed(ps, by, h, w))
            hits[len(src)] += 1
            if len(src) == 1:
                i, j = src[0]
                hits["different"] += int(ps[i][j] != c)
    joint = {a: b for a, b in groups.items() if len(b) > 1}
    print("same onset", joint)
    print("quotes / positions / sites, mismatch", len(qs), sum(map(len, qs.values())), hits)
    both = {a: b for a, b in sides.items() if all(b)}
    same = {a: b for a, b in both.items() if set.intersection(*b)}
    print("two halves", len(both), "same old paragraph", len(same))
    print("no common old paragraph", {a: v for a, v in both.items() if a not in same})
    assert joint == {(69, 29, 255): [11, 39, 104]}
    assert sides[69, 11] == ({29}, {29}) and sides[69, 39] == ({29}, set())
    assert sides[69, 104] == ({29}, {55})
    assert len(both) == 15 and len(same) == 12
    assert both.keys() - same.keys() == {(66, 76), (69, 104), (72, 24)}
    assert hits == {0: 634, 1: 257, 2: 122, "different": 33}
    assert len(qs) == 24 and sum(map(len, qs.values())) == 1013
    return qs


def table(q, p):
    """Unit edit distance from each q prefix to a substring ending at each p boundary."""
    a = [[0] * (len(p)+1)]
    for k, t in enumerate(q):
        row = [k+1]
        prev = a[-1]
        for j, c in enumerate(p):
            row.append(min(row[-1]+1, prev[j+1]+1, prev[j]+(t != c)))
        a.append(row)
    return a


def all_best(q, pool):
    scores = [(min(table(q, p)[-1]), i) for i, p in pool]
    d = min(s for s, _ in scores)
    return d, {i for s, i in scores if s == d}


def hidden_site(q, h, pool):
    # All sites before reading the original character. I=insert, else align with p[j].
    low, gap = {}, float("inf")
    for i, p in pool:
        a = table(q[:h], p)[-1]
        b = table(q[h+1:][::-1], p[::-1])[-1][::-1]
        for j, c in enumerate(p):
            v = a[j]+b[j+1]
            if v <= low.get(c, (float("inf"), []))[0]:
                if c not in low or v < low[c][0]:
                    low[c] = (v, [])
                low[c][1].append((i, j))
        gap = min(gap, min(x+1+y for x, y in zip(a, b, strict=True)))
    return low, gap


def summary(low, gap, c):
    m = min(v for v, _ in low.values())
    closest = {a for a in low if low[a][0] == m}
    d = min(gap, low[c][0] if c in low else float("inf"), m+1)
    modes = set()
    if d == gap:
        modes.add("I")
    if c in low and low[c][0] == d:
        modes.add("M")
    if m+1 == d and closest - {c}:
        modes.add("S")
    return m, closest, d, "".join(sorted(modes))


def gap_widths(q, h, p, d):
    # Fix the end of the last consumed q character and start of the next.
    assert 0 < h < len(q)
    a = table(q[:h-1], p)[-1]
    b = table(q[h+1:][::-1], p[::-1])[-1][::-1]
    left = [min(a[j]+1, a[j-1]+(p[j-1] != q[h-1]) if j else d+1)
            for j in range(len(p)+1)]
    right = [min(b[j]+1, b[j+1]+(p[j] != q[h]) if j < len(p) else d+1)
             for j in range(len(p)+1)]
    return {(j, z) for j, v in enumerate(left)
            for z in range(j, min(j+d, len(p))+1) if v+z-j+right[z] == d}


def check(ps, sect, quotes):
    # Checks below use chosen examples for the algebra only. Not unseen retrieval.
    cases = {
        (66, 165): (7, {51}, {3: (6, set("問題的"), "IMS"), 4: (6, set("題的"), "IMS"),
                            40: (6, {"尺"}, "S"), 41: (7, {"尺", "度"}, "M")}),
        (67, 41): (1, {24}, {23: (0, {"彩"}, "S")}),
        (69, 11): (0, {29}, {8: (0, {"那"}, "M")}),
        (69, 39): (41, {38}, {}),
        (69, 104): (87, {24}, {}),
        (71, 130): (2, {28}, {10: (1, {"點"}, "S"), 12: (1, {"通"}, "S")}),
        (80, 34): (2, {34}, {23: (2, set("自然愈"), "M")}),
    }
    for key, (d, best, tests) in cases.items():
        pool = [(i, p) for i, p in enumerate(ps) if sect[i] < sect[key[0]]]
        q = quotes[key]
        assert all_best(q, pool) == (d, best)
        print(key, "best", best, d, "/", len(q))
        for h, expected in tests.items():
            low, gap = hidden_site(q, h, pool)
            m, top, actual, modes = summary(low, gap, q[h])
            print(" ", h, q[h], m, "".join(sorted(top)), modes)
            assert (m, top, modes) == expected and actual == d
            # Cross-check here only. In these examples the old best paragraph still wins.
            a = min(top)
            for i in best:
                assert min(table(q[:h]+a+q[h+1:], ps[i])[-1]) == min(m, gap)
            if key == (66, 165) and h == 40:
                assert low["尺"] == (6, [(51, 176)]) and gap > 7
        if key == (80, 34):
            assert gap_widths(q, 23, ps[34], d) == {(76, 78)}
            assert ps[34][76:78] == "自然"


def pairs(ps, sect, quotes):
    # Non-fluent replacements are solely diagnostics for a character metric.
    pool = [(i, p) for i, p in enumerate(ps) if sect[i] < sect[66]]
    a, b = quotes[66, 165], quotes[66, 108]
    for u, d in {"社會": 7, "的會": 6, "社題": 6, "的題": 6, "問題": 5}.items():
        assert all_best(a[:3]+u+a[5:], pool) == (d, {51})
    for u, (d, fixed) in {"方法": (12, 12), "的法": (12, 12),
                          "方方": (12, 13), "的方": (11, 12)}.items():
        t = b[:-2]+u
        assert all_best(t, pool) == (d, {2})
        row = table(t, ps[2])[-1]
        assert row[98] == fixed
        print(u, d, [i for i, w in enumerate(row) if w == d], "end=98", fixed)
    for h in (40, 41):
        low, gap = hidden_site(b, h, pool)
        assert min(gap, min(v for v, _ in low.values())) == 12


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__, epilog=SOURCE)
    parser.add_argument("html", type=Path, nargs="?", default=Path(gettempdir()) / "openo1_theory_huwen_20261219.html")
    if not __debug__:
        parser.error("Run without -O")
    ps, sect = anthology(parser.parse_args().html)
    quotes = locate(ps, sect)
    check(ps, sect, quotes)
    pairs(ps, sect, quotes)
    print("OK")
