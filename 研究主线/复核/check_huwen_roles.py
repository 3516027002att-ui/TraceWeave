"""Reproduce the character-only proposal on one fixed anthology. Offline, no weights."""
from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
from pathlib import Path
import re
import tempfile

from bs4 import BeautifulSoup

SOURCE = "https://zh.wikisource.org/w/index.php?oldid=2595890"
DIGEST = "66812c1ca6add695879735351fe89b5ccd8172ee4b04b1840e6900ea2cffdb16"


def chunks(s):
    return [(m.start(), m.group()) for m in re.finditer(r"[^。；！？\n，、：]+", s)]


def joins(b):
    """One repeated tail, one repeated initial. No chosen conjunction."""
    for v in range(1, len(b)-1):
        for u in range(v):
            if (len(b[v][1]) >= 2 and b[u][1][-2:] == b[v][1][-2:]
                    and b[u][1][0] == b[v+1][1][0]):
                yield u, v, v+1


def spans(earlier, start, t, h, left):
    """Propose equal-width endpoints either side of one unknown character."""
    for width in (2, 3):
        j = h-width if left else h+1
        if j < 0 or j+width > len(t):
            continue
        for p, s in earlier:
            for k in range(len(s)-width+1):
                if s[k] == t[j] and s[k+width-1] == t[j+width-1]:
                    yield p+k, p+k+width, start+j, start+j+width


def groups(b, radius, ordered=False):
    for x, (start, t) in enumerate(b):
        earlier = b[max(0, x-radius):x]
        for h, ch in enumerate(t):
            for a, d in product(spans(earlier, start, t, h, True),
                                spans(earlier, start, t, h, False)):
                if a[1] <= d[0] or (not ordered and d[1] <= a[0]):
                    yield x, ch, a, d


def proposals(b, radius=3, ordered=False):
    """Find two local patterns and an alternative cross-pattern in the same paragraph."""
    j = list(joins(b))
    if len(j) < 3:
        return
    g = list(groups(b, radius, ordered))
    for a, d in product(g, repeat=2):
        if d[0] <= a[0] or d[1] != a[1]:
            continue
        for u, v, w in j:
            if not (a[0] < u and b[w][0]+len(b[w][1]) <= min(d[2][0], d[3][0])):
                continue
            for h, i, k in j:
                if d[0] < h and (u, i, k) in j:
                    yield a, d, (u, v, w), (h, i, k)


def return_names(s, p):
    b = chunks(s)
    v = p[3][1]
    # Only the block where the second use is proposed. Do not infer its subject.
    t = b[v][1]
    return [[any(s[u:w] in t for u, w in ((a, z), (c, e)))
             for a, z, c, e in g[2:]] for g in p[:2]]


def bigrams(s):
    return {s[i:i+2] for i in range(len(s)-1)}


def aliases(s, group):
    return [{s[a:b], s[c:d]} for a, b, c, d in group[2:]]


def near_pairs(material, skip, names):
    for n, blocks in enumerate(material):
        if n == skip:
            continue
        for x in range(len(blocks)):
            for y in range(x, min(x+2, len(blocks))):
                if all(any(w in s for w in ws for _, s in blocks[x:y+1]) for ws in names):
                    yield n, x, y


def shared_roles(material, skip, role):
    for n, blocks in enumerate(material):
        if n == skip:
            continue
        for (p, u), (q, v) in zip(blocks, blocks[1:]):
            for i in range(1, len(u)-2):
                for j in range(1, len(v)-2):
                    if u[i:i+2] != v[j:j+2]:
                        continue
                    ends = bigrams(u[i+2:]) | bigrams(v[j+2:])
                    if role & ends:
                        yield n, p, q, u[i:i+2], sorted(role & ends)


def check_neighbors(s, material, n, proposal):
    for g in proposal[:2]:
        names = aliases(s, g)
        role = set.intersection(*(set().union(*(bigrams(w) for w in a)) for a in names))
        neighbors = list(near_pairs(material, n, names))
        bridges = list(shared_roles(material, n, role)) if role else []
        print("shared strings, full pairs, bridges", sorted(role), neighbors, bridges)
        if g == proposal[0]:
            assert not neighbors and bridges == [(89, 111, 126, "便是", ["醫生"])]
        else:
            assert not bridges and neighbors == [(91, 29, 30)]


def check(ps):
    material = [chunks(s) for s in ps]
    assert sum(map(len, material)) == 2010
    assert sum(len(list(joins(b))) for b in material) == 22
    for r, expected in ((2, (440, 103, 0)), (3, (727, 135, 1))):
        g = [(n, a) for n, b in enumerate(material) for a in groups(b, r)]
        out = [(n, p) for n, b in enumerate(material) for p in proposals(b, r)]
        got = len(g), len({(n, a[0]) for n, a in g}), len(out)
        print("radius, matches, distinct blocks, combined proposals", r, *got)
        assert got == expected
    no, p = out[0]
    print("paragraph, proposals", no, p)
    assert no == 90 and p[2:] == ((14, 15, 16), (23, 24, 25))
    s = ps[no]
    check_neighbors(s, material, no, p)
    for g in p[:2]:
        print(g[1], [(s[a:z], s[c:e]) for a, z, c, e in g[2:]])
    assert return_names(s, p) == [[False, False], [False, False]]
    rev = s.replace("張先生和李先生", "李先生和張先生").replace("老聃和孔丘", "孔丘和老聃")
    for label, t, ordered, expected in (
        ("no repeated question", s.replace("為什麼呢？", ""), False, 1),
        ("comma", s.replace("。診察時", "，診察時").replace("。見解不同", "，見解不同"), False, 1),
        ("reversed", rev, False, 2), ("must preserve order", rev, True, 0),
        ("connector", s.replace("故見解", "所以見解").replace("故他們", "所以他們"), False, 0),
        ("pronouns", s.replace("因張先生和李先生", "因二人").replace("因為老聃和孔丘", "因為二人"), False, 0),
    ):
        total = len(list(proposals(chunks(t), ordered=ordered)))
        print(label, total)
        assert total == expected
    for subject, expected in (("張醫生和李醫生", [[True, True], [False, False]]),
                              ("老聃和孔丘", [[False, False], [True, True]]),
                              ("兩位醫生", [[False, False], [False, False]])):
        t = s.replace("見解不同，故解決的方法", subject+"見解不同，故解決的方法")
        q, = proposals(chunks(t))
        assert p == q and return_names(t, q) == expected
        print(subject, return_names(t, q))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__, epilog=SOURCE)
    parser.add_argument("html", type=Path, nargs="?", default=Path(tempfile.gettempdir()) /
                        "openo1_theory_huwen_20261219.html")
    args = parser.parse_args()
    if not args.html.is_file():
        parser.error(f"Pass the local UTF-8 HTML file for {SOURCE}")
    root = BeautifulSoup(args.html.read_text(encoding="utf-8"), "html.parser")
    records = [p.get_text().strip() for p in root.select_one("div.mw-parser-output").find_all("p")]
    if sha256("\n".join(records).encode()).hexdigest() != DIGEST:
        parser.error("Paragraph text mismatch. Check source edition, HTML layout and parser.")
    if not __debug__:
        parser.error("Run without -O to enable verification.")
    check(records)
