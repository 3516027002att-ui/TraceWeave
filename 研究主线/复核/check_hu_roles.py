"""只读指定开发稿的 PDF。可再给同版 Rmd 检查公开的列选择，不运行 R。
python -B check_hu_roles.py manuscript.pdf [manuscript.rmd]
"""
from collections import Counter
from itertools import groupby, permutations
from pathlib import Path
import re
from sys import argv
from unicodedata import normalize

import fitz
from check_hu import checked, contrasts

PAIR = re.compile(r"\b([a-z]+)-([a-z]+)\b", re.I)
RESULT = re.compile(r"\b([a-z]+)\s*=\s*(?=-?\d)", re.I)
WORD = re.compile(r"[a-z]+", re.I)


def norm(s):
    return " ".join(normalize("NFKC", s).split())


def runs(p):
    """只在由标点、数字、空格、and 或 or 串连的连字符词上试一次矩形。"""
    r, end = [], 0
    for m in PAIR.finditer(p):
        if re.sub(r"(?i)\b(and|or)\b|[^a-z]", "", p[end:m.start()]):
            if r:
                yield r
            r = []
        r.append((m.start(), m[1].lower(), m[2].lower()))
        end = m.end()
    if r:
        yield r


def read(doc):
    pages, terms, cuts = {}, [], {}
    for n, page in enumerate(doc, 1):
        p = pages[n] = norm(page.get_text())
        cuts[n] = []
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                spans = line["spans"]
                line_text = norm("".join(t["text"] for t in spans))
                x, y = line["bbox"][:2]
                if 96 < x < 106 and y > 55 and len(line_text) > 16:
                    if p.count(line_text) == 1:
                        cuts[n].append(p.index(line_text))
                f = [(norm(t["text"]), t["size"], t["origin"][1])
                     for t in spans if t["text"].strip()]
                for i, (w, size, base) in enumerate(f):
                    def sub(j):
                        return (0 <= j < len(f) and f[j][1] < size and f[j][2] > base
                                and f[j][0].isascii() and f[j][0].isalpha())
                    if not sub(i + 1):
                        continue
                    bracket = re.fullmatch(r"\(([a-z]+)−([a-z]+)\)", w)
                    if bracket:
                        terms.append((n, f[i+1][0], bracket[1], bracket[2]))
                    elif i >= 2 and re.fullmatch("−[a-z]+", w) and sub(i - 1):
                        a, b, c, d = f[i-2][0], f[i-1][0], w[1:], f[i+1][0]
                        if f[i-2][1] == size and re.fullmatch("[a-z]+", a):
                            if (a == c) != (b == d):
                                terms.append((n, a, b, d) if a == c else (n, b, a, c))
    return pages, terms, cuts


def rectangle(pages):
    found = []
    for n, p in pages.items():
        for seq in runs(p):
            pos, u, v = zip(*seq)
            a, b = set(u), set(v)
            if (min(len(a), len(b)) >= 2 and not a & b
                    and len(a)*len(b) == len(set(zip(u, v))) == len(seq)):
                found.append((n, pos, set(zip(u, v))))
    return found


def check_rectangle(pages, cells):
    # 相邻两个同名统计量。前一个区间有两个组合，后一个只有一个新组合。
    triples = []
    for n, p in pages.items():
        start, prev = 0, None
        for m in RESULT.finditer(p):
            seq = [(x[1].lower(), x[2].lower()) for x in PAIR.finditer(p, start, m.start())]
            tags = [x for x in seq if x in cells]
            if prev and prev[0] == m[1].lower() and len(prev[1]) == 2 and len(tags) == 1:
                a, b, c = *prev[1], tags[0]
                adjacent = lambda i, j: sum(x != y for x, y in zip(i, j)) == 1
                centers = [x for x in cells if adjacent(x, b) and adjacent(x, c)]
                triples.append((n, prev[2], m.start(), a, b, c, sorted(centers)))
            start, prev = m.end(), (m[1].lower(), tags, m.start())
    print("两个端点及可能的共同起点", triples)
    return triples


def retrieve(pages, cuts, fixed, change):
    keep = set(fixed) | set(change)
    pat = [v for a in fixed for v in (a, *change)]
    proj, rows = [], []
    for n, p in pages.items():
        words = [(m[0].lower(), n, m.start()) for m in WORD.finditer(p)
                 if m[0].lower() in keep]
        proj.extend(words)
        last = 0
        for m in RESULT.finditer(p):
            seq = [w for w, _, pos in words if last <= pos < m.start()]
            label = next((w for w in reversed(seq) if w in fixed), None)
            par = sum(k <= m.start() for k in cuts[n])
            rows.append((n, m.start(), m[1].lower(), label, par))
            last = m.end()
    exact = [row[1:] for i, row in enumerate(proj)
             if [x[0] for x in proj[i:i+len(pat)]] == pat]
    wins = []
    for i in range(len(rows)-len(fixed)+1):
        group = rows[i:i+len(fixed)]
        if len({(x[0], x[2]) for x in group}) == 1 and {x[3] for x in group} == set(fixed):
            wins.append((group[0][0], tuple(x[1] for x in group),
                         len({x[4] for x in group}) == 1))
    print("顺序", pat, "投影长度", len(proj), "起点", exact)
    print("条件各一次，最后一列为同段", wins)
    return len(proj), exact, wins


def propose(path):
    with fitz.open(checked(path, 1)) as doc:
        pages, terms, cuts = read(doc)
    print("减式", terms)
    rects = rectangle(pages)
    print("全文矩形", [(n, pos, sorted(cells)) for n, pos, cells in rects])
    triples = [t for _, _, cells in rects for t in check_rectangle(pages, cells)]
    results = []
    for (_, x, y), group in groupby(terms, lambda t: (t[0], t[2], t[3])):
        fixed = tuple(t[1] for t in group)
        if len(fixed) >= 2:
            results.append(retrieve(pages, cuts, fixed, (x, y)))
    print("统计量标签", Counter(m[1].lower() for p in pages.values() for m in RESULT.finditer(p)))
    return terms, rects, triples, results


def check_source(path):
    src = [""] + checked(path, 0).read_text(encoding="utf8").splitlines()
    assert src[1699].lstrip().startswith("#diff_diff_SO_GN")
    assert src[1705].lstrip().startswith("# diff_diff_SO_GN")
    selection = re.findall(r"\b\w+\b", " ".join(src[1702:1705]))
    assert "c(10, 11, 12)" in src[1772] and "sexit(" in src[1772]
    ops, rt = contrasts(src, 1830, 1838, 1907)
    print("4b 两次选列", selection[6:9], rt)
    for j, letter in enumerate("GNB"):
        assert selection[j+6] == "diff_SO_dprm_" + letter
        assert src[1696+j].strip().startswith(selection[j+6] + " =")
        assert rt[j] == "diff_SO_" + letter + "_RT_M"
        level = ["Good", "Neutral", "Bad"][j]
        assert f"dprime_Self_{level} - dprime_Other_{level}" in src[1696+j]
        assert ops[rt[j]] == (f"M_Self_{level}", f"M_Other_{level}")
    assert all("!str_detect(term_diff, '_B')" in src[i] for i in (1750, 1885))
    assert "M_Self_Good - M_Self_Neutral" in src[981]
    assert "M_Self_Good - M_Other_Good" in src[985]
    print("已核对两处图中排除、注释和两条共用第一项的表达式")


def check_orders():
    valid = ["".join(q) for q in permutations("abcd") if {q[0], q[3]} == {"a", "d"}]
    print("保住最终各项系数的四种次序", valid)
    assert valid == ["abcd", "acbd", "dbca", "dcba"]
    assert [q for q in valid if q[0] == "a"] == ["abcd", "acbd"]
    assert [q for q in valid if q[0] in "ab" and q[1] in "ab"] == ["abcd"]
    partition = lambda q: {frozenset(q[:2]), frozenset(q[2:])}
    assert [q for q in valid if partition(q) == partition("abcd")] == ["abcd", "dcba"]


def check_proposal(terms, rects, triples, results):
    # 以下为复核预期，不送给上面的定位函数。
    assert len(terms) == 7 and [x[0] for x in rects] == [8]
    assert triples == [(21, 322, 472, ("good", "self"), ("neutral", "self"),
                        ("good", "other"), [("good", "self"), ("neutral", "other")])]
    assert len(results) == 3 and results[0] == results[1]
    assert results[0] == (496, [(22, 195), (22, 1173)],
                          [(19, (1535, 2050), False), (21, (322, 472), True),
                           (23, (1213, 1469), True), (23, (1469, 1706), True)])
    assert results[2] == (543, [],
                          [(23, (457, 692, 874), True), (23, (692, 874, 1213), False),
                           (23, (874, 1213, 1469), False), (23, (1213, 1469, 1706), True)])


if __name__ == "__main__":
    if not __debug__ or len(argv) not in (2, 3):
        raise SystemExit("请启用断言，输入成稿 PDF 路径，可再给 Rmd 路径。")
    check_proposal(*propose(Path(argv[1])))
    check_orders()
    if len(argv) == 3:
        check_source(Path(argv[2]))
