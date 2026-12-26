"""同版开发稿的遗漏复核。只读 PDF 提议，再用可选 Rmd 和分词器核对。
python -B -X utf8 check_hu_missing.py manuscript.pdf [manuscript.rmd [tokenizer.json]]
无语义模型、统计重算或历史执行推断。所有索引针对 check_hu 的固定版本。
"""

from collections import Counter
from itertools import combinations, groupby
from pathlib import Path
import re
from sys import argv
from unicodedata import normalize

import fitz

from check_hu import checked
from check_hu_keys import reports, words, masked, frames, pdf_text
from check_hu_roles import read, rectangle
from check_hu_six import blocks
from check_hu_structure import project


def layout(doc):
    """对齐全文正则项和印刷行号，保留图和图注。"""
    raw, lines, stream = [], [], []
    for page in doc:
        owner = {}
        for x, _, _, _, text, k, *_ in page.get_text("blocks"):
            n = re.search(r"\n(\d+)\s*$", text)
            owner[k] = int(n[1]) if n and x < 62 else None
        for x, y, _, _, t, k, *_ in page.get_text("words"):
            if y > 55 and x > 65:
                t = normalize("NFKC", t)
                for w in words(t):
                    raw.append(t)
                    lines.append(owner[k])
                    stream.append(w)
    return raw, lines, stream


def pair(a, b):
    return tuple(sorted((a, b)))


def elementary(cells):
    return {
        pair(a, b)
        for a, b in combinations(cells, 2)
        if sum(i != j for i, j in zip(a, b)) == 1
    }


def segments(raw, lines, table, free, flat=False):
    cuts = {}
    for j in free:
        a = table[j][0]
        start = table[j - 1][-1] + 1 if j else 0
        gap = [i for i in range(start, a) if flat or lines[i] is not None]
        begin = max([k + 1 for k, i in enumerate(gap) if raw[i].endswith(".")] + [0])
        cuts[j] = gap[begin:]
    return cuts


def single(s, cut, basic, cells, inflect=True):
    vocab = set().union(*map(set, cells))
    cues = {}
    for i in cut:
        t = s[i]
        if inflect and t not in vocab and t.endswith("s"):
            t = t[:-1]
        if t in vocab:
            cues[i] = t
    tags = {
        tuple(s[i : i + 2])
        for i, k in zip(cut, cut[1:])
        if i + 1 == k and tuple(s[i : i + 2]) in cells
    }
    choices = {
        e
        for e in basic
        if all(c in e[0] + e[1] for c in cues.values()) and tags.issubset(e)
    }
    return choices, cues, tags


def method_pairs(terms, cells):
    """固定条件层次、两个端点，作用域尚未定。"""
    out = []
    for (n, a, b), group in groupby(terms, lambda t: (t[0], t[2], t[3])):
        fixed = tuple(t[1] for t in group)
        if len(fixed) < 2:
            continue

        def location(r, c):
            (key,) = [k for k in ((r, c), (c, r)) if k in cells]
            return key

        out.append((n, {r: pair(location(r, a), location(r, b)) for r in fixed}))
    return out


def explicit(s, cells):
    """从每个合法复合词对的间隔读出比较列表。"""
    tagged = {
        i: tuple(s[i : i + 2])
        for i in range(len(s) - 1)
        if tuple(s[i : i + 2]) in cells
    }
    shown = {
        i: pair(tagged[i], tagged[i + 3])
        for i in tagged
        if i + 3 in tagged and s[i + 2] == "vs"
    }
    return tagged, shown


def matchings(cells_seq, basic, ids=None):
    """仅核六处提及的全部不重叠配对。"""
    if ids is None:
        ids = range(len(cells_seq))
    if not ids:
        yield ()
        return
    i = ids[0]
    for j in ids[1:]:
        if pair(cells_seq[i], cells_seq[j]) in basic:
            for rest in matchings(
                cells_seq, basic, [v for v in ids if v not in (i, j)]
            ):
                yield ((i, j),) + rest


def lists(s, tagged, heads):
    """只认 between 后以 and 或相邻方式列出的复合条件。"""
    out = []
    for i in sorted(tagged):
        if i < 2 or s[i - 1] != "between" or s[i - 2] not in heads:
            continue
        pos = []
        j = i
        while j in tagged:
            pos.append(j)
            j += 2
            if j < len(s) and s[j] == "and":
                j += 1
        out.append(pos)
    return out


def nested(s, raw, cuts, cells, heads, seeds):
    """同轴二词 + 复现的中心词。用斜线和同句剩余角色提出两层比较。"""
    u, v = map(set, zip(*cells))
    groupings = []
    for i in seeds:
        end = next((j for j in range(i, len(s)) if raw[j].endswith(".")), len(s))
        forks = [
            j
            for j in range(i, end - 1)
            if "/" in raw[j] and raw[j] == raw[j + 1] and {s[j], s[j + 1]} <= u
        ]
        for j in forks:
            fixed = [k for k in range(j + 2, end) if s[k] in u]
            other = [k for k in range(j + 2, end) if s[k] in v]
            if len(fixed) != 1 or len(set(s[k] for k in other)) != 2:
                continue
            for a in (j, j + 1):
                b = fixed[0]
                op = tuple(
                    sorted(pair((s[a], r), (s[b], r)) for r in {s[k] for k in other})
                )
                groupings.append(((s[a], s[b]), op, (i, a, b, *other)))
    found = {}
    for label, cut in cuts.items():
        for p, q, r in zip(cut, cut[1:], cut[2:]):
            if s[r] in heads and {s[p], s[q]} <= u and s[p] != s[q]:
                for name, op, where in groupings:
                    if name == (s[p], s[q]):
                        found.setdefault(label, []).append((op, where, (p, q, r)))
    return groupings, found


def from_parallel(s, table, cuts, local, methods):
    """要求同一数字标签、固定条件各一次、并有一处单独取到同一比较。"""
    out = {}
    for n, family in methods:
        k = len(family)
        for j in cuts:
            run = range(j, j + k)
            if not all(i in cuts for i in run):
                continue
            if len({s[table[i][0] - 1] for i in run}) != 1:
                continue
            support = [set(local[i][1].values()) & family.keys() for i in run]
            if (
                any(len(z) != 1 for z in support)
                or set.union(*support) != family.keys()
            ):
                continue
            want = [family[next(iter(z))] for z in support]
            if all(y in local[i][0] for i, y in zip(run, want)) and any(
                len(local[i][0]) == 1 for i in run
            ):
                out[n, j] = tuple(want)
    return out


def proposals(pdf):
    with fitz.open(checked(pdf, 1)) as doc:
        pages, terms, _ = read(doc)
        raw, lines, s = layout(doc)
    assert s == words(pdf_text(pdf))
    table, solo = reports(s, masked(s))
    x = "".join("A" if r in solo else "B" for r in table)
    _, _, _, _, _, readings = project(s, table, x, frames(masked(s)))
    ((_, edges),) = readings.values()
    free = [j for j, v in enumerate(x) if v == "B" and j not in edges]
    ((_, _, cells),) = rectangle(pages)
    basic = elementary(cells)
    cuts = segments(raw, lines, table, free)
    local = {j: single(s, c, basic, cells) for j, c in cuts.items()}
    methods = method_pairs(terms, cells)
    parallels = from_parallel(s, table, cuts, local, methods)
    tagged, shown = explicit(s, cells)
    seeds = [
        i
        for i in range(len(s) - 2)
        if s[i].isalpha() and s[i] == s[i + 2] and s[i + 1] == "of"
    ]
    heads = {s[i] for i in seeds}
    groupings, links = nested(s, raw, cuts, cells, heads, seeds)
    extra = lists(s, tagged, heads)
    print("各处未接项的局部选项及依据")
    for j, (opts, where, _) in local.items():
        print(j, len(opts), where)
    print("方法段同组提议", sorted(parallels))
    print("叠用、分组、再次出现", seeds, groupings, links)
    print("非数值清单、显式 vs", extra, shown)
    return (
        pages,
        raw,
        lines,
        s,
        table,
        free,
        cells,
        basic,
        cuts,
        local,
        parallels,
        tagged,
        shown,
        seeds,
        heads,
        groupings,
        links,
        extra,
    )


def shared(s, cuts, tagged, local):
    """一次并列的局部候选，须显式保留词证。"""
    out = {}
    for j, c in cuts.items():
        if j - 1 not in cuts:
            continue
        prev = cuts[j - 1]
        p = [i for i in prev if i in tagged]
        cur = [i for i in c if i in tagged]
        if len(p) != 2 or len(cur) != 1:
            continue
        a, b = p
        u = cur[0]
        cue = [
            k for k in prev if a < k < b and s[k : k + 3] == ["as", "compared", "to"]
        ]
        if len(cue) == 1 and u - 1 in c and s[u - 1] == "and":
            back = {v for v in local[j][0] if tagged[a] in v}
            if back:
                out[j] = (back, (a, cue[0], b, u - 1, u))
    return out


def check_pdf(P):
    (
        pages,
        raw,
        lines,
        s,
        table,
        free,
        cells,
        basic,
        cuts,
        local,
        parallels,
        tagged,
        shown,
        seeds,
        heads,
        groupings,
        links,
        extra,
    ) = P
    assert len(s) == 10014 and sum(n is not None for n in lines) == 8847
    assert free == [*range(15, 24), *range(38, 44)] and len(basic) == 9
    assert [len(local[j][0]) for j in free] == [
        0,
        2,
        1,
        0,
        2,
        1,
        3,
        1,
        1,
        1,
        5,
        5,
        1,
        3,
        1,
    ]
    assert len(single(s, cuts[22], basic, cells, False)[0]) == 2
    flat = segments(raw, lines, table, free, True)
    assert [j for j in free if flat[j] != cuts[j]] == [19]
    assert cuts[19][:3] == [5461, 5462, 5734] and flat[19][0] == 5734
    assert [s[k] for k in cuts[19][:3]] == ["however", "this", "pattern"]
    assert not any(lines[5463:5734])
    assert local[19] == single(s, flat[19], basic, cells)
    assert seeds == [4246, 4259, 5209] and len(groupings) == 2
    assert sorted(links) == [15, 16, 18, 19] and all(
        len(k) == 1 for k in links.values()
    )
    assert sorted(parallels) == [
        (15, 20),
        (16, 20),
        (16, 38),
        (16, 39),
        (16, 40),
        (16, 41),
    ]
    joint = shared(s, cuts, tagged, local)
    assert list(joint) == [21] and joint[21][1] == (5767, 5771, 5774, 5796, 5797)
    assert len(joint[21][0]) == 1 and parallels[15, 20][1] not in joint[21][0]
    assert parallels[15, 20] == parallels[16, 20]
    print("同一位置的并列与方法提议", joint[21], parallels[15, 20][1])
    # 操作框架一律冻结。信号不动仅表示未读到这处区别。
    for k, v in [
        (5796, "or"),
        (5772, "opposed"),
        (6473, "indeed"),
        (5920, "also"),
        (5462, "another"),
        (5403, "scattered"),
        (5305, "effects"),
    ]:
        changed = s.copy()
        changed[k] = v
        assert {j: single(changed, c, basic, cells) for j, c in cuts.items()} == local
        assert (joint != shared(changed, cuts, tagged, local)) == (k in (5796, 5772))
        assert (links != nested(changed, raw, cuts, cells, heads, seeds)[1]) == (
            k == 5305
        )
        assert lists(changed, tagged, heads) == extra
    print("七次固定框架诊断，局部候选全同，并列候选变两次，叠用候选变一次")
    # 三项没有各自数字的比较。单改配对和按关系去重必须分开。
    (pos,) = extra
    assert pos == [5385, 5388, 5390, 5393, 5396, 5399]
    atoms = [tagged[i] for i in pos]
    choices = list(matchings(atoms, basic))

    def edges(m):
        return tuple(sorted(pair(atoms[i], atoms[j]) for i, j in m))

    forms = Counter(map(edges, choices))
    assert len(choices) == 4 and sorted(forms.values()) == [2, 2]
    assert sorted(shown) == [5674, 5679, 5684, 5689, 5714, 5719, 5724, 5729]
    assert len(set(shown.values())) == 4 and set(Counter(shown.values()).values()) == {
        2
    }
    agrees = [m for m in choices if set(edges(m)) <= set(shown.values())]
    assert len(agrees) == 2 and len(set(map(edges, agrees))) == 1
    ordered = [
        m
        for m in choices
        if all(pos[j] == pos[i] + 3 and s[pos[i] + 2] == "and" for i, j in m)
    ]
    assert len(ordered) == 1 and ordered[0] in agrees
    print(
        "六处按字位、按比较、与图注相容、按并列取",
        len(choices),
        len(forms),
        len(agrees),
        ordered,
    )
    # 以下只作版本特定的对照。四处交互与后报数字按段落、指标另行配对。
    # 保留局部、方法与并列之间的歧义，不将交集命中充作判定。
    terms = {j: r[0][0] for j, r in links.items()}
    for j, (opts, _, _) in local.items():
        if len(opts) == 1:
            (terms[j],) = opts
    contributions = {}
    for (n, start), seq in parallels.items():
        for i, e in enumerate(seq, start):
            contributions.setdefault(i, set()).add(e)
    for j in (39, 40, 42):
        (terms[j],) = contributions[j]
    (terms[21],) = joint[21][0]
    assert set(terms) == set(free)
    assert terms[21] != parallels[15, 20][1] == terms[22]
    assert terms[15] == terms[18] and terms[16] == terms[19]
    text_only = edges(ordered[0])
    numeric = {15: {17}, 16: set(), 18: {20, 22}, 19: {23}}
    assert all(
        set(terms[j])
        == {terms[i] for i in ids}
        | (
            set(text_only) & set(terms[j])
            if j in (15, 16)
            else {pair(("bad", "self"), ("neutral", "self"))}
            if j == 19
            else set()
        )
        for j, ids in numeric.items()
    )
    for ix, seq in [((15, 16), [17]), ((18, 19), [20, 21, 22, 23])]:
        all_inputs = set().union(*(terms[j] for j in ix))
        assert len(all_inputs) == 4 and all_inputs == set(shown.values())
        print(
            "正文按指标指定的组",
            ix,
            "数字、组内输入、额外项",
            seq,
            [j for j in seq if terms[j] in all_inputs],
            [j for j in seq if terms[j] not in all_inputs],
        )
    return terms, text_only, parallels[15, 20][1]


def source_check(path, P, picked):
    """指定版本按段指定读法后对照。不给自由提议器任何行号或列名。"""
    terms, text_only, alternative = picked
    s, table = P[3:5]
    src = [""] + checked(path, 0).read_text(encoding="utf-8").splitlines()
    data = blocks(src, True)

    def atom(name):
        p, val = name.split("_")[-2:]
        return val.lower(), p.lower()

    def expand(n):
        refs = {}
        for i, w, a, b in data[n]:
            if a in refs or b in refs:
                refs[w] = pair(refs[a], refs[b])
            else:
                refs[w] = pair(atom(a), atom(b))
        return list(refs.values())

    for n, ln, section, targets, idx in [
        (810, 873, 877, [15, 16, 17], [7, 8, 0]),
        (981, 1089, 1104, [18, 19, 20, 21, 22, 23], [7, 8, 0, 4, 2, 3]),
        (1690, 1772, 1776, [38, 39, 40], [6, 7, 8]),
        (1830, 1907, 1939, [41, 42, 43], [6, 7, 8]),
    ]:
        actual = expand(n)
        assert len(actual) == 9
        assert "bayestestR::sexit(" in src[ln]
        assert ("5:13" if n < 1200 else "c(10, 11, 12)") in src[ln]
        if n < 1200:
            a, b = (820, 822) if n == 810 else (990, 993)
            assert (
                "condition, \u0060.chain\u0060, \u0060.iteration\u0060, \u0060.draw\u0060"
                in src[a]
            )
            assert re.findall(r"\w+", " ".join(src[a + 1 : b + 1])) == [
                v[1] for v in data[n]
            ]
        if n == 1690:
            assert re.findall(r"\w+", " ".join(src[1702:1705])) == [
                v[1] for v in data[n]
            ]
        if n == 1830:
            assert data[n][0][1] + ":" + data[n][-1][1] in src[1841]
        nums = re.findall(
            r"(?:median|mean)_\{diff\}\$\s*=\s*(-?\d+(?:\.\d+)?)", src[section]
        )
        assert nums == [s[table[j][0]] for j in targets], nums
        assert [terms[j] for j in targets] == [actual[i] for i in idx]
        print(
            "预设段落对照，正文常量行及无序输入相容的表达式",
            section,
            {j: n + i for j, i in zip(targets, idx)},
        )
    assert set(text_only) == set(expand(810)[1:4])
    assert alternative == expand(981)[2] != expand(981)[4]
    assert expand(981)[1] == pair(("bad", "self"), ("neutral", "self"))
    print(
        "第 21 项的另一个候选对上第 983 行，原句并列候选对上第 985 行。两列都在选取范围内。"
    )


def token_check(pages, path):
    from tokenizers import Tokenizer

    enc = Tokenizer.from_file(str(checked(path, 2)))
    spans = {
        15: [(554, 557, "difference of difference")],
        19: [
            (111, 114, "differences of differences"),
            (122, 125, "good/bad"),
            (199, 202, "good-neutral differences"),
            (300, 303, "bad-neutral differences"),
            (377, 379, "Further analyses"),
            (528, 535, "centered 384 around zero"),
            (576, 579, "good-neutral differences"),
            (661, 666, "this 389"),
        ],
        20: [
            (364, 370, "Good-self vs. Neutral-self"),
            (419, 425, "Good-self vs. Neutral-self"),
        ],
        21: [
            (10, 14, "pattern was much weaker"),
            (86, 88, "Further analyses"),
            (91, 93, "good-self"),
            (96, 99, "as compared to"),
            (103, 105, "neutral-self"),
            (169, 171, "good-other"),
            (275, 276, "others"),
            (446, 449, "These results suggested"),
            (458, 459, "solely"),
        ],
        23: [(272, 273, "Neither")],
    }
    for n, items in spans.items():
        offsets = enc.encode(pages[n], add_special_tokens=False).offsets
        for i, j, w in items:
            assert pages[n][offsets[i][0] : offsets[j - 1][1]].strip() == w, (n, i, j)
    print("按页原生词号定位数", sum(map(len, spans.values())))


if __name__ == "__main__":
    if not __debug__ or len(argv) not in (2, 3, 4):
        raise SystemExit(
            "保留断言，按顺序给 PDF、可选同修订 Rmd、可选 tokenizer.json。"
        )
    bundle = proposals(Path(argv[1]))
    picked = check_pdf(bundle)
    if len(argv) >= 3:
        source_check(Path(argv[2]), bundle, picked)
    if len(argv) == 4:
        token_check(bundle[0], Path(argv[3]))
