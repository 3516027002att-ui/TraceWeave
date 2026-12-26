"""从开发稿中的交错用词提出角色和范围，另查 Rmd。没有运行 R 或模型。
python -B -X utf8 check_hu_swaps.py 成稿.pdf 同版.rmd 古文目录 [tokenizer.json]
材料约定见 check_hu.py 与 check_shiji_roles.py。页号从 1 起，其他位置从 0 起。
"""

from collections import defaultdict
from itertools import combinations, groupby, product, permutations
from pathlib import Path
import re
from sys import argv

import fitz

from check_hu import checked, contrasts
from check_hu_roles import read, rectangle, WORD
from check_shiji_roles import read_book
from check_wanzhang import first, clean, original


def swaps(s, cap=4):
    """s 可取汉字串或英文词元组。分别在两次出现处求左右不能再延伸的相同中段。"""
    d = defaultdict(list)
    for i in range(len(s) - 1):
        for j in d[s[i : i + 2]]:
            if not j or s[j - 1] == s[i - 1]:
                continue
            h = 2
            while i + h < len(s) and s[i + h] == s[j + h]:
                h += 1
            if h >= i - j:
                continue
            for a in range(1, min(j, cap) + 1):
                x = s[j - a : j]
                if x != s[i + h : i + h + a]:
                    continue
                for b in range(1, cap + 1):
                    y = s[i - b : i]
                    if j + h + b <= i - b and y == s[j + h : j + h + b] and x != y:
                        yield j, i, x, s[j : j + h], y
        d[s[i : i + 2]].append(i)


def books(folder):
    t = clean("".join(first.text(original(folder, "万章"))))
    assert not list(swaps(t))
    for no, expected in [
        ("001", (1760, 1771, "得其利", "而丹朱", "病")),
        ("002", (618, 1073, "下", "賦中", "上")),
    ]:
        t = clean("".join(read_book(folder, no)[0]))
        assert list(swaps(t)) == [expected]
        print(no, expected, *(t[i - 8 : i + 8] for i in expected[:2]))


def roles(pages, axes):
    data = [
        (m[0].lower(), n, m.start()) for n, p in pages.items() for m in WORD.finditer(p)
    ]
    all_swaps = sorted(swaps(tuple(w for w, _, _ in data)), key=lambda r: -len(r[3]))

    def tags(x):
        return [i for i, u in enumerate(axes) if u.intersection(x)]

    proposals = []
    for j, i, x, u, y in all_swaps:
        for a, b in product(tags(x), tags(y)):
            if a != b:
                proposals.append(((j, i, x, u, y), (a, b), (data[j][1:], data[i][1:])))
    return len(data), all_swaps, proposals


def frames(pages, axes, skip):
    by_word = {w: i for i, group in enumerate(axes) for w in group}
    coll = defaultdict(list)
    for n, p in pages.items():
        for u in re.split(r"[.,;:!?]", p):
            words = [w.lower() for w in WORD.findall(u) if w.lower() not in skip]
            ind = [i for i, t in enumerate(words) if t in by_word]
            if len(ind) < 2:
                continue
            a, b = ind[-2:]
            if by_word[words[a]] != by_word[words[b]] and a >= 3:
                coll[tuple(words[a - 3 : a])].append((words[a], words[b], n))
    return {
        k: v
        for k, v in coll.items()
        if any((p[1], p[0]) == q[:2] for p, q in combinations(v, 2))
    }


# 此项范围规则要求作者采用数字加单个字母的编号。排除单独 3 位行号。
PAIR = re.compile(r"\b([a-z]{2,})\s+(?:\d{3}\s+)?(\d+[a-z])\s+and\s+(\d+[a-z])\b", re.I)
NUMBER = re.compile(r"\b\d+[a-z]\b", re.I)


def pairs(pages):
    counts = defaultdict(list)
    for n, p in pages.items():
        for m in PAIR.finditer(p):
            counts[tuple(sorted((m[2].lower(), m[3].lower())))].append((n, m.end()))
    return {k: v for k, v in counts.items() if len(v) > 1}


def scopes(pages, key, starts, where):
    n, stop = where
    head = max((j for i, j in starts if i == n and j <= stop), default=None)
    if head is None:
        return ()
    return tuple(
        m[0].lower()
        for m in NUMBER.finditer(pages[n], head, stop)
        if m[0].lower() in key
    )


def formula_groups(pages, terms, axes):
    """按版面读出的顺序找减式，附上哪些类别固定、哪些类别变化。"""
    groups = []
    cursor = defaultdict(int)
    for (n, u, v), rows in groupby(terms, lambda t: (t[0], t[2], t[3])):
        fixed = tuple(t[1] for t in rows)
        if len(fixed) < 2:
            continue
        forms = [(f"({u}−{v}){z}", f"{u}{z}−{v}{z}", f"{z}{u}−{z}{v}") for z in fixed]
        hits = []
        for options in forms:
            pos, s = min(
                (pages[n].index(s, cursor[n]), s)
                for s in options
                if s in pages[n][cursor[n] :]
            )
            cursor[n] = pos + len(s)
            hits.append((pos, s))
        for i, j in permutations(range(len(axes)), 2):
            if {u, v} <= axes[i] and set(fixed) <= axes[j]:
                groups.append(((n, hits[0][0]), i, (u, v), fixed, hits))
    return groups


def compatible(seq1, seq2):
    """某一未知一一对应能同时成立，当且仅当两边的同类关系都保住。"""
    assert len(seq1) == len(seq2)
    return all(
        (seq1[a] == seq1[b]) == (seq2[a] == seq2[b])
        for a, b in combinations(range(len(seq1)), 2)
    )


def attach(tags, possible, other):
    for assignment in product(*(sorted(set(xs)) for xs in possible)):
        if all(x in other for x in assignment) and compatible(
            tags, [other[x] for x in assignment]
        ):
            yield assignment


def locate(path):
    with fitz.open(checked(path, 1)) as doc:
        pages, terms, _ = read(doc)
    ((_, _, cells),) = rectangle(pages)
    axes = tuple(map(set, zip(*cells)))
    count, all_swaps, proposals = roles(pages, axes)
    keys = pairs(pages)
    forms = formula_groups(pages, terms, axes)
    print("词项、互换、跨两栏", count, len(all_swaps), len(proposals))
    print("换位提议", proposals)
    print("反复结对的编号", keys)
    for key, starts in keys.items():
        nearest = {}
        for where, i, change, fixed, _ in forms:
            refs = scopes(pages, key, starts, where)
            print("减式", where, "变化和固定", change, fixed, "此前单提", refs)
            if refs:
                assert refs[-1] not in nearest
                nearest[refs[-1]] = i
        for hit, tags, where in proposals:
            prior = tuple(scopes(pages, key, starts, w) for w in where)
            possibilities = list(attach(tags, prior, nearest))
            print("中段", hit[3], "此前单提", prior, "同一字典可接", possibilities)
    return pages, axes, count, all_swaps, proposals, keys, forms


def verify(found):
    pages, axes, count, all_swaps, proposals, keys, forms = found
    assert count == 8911 and len(all_swaps) == 72 and len(proposals) == 3
    assert all_swaps[0] == (
        2236,
        2347,
        ("good", "character"),
        tuple("will facilitate the response to shapes associated with".split()),
        ("the", "self"),
    )
    assert len(all_swaps[1][3]) == 4
    assert [p[0][3] for p in proposals[1:]] == [("and", "the")] * 2
    assert [f[1] for f in forms] == [0, 0, 1]
    assert [f[0][0] for f in forms] == [15, 16, 16]
    assert tuple(keys) == (("4a", "4b"),)
    ((key, starts),) = keys.items()
    assert [n for n, _ in starts] == [9, 12, 16, 21]
    refs = [scopes(pages, key, starts, f[0]) for f in forms]
    assert refs == [(), ("4a",), ("4a", "4b")]
    other = {r[-1]: f[1] for r, f in zip(refs, forms, strict=True) if r}
    _, tags, where = proposals[0]
    early = tuple(scopes(pages, key, starts, w) for w in where)
    assert early == (("4a",), ("4a", "4b", "4a"))
    assert list(attach(tags, early, other)) == [key]
    assert list(attach(tags, [key, key], other)) == list(permutations(key))
    assert list(attach(tags, [key, key], {"4a": 0, "4b": 0})) == []
    assert not list(attach(tags, [("4a",), ("4a",)], other))
    # 所有与两次预测相合的减式对。放开范围时，两组条件分别可独立比较。
    matches = [
        (i, j)
        for i, j in permutations(range(len(forms)), 2)
        if (forms[i][1], forms[j][1]) == tags
        and all(
            s in forms[idx][2] and t in forms[idx][3]
            for idx, s, t in [(i, "good", "self"), (j, "self", "good")]
        )
    ]
    assert matches == [(0, 2), (1, 2)]
    assert {k for k in frames(pages, axes, ())} == {("test", "whether", "the")}
    skip = {"a", "an", "the"}
    fr = frames(pages, axes, skip)
    assert set(fr) == {("to", "test", "whether"), ("mere", "presence", "of")}
    print("冠词处理后", fr)
    p = pages[9]
    new = p.replace("will 188 facilitate", "will 188 not facilitate")
    assert new != p
    revised = {**pages, 9: new}
    assert frames(revised, axes, skip) == fr
    assert max(len(r[3]) for r in roles(revised, axes)[1]) < 8
    # 局部错接对照。改掉第二个标号，检查字面交换能否单独发现问题。
    cross = p.replace("In the Experiment 181 4b", "In the Experiment 181 4a")
    assert cross != p
    altered = {**pages, 9: cross}
    assert roles(altered, axes)[2] == proposals
    assert not list(
        attach(tags, [scopes(altered, key, starts, w) for w in where], other)
    )
    print("放开范围时的直接匹配", matches, "同一对应", list(attach(tags, early, other)))


def candidates(sets):
    """之前提过，且每个编号至多用一次。只对嵌套候选表使用。"""
    a = [set(), *map(set, sets)]
    assert all(x <= y for x, y in zip(a, a[1:]))
    if any(len(s) < i for i, s in enumerate(a)):
        return 0, [set() for s in sets]
    tight = 0
    out = []
    n = 1
    for i, s in enumerate(a[1:], 1):
        out.append(s - a[tight])
        n *= len(s) - i + 1
        if len(s) == i:
            tight = i
    return n, out


def small():
    from itertools import combinations_with_replacement

    for sizes in combinations_with_replacement(range(5), 3):
        a = [set(range(n)) for n in sizes]
        cases = [t for t in product(*a) if len(set(t)) == len(a)]
        assert candidates(a) == (
            len(cases),
            [{t[i] for t in cases} for i in range(len(a))],
        )


def attributions(pages, tk):
    p = pages[9]
    e = tk.encode(p, add_special_tokens=False)
    addresses = (40, 177, 274)
    worlds = {}
    for v in product("ab", repeat=3):
        s = list(p)
        for j, c in zip(addresses, v, strict=True):
            a, b = e.offsets[j]
            assert a + 1 == b and s[a] in "ab"
            s[a] = c
        q = "".join(s)
        t = tk.encode(q, add_special_tokens=False)
        assert e.offsets == t.offsets
        assert tuple(
            i for i, (x, y) in enumerate(zip(e.ids, t.ids, strict=True)) if x != y
        ) == tuple(
            j for j, c in zip(addresses, v, strict=True) if p[e.offsets[j][0]] != c
        )
        refs = [
            list(m[1] for m in re.finditer(r"\b4([ab])\b", q[51:stop]))
            for stop in (689, 1412)
        ]
        assert refs == [[v[0]], list(v)]
        count, possible = candidates(refs)
        assert count in (0, 1)
        picked = tuple(next(iter(u)) for u in possible) if count else ()
        worlds[v] = (picked, (v[0], v[1]), (v[0], v[2]))

    def family(v, i, legal):
        good = []
        for size in range(4):
            for s in combinations(range(3), size):
                if any(set(z) <= set(s) for z in good):
                    continue
                if all(
                    worlds[v][i] == worlds[u][i]
                    for u in legal
                    if all(v[j] == u[j] for j in s)
                ):
                    good.append(s)
        return [tuple(addresses[j] for j in s) for s in good]

    actual, wrong, both = map(tuple, ["aba", "aab", "abb"])
    assert worlds[actual][0] == worlds[wrong][0] == ("a", "b")
    assert worlds[wrong][1] == ("a", "a") and worlds[actual][2] == ("a", "a")
    assert family(actual, 0, worlds) == family(actual, 1, worlds) == [(40, 177)]
    assert family(actual, 2, worlds) == [(40, 274)]
    assert family(wrong, 0, worlds) == [(40, 274)]
    assert family(both, 0, worlds) == [(40, 177), (40, 274)]
    assert family(actual, 1, [u for u in worlds if u[0] != u[1]]) == [(40,), (177,)]
    print("三处编号的八份诊断", {"".join(k): v for k, v in worlds.items()})
    print(
        "原版、调号、两个 b 的排除法极小组",
        *[family(v, 0, worlds) for v in (actual, wrong, both)],
    )


def addresses(pages, path):
    from tokenizers import Tokenizer

    tk = Tokenizer.from_file(str(checked(path, 2)))
    anchors = {
        9: [
            (39, 41, "4a"),
            (151, 157, "good 180 character"),
            (157, 165, "will facilitate the response to shapes associated with"),
            (165, 167, "the self"),
            (176, 178, "4b"),
            (269, 275, "As in Experiment 4a"),
            (321, 323, "the self"),
            (323, 335, "will 188 facilitate the response to shapes associated with"),
            (335, 337, "good character"),
        ],
        16: [
            (92, 94, "4a"),
            (137, 142, "goodself−neutralself"),
            (147, 152, "goodother−neutralother"),
            (174, 176, "4b"),
            (234, 239, "goodself−goodother"),
            (240, 245, "neutralself−neutralother"),
            (251, 256, "badself−badother"),
        ],
        21: [
            (599, 601, "4a"),
            (612, 615, "task-relevant"),
            (623, 627, "task-irrelevant"),
        ],
        22: [
            (829, 831, "4b"),
            (836, 839, "task-relevant"),
            (852, 856, "task-irrelevant"),
        ],
    }
    for n, rows in anchors.items():
        ids = tk.encode(pages[n], add_special_tokens=False).ids
        for lo, hi, phrase in rows:
            assert tk.decode(ids[lo:hi]).strip() == phrase
    print("原生词位", sum(map(len, anchors.values())))
    small()
    attributions(pages, tk)


def code(path):
    src = [""] + checked(path, 0).read_text(encoding="utf8").splitlines()
    a, aa = contrasts(src, 1519, 1530, 1613)
    b, bb = contrasts(src, 1830, 1838, 1907)
    assert src[1528].strip().startswith(aa[2] + " =")
    assert a[aa[2]] == tuple(aa[:2])
    assert [a[x] for x in aa[:2]] == [
        (f"M_{s}_Good", f"M_{s}_Neutral") for s in ("Self", "Other")
    ]
    assert [b[x] for x in bb] == [
        (f"M_Self_{s}", f"M_Other_{s}") for s in ("Good", "Neutral", "Bad")
    ]
    assert all(
        src[i].strip().startswith("#") and "diff_diff_SO_GN" in src[i]
        for i in [1699, 1705]
    )
    print("同版代码", aa, bb)


if __name__ == "__main__":
    if not __debug__ or len(argv) not in (4, 5):
        raise SystemExit(__doc__)
    found = locate(Path(argv[1]))
    verify(found)
    if len(argv) == 5:
        addresses(found[0], Path(argv[4]))
    code(Path(argv[2]))
    books(Path(argv[3]))
