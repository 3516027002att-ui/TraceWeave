"""同一篇文章的版本线索、并列角色与指向。开发性复核，不读取模型权重。
python -B -X utf8 check_latter_pairs.py 成稿.pdf tokenizer.json
"""

from collections import defaultdict
from itertools import combinations
from pathlib import Path
import re
from sys import argv

from check_hu import checked
from check_hu_uses import TERM
from check_latter_text import ORD, pages, propose
from check_named_effect import token_span, tokens

SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
TEST = re.compile(r"\b(?:to test|test whether|examine whether)\b", re.I)


def words(s):
    return tuple(TERM.findall(s.lower()))


def extrema(seq):
    first, last = {}, {}
    for i, v in enumerate(seq):
        first.setdefault(v, i)
        last[v] = i
    return first, last


def pairs(seq, *, strict=False):
    """有一对可以这样取，或所有出现都只能这样取。"""
    first, last = extrema(seq)
    if strict:
        return {(x, y) for x in first for y in last if last[x] < first[y]}
    return {(x, y) for x in first for y in last if first[x] < last[y]}


def flipped(a, b):
    return pairs(a, strict=True) & {(y, x) for x, y in pairs(b, strict=True)}


def reversed_blocks(prefix, blocks, suffix):
    """各块次序颠倒，块内不动。只交出严格反向的词对，无需生成第二份文稿。"""
    fixed = set(prefix) | set(suffix)
    first, last = {}, {}
    for j, block in enumerate(blocks):
        for x in block:
            if x not in fixed:
                first.setdefault(x, j)
                last[x] = j
    ends = defaultdict(set)
    for x, j in last.items():
        ends[j].add(x)
    early = set()
    out = set()
    for j, block in enumerate(blocks):
        for y in set(block):
            if first.get(y) == j:
                out.update((x, y) for x in early)
        early.update(ends[j])
    return out


def previous(s):
    """只从顺序词回取上一句。小数、缩写、跨页断句均未处理。"""
    for m in ORD.finditer(s):
        end = s.rfind(".", 0, m.start())
        if end >= 0:
            yield s[s.rfind(".", 0, end) + 1 : end].strip(), m[1].lower()


def other_uses(ps, vocab, use_test=True):
    """每个并列只保留候选词在左右哪一侧独有。不要求方向或预给任何名词。"""
    hits = defaultdict(set)
    count = 0
    for page, text in ps.items():
        for j, s in enumerate(SPLIT.split(text)):
            if use_test and not TEST.search(s):
                continue
            count += 1
            seq = words(s)
            start, end = extrema(seq)
            for i, t in enumerate(seq):
                if t not in {"and", "or"}:
                    continue
                left = {v for v in vocab & end.keys() if end[v] < i}
                right = {v for v in vocab & start.keys() if start[v] > i}
                for x in left:
                    for y in right:
                        hits[x, y].add((page, j, i, t))
                        hits[y, x].add((page, j, i, t))
    return count, hits


def across(candidates, hits):
    return {
        xy: sorted(pages)
        for xy in sorted(candidates)
        if len(pages := {h[0] for h in hits.get(xy, ())}) >= 2
    }


def address(tk, base, swap):
    rows = {
        (p, u): tokens(tk, t.replace("the latter", "the former") if u else t)
        for p, t in enumerate((base, swap))
        for u in range(2)
    }
    a, b = rows[0, 0], rows[1, 0]
    assert {len(v) for v in rows.values()} == {76}
    d = {i for i in range(len(a)) if a[i] != b[i]}
    assert d == set(range(27, 67))
    for p in (0, 1):
        x, y = rows[p, 0], rows[p, 1]
        assert {i for i in range(len(x)) if x[i] != y[i]} == {74}
        assert x[74] not in y and y[74] not in x
        assert x[:74] + x[75:] == y[:74] + y[75:]
    assert rows[0, 0][74] == rows[1, 0][74]
    assert rows[0, 1][74] == rows[1, 1][74]
    # 只查原版。固定地址读取能否保住本版外层所指。
    bad = [rows[1, 0], rows[0, 1]]

    def sufficient(indices):
        return all(any(a[i] != row[i] for i in indices) for row in bad)

    assert not any(sufficient([i]) for i in range(len(a)))
    assert {ij for ij in combinations(range(len(a)), 2) if sufficient(ij)} == {
        (i, 74) for i in d
    }
    missing = pairs(a) - pairs(b)
    assert pairs(a) == {(a[i], a[j]) for i, j in combinations(range(len(a)), 2)}
    # 后面还要附加选择词，逐个查它前方的子序列。全段与前缀在这份材料结果相同。
    assert missing == pairs(a[:74]) - pairs(b[:74])
    assert set(a[:74]) == set(b[:74])
    clues = [(i, j) for i, j in combinations(range(74), 2) if (a[i], a[j]) in missing]
    commas = {i for i in d if tk.decode([a[i]]) == ","}
    assert commas == {42, 55}
    info = len(d), len(clues), len(missing), sum(bool(commas & set(ij)) for ij in clues)
    assert info == (40, 292, 228, 25)
    print("固定地址、无地址位置对、词号对、带逗号的位置对", info)


def three_styles(ps, tk, base, swap):
    """已知名称的核验。两处正文只交换名词短语，不把它们当作摘要同义句。"""
    family = [(base, swap)]
    a, b = "valence account", "self-binding account"
    for p in (5, 8):
        (s,) = (s for s in SPLIT.split(ps[p]) if a in s and b in s)
        assert s.count(a) == s.count(b) == 1 and s.index(a) < s.index(b)
        i, j = s.index(a), s.index(b)
        family.append((s, s[:i] + b + s[i + len(a) : j] + a + s[j + len(b) :]))
    for fn in (words, lambda t: tokens(tk, t)):
        rows = [(fn(x), fn(y)) for x, y in family]
        f = set.intersection(*(pairs(x) - pairs(y) for x, y in rows))
        rev = set.intersection(*(pairs(y) - pairs(x) for x, y in rows))
        both = set.intersection(*(flipped(x, y) for x, y in rows))
        assert both == f & {(y, x) for x, y in rev}
        if fn == words:
            assert f == both == {("valence", "self-binding")}
            assert rev == {("self-binding", "valence"), ("account", "valence")}
            print("三处整词正向、反向", sorted(f), sorted(rev))
        else:
            decoded = {(tk.decode([x]), tk.decode([y])) for x, y in both}
            assert f == both and decoded == {(" val", "-binding"), ("ence", "-binding")}
            print("三处子词双向", sorted(decoded))


def no_names(ps, tk):
    ((p, s, label), (q, second, marker)) = (
        (i, t, m) for i, para in ps.items() for t, m in previous(para)
    )
    assert (p, label, q, marker) == (2, "latter", 15, "former")
    before, inside = s.split(": ")
    left, right = inside.split(", while ")
    swapped = before + ": " + right + ", while " + left
    all_pairs = pairs(words(s), strict=True)
    swapped_pairs = flipped(words(s), words(swapped))
    assert swapped_pairs == reversed_blocks(
        words(before), [words(left), ("while",), words(right)], ()
    )
    assert sum("while" in pair for pair in swapped_pairs) == 21
    tail_pairs = pairs(words(inside), strict=True)
    n, h = other_uses(ps, set(words(s)) | set(words(second)))
    assert n == 10
    _, g = other_uses(ps, set(words(s)), False)
    for name, candidates, hits, want in [
        ("原句", all_pairs, h, (718, 44, 10)),
        ("换序", swapped_pairs, h, (131, 4, 1)),
        ("只限冒号后", tail_pairs, h, (252, 13, 1)),
        ("换序、所有并列", swapped_pairs, g, (131, 15, 8)),
    ]:
        found = across(candidates, hits)
        counts = len(candidates), len(candidates & hits.keys()), len(found)
        print(name, "候选、至少一处、至少两页", counts)
        assert counts == want
    found = across(swapped_pairs, h)
    assert found == across(tail_pairs, h) == {("valence", "self-binding"): [5, 8]}
    print("只见一页或更多", sorted(swapped_pairs & h.keys()))
    ((x, y),) = found
    for t in (x, y):
        i = s.index(t)
        print("候选", t, "局部词号", token_span(tk, s, i, i + len(t)))
    # 不提供固定切口时，逐个把可见的部分对调。这只是词序诊断，未声称每份改写都通顺。
    cuts = re.compile(
        r"(?:,\s*(?:while|rather than)\s+|,\s*|:\s*|\b(?:while|and|or|rather than)\b\s+)"
    )
    any_cut = set()
    for m in cuts.finditer(s):
        rotated = s[m.end() :] + " " + m[0] + " " + s[: m.start()]
        any_cut |= flipped(words(s), words(rotated))
    assert (len(any_cut), len(across(any_cut, h))) == (611, 9)
    inner = second.split(": ")[1]
    a, b = inner.split(" or ")
    scope = second.replace(inner, b + " or " + a)
    other_pairs = reversed_blocks(
        words(second.split(": ")[0]), [words(a), ("or",), words(b)], ()
    )
    assert other_pairs == flipped(words(second), words(scope))
    assert len(other_pairs) == 11 and sum("or" in pair for pair in other_pairs) == 6
    other = across(other_pairs, h)
    assert other == across(pairs(words(inner), strict=True), h) == {}
    # 出现在连接词和本体中的同一词也能反向，不能硬限成两侧独有词的乘积。
    assert reversed_blocks("f", ["axx", "x", "byf"], "a") == {("x", "b"), ("x", "y")}
    print("第 15 页反向换序后的跨页命中", other)
    print("第 15 页只看冒号后", across(pairs(words(inner), strict=True), h))
    return s, swapped


def run(pdf, path):
    from tokenizers import Tokenizer

    tk = Tokenizer.from_file(str(checked(path, 2)))
    ps = pages(pdf)
    s, t = no_names(ps, tk)
    (rec,) = propose(ps[2])
    base = rec.text
    assert base.startswith(s)
    other = t + base[len(s) :]
    address(tk, base, other)
    three_styles(ps, tk, base, other)


if __name__ == "__main__":
    if not __debug__ or len(argv) != 3:
        raise SystemExit(__doc__)
    run(*map(Path, argv[1:]))
