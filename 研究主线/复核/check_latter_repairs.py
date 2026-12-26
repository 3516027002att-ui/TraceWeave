"""同一摘要的四种局部写法，只核外层所指。改写为诊断构造。
python -B -X utf8 check_latter_repairs.py 成稿.pdf tokenizer.json
"""

from itertools import product
from pathlib import Path
from sys import argv

from check_hu import checked
from check_latter_text import pages, propose
from check_named_effect import tokens

A1 = (
    "the valence hypothesis suggests that a general bias towards positivity, "
    "which applies equally to the self and others, underpins the effects"
)
A2 = (
    "the valence hypothesis suggests that a general bias towards positivity, "
    "which applies equally to the self and to others, underpins the effects"
)
B1 = (
    "the self-binding account identifies self-referencing as "
    "the fundamental driver of the effects"
)
B2 = "the self-binding account suggests that self-referencing chiefly accounts for the effects"
B3 = (
    "the self-binding account suggests that self-referencing is "
    "what primarily drives the effects"
)


def minimal(items):
    return {x for x in items if not any(y < x for y in items)}


def claims(changes):
    """逐条加入，保留全部按包含极小的取证组。"""
    current = {frozenset()}
    for d in changes:
        current = minimal(
            {s for s in current if s & d}
            | {s | {i} for s in current if not s & d for i in d}
        )
    return current


def styles(rec):
    a, b = rec.items
    for k, (v, w) in enumerate(((a, b), (A1, B1), (A2, B2), (A1, B3))):
        for reverse, former in product(range(2), repeat=2):
            first, second = (w, v) if reverse else (v, w)
            t = rec.text.replace(a + rec.split + b, first + rec.split + second)
            if former:
                t = t.replace("the latter", "the former")
            # 使用句法约定核对局部外层角色。无论内层有无另一个指称候选，都不作为真值。
            (v2,) = propose(t)
            assert v2.options()[0] == rec.options()[0][:: -1 if reverse else 1]
            assert v2.index == 1 - former
            yield (k, reverse, former), t, v2.choices()[0]


def difference(a, b):
    return frozenset(i for i, (s, t) in enumerate(zip(a, b, strict=True)) if s != t)


def competing(entries, x, k):
    """给定已见写法上限，返回改变所指的差异集合。"""
    return {delta for j, delta, c in entries if j <= k and c != x}


def preserves(entries, target, n):
    """对每份相容情形，找一份给相同目标、保持原来匹配且补齐 n 的情形。"""
    return all(
        any(g == c and e <= d - n for _, e, g in entries)
        for _, d, c in entries
        if c != target
    )


def check(records, tk):
    base, label = records[0, 0, 0]
    assert {len(a) for a, _ in records.values()} == {76}
    assert tk.decode([base[42]]) == tk.decode([base[55]]) == ","
    assert tk.decode([base[30], base[31]]) == " suggests that"
    assert tk.decode([base[74]]) == " latter"
    all_entries = [
        (k, difference(base, ids), c) for (k, _, _), (ids, c) in records.items()
    ]
    full = frozenset(range(27, 67))
    m = {40, 41, 42, 43, 44, 55}
    t = {30, 31}
    keep = [set(), m, t, m | t]
    selector = frozenset([74])
    sizes = [(40, 0), (34, 0), (32, 12), (32, 0)]
    for k in range(4):
        row, target = records[k, 1, 0]
        delta = difference(base, row)
        assert delta == full - keep[k] and target != label
        entries = [r for r in all_entries if r[0] <= k]
        family = competing(entries, label, k)
        assert minimal(family) == minimal(
            {selector} | {full - s for s in keep[: k + 1]}
        )
        groups = claims(sorted(family, key=len))
        assert all(74 in s for s in groups)
        simple = {s for s in groups if len(s) == 2}
        extra = groups - simple
        assert (len(simple), len(extra)) == sizes[k]
        assert not extra or extra == {frozenset({i, j, 74}) for i, j in product(m, t)}
        used = frozenset.union(*groups)
        # 直接检验每条见证，不从组数反推所指。
        for s in groups:
            assert all(s & d for d in family)
            for i in s:
                assert any(d & s == {i} for d in family)
        for n in (m, t, m | t, {42, 55}, {27, 28, 45, 46}, {72}, {74}):
            assert preserves(entries, label, n) == used.isdisjoint(n)
        print(
            "写法数、二元组、三元组、用过的前文位置、涉及逗号的组",
            k + 1,
            len(simple),
            len(extra),
            len(used - selector),
            sum(bool(s & {42, 55}) for s in groups),
        )
    # 先由旧见证求下一份同答反例要避开的地址，再看第四份是否兑现。
    u, v = [difference(base, records[i, 1, 0][0]) for i in (1, 2)]
    required = full - (u & v)
    assert required == m | t and difference(base, records[3, 1, 0][0]) == u & v
    print("共同保住", sorted(required))
    # 固定两边谓词与断句。最容易伪装的措辞在换序后并未跟着原词角色走。
    for i in (42, 55):
        assert tk.decode([records[3, 1, 0][0][i]]) == ","
    # 去掉两个互不支配的组合见证，各自都无法让两类词同时失去资格。
    for keep_set in ({0, 1}, {0, 2}, {0, 1, 2}, {0, 1, 2, 3}):
        entries = [r for r in all_entries if r[0] in keep_set]
        assert preserves(entries, label, m | t) == (3 in keep_set)


def run(pdf, token):
    from tokenizers import Tokenizer

    tk = Tokenizer.from_file(str(checked(token, 2)))
    (rec,) = propose(pages(pdf)[2])
    records = {key: (tokens(tk, s), z) for key, s, z in styles(rec)}
    assert len(records) == 16
    check(records, tk)


if __name__ == "__main__":
    if not __debug__ or len(argv) != 3:
        raise SystemExit(__doc__)
    run(*map(Path, argv[1:]))
