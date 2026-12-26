"""从定版文字交出名称、所引说明及选择谓词。额外的局部改文只用于诊断。
python -B -X utf8 check_latter_binding.py 成稿.pdf tokenizer.json
"""

from pathlib import Path
import re
from sys import argv

from tokenizers import Tokenizer
from check_hu import checked
from check_latter_repairs import claims, difference, styles
from check_latter_text import pages, propose, tokens

A = "the self-binding account singles out automatic self-referencing"
B = (
    "the valence hypothesis suggests the self-binding account is unnecessary "
    "because a general positivity bias towards all can explain why some traits take priority over others in matching tasks"
)
PRED = re.compile(r"^The data (support|challenge) the (former|latter)\.$")
NAME = re.compile(r"^the ([a-z-]+) (?:hypothesis|account) (.+)$")
EDITS = {
    "p": ("positivity", "negativity"),
    "f": ("fundamental", "secondary"),
    "n": ("self-binding", "self-reference"),
}


def read(s):
    """窄句法。名称取分句主语的修饰词。正文指该假说的原词谓语。"""
    pre, sep, predicate = s.rpartition(". ")
    assert sep
    m = PRED.fullmatch(predicate)
    assert m
    items = pre.split(": ")[1].split(", while ")
    assert len(items) == 2
    j = int(m[2] == "latter")
    name = NAME.fullmatch(items[j])
    assert name
    return m[1], name[1], name[2]


def change_last(s, old, new):
    pre, sep, post = s.rpartition(old)
    assert sep
    return pre + new + post


def examples(pdf, token):
    tk = Tokenizer.from_file(str(checked(token, 2)))
    rec = next(propose(pages(pdf)[2]))
    pair = rec.split.join(rec.items)
    base = rec.text
    assert base.count(pair) == 1
    rev = base.replace(pair, rec.split.join(reversed(rec.items)))
    mention = base.replace(pair, rec.split.join([A, B]))
    assert read(base)[1] == "self-binding" and read(mention)[1] == "valence"
    assert mention.count("self-binding") == 2
    return tk, rec, (base, rev, mention)


def certificates(tk, rec, forms):
    x, _, mention = forms
    ids = tokens(tk, x)
    cases = [t for _, t, _ in styles(rec)]
    assert len(ids) == 76 and all(len(tokens(tk, s)) == 76 for s in cases)

    def at(p):
        return tk.decode([ids[p]])

    assert at(45) + at(46) == " self-binding" and at(74) == " latter"

    def minimal(items, n):
        errors = [
            difference(ids, tokens(tk, s)) for s in items if read(s)[:n] != read(x)[:n]
        ]
        return claims(sorted(errors, key=len))

    def hypotheses(items):
        return claims(
            sorted(
                (
                    difference(ids, tokens(tk, s))
                    for s in items
                    if read(s)[1] != read(x)[1]
                ),
                key=len,
            )
        )

    start = hypotheses(cases)
    assert len(start) == 32 and all(len(g) == 2 and 74 in g for g in start)
    for j, (p, v) in enumerate([(45, "memory-binding"), (46, "self-reference")]):
        s = x.replace("self-binding", v)
        assert read(s)[1] == v and read(s)[2] == read(x)[2]
        assert difference(ids, tokens(tk, s)) == {p}
        cases.append(s)
        assert hypotheses(cases) == {frozenset([74, 45] + [46] * j)}
    assert hypotheses(cases) == {frozenset([45, 46, 74])}
    cases.append(mention)
    extra = difference(ids, tokens(tk, mention))
    assert extra == set(range(27, 44)) | set(range(48, 69))
    ans = hypotheses(cases)
    assert ans == {frozenset([45, 46, 74, p]) for p in extra}
    assert (
        tokens(tk, mention)[44:48] == ids[44:48]
        and tokens(tk, mention)[69:] == ids[69:]
    )
    print(
        "仅问名称：旧组数、两次单改后、加入同位提及后、共同位置",
        len(start),
        1,
        len(ans),
        sorted(frozenset.intersection(*ans)),
    )
    alt = x.replace("support", "challenge")
    assert difference(ids, tokens(tk, alt)) == {72} and read(x)[1:] == read(alt)[1:]
    cases.append(alt)
    assert minimal(cases, 2) == {g | {72} for g in ans}
    # 两个说明各改一个词。单独拿出来核，不能当作等义改写。
    for key, site in (("p", 34), ("f", 64)):
        alt = x.replace(*EDITS[key])
        assert difference(ids, tokens(tk, alt)) == {site}
        assert (read(x)[2] != read(alt)[2]) == (key == "f")
        cases.append(alt)
    assert minimal(cases, 2) == {g | {72} for g in ans}
    print("合问态度和名称，38 组都还要 72。第二项说明更改不改变名称。")
    assert len(set(cases)) == len(cases)
    # 加一份名称和选择词都同答、同位却不再从这里取名的上下文。
    a = (
        "the valence hypothesis attributes the effect to a general positivity bias "
        "and is often contrasted with the self-binding account"
    )
    b = (
        "the self-binding account instead identifies self-referencing as "
        "the fundamental driver of the effects in matching"
    )
    z = x.replace(rec.split.join(rec.items), rec.split.join([a, b]))
    cases.append(z)
    assert len(cases) == 23 and len(set(cases)) == 23
    assert read(z)[:2] == read(x)[:2]
    change = difference(ids, tokens(tk, z))
    assert change == extra - {27, 28, 29, 51} and hypotheses(cases) == ans
    locked = frozenset([45, 46, 74])

    def effect(s):
        row = tokens(tk, s)
        assert row[44:48] == ids[44:48]
        # 从冻结地址定位，避免在反例中改到另一枚相同的词。
        loc = tk.encode(s, add_special_tokens=False).offsets
        left, right = loc[46]
        assert s[left:right] == "-binding"
        alt = s[:left] + "-reference" + s[right:]
        assert difference(row, tokens(tk, alt)) == {46}
        return tuple(
            i for i, (v, w) in enumerate(zip(read(s), read(alt), strict=True)) if v != w
        )

    assert [effect(v) for v in (x, mention, z)] == [(1,), (2,), ()]
    errors = []
    for s in cases:
        dist = difference(ids, tokens(tk, s))
        if not dist & locked:
            assert effect(s) in [(1,), (2,), ()]
            if read(s)[1] != read(x)[1] or effect(s) != effect(x):
                errors.append(dist)
    assert set(errors) == {extra, change}
    family = claims([frozenset([p]) for p in locked] + errors)
    assert family == {locked | {p} for p in change}
    assert ans - family == {locked | {p} for p in (27, 28, 29, 51)}
    print(
        "23 个版本：仍能辨认名称、还可辨认本处作用",
        len(ans),
        len(family),
        "被同答版本驳回的额外地址",
        sorted(extra - change),
    )
    return ids


def controlled(tk, forms):
    addresses = ({"p": 34, "f": 64, "n": 46}, {"p": 61, "f": 46, "n": 28}, {"n": 46})
    data = {}
    for k, s in enumerate(forms):
        for u in (0, 1):
            original = s.replace("the latter.", "the former.") if u else s
            data[k, u, "base"] = tokens(tk, original)
            assert len(data[k, u, "base"]) == 76
            if u:
                assert difference(data[k, u, "base"], data[k, 0, "base"]) == {74}
            for key, site in addresses[k].items():
                alt = change_last(original, *EDITS[key])
                row = tokens(tk, alt)
                data[k, u, key] = row
                assert difference(row, data[k, u, "base"]) == {site}
                changed = {
                    i
                    for i, (a, b) in enumerate(
                        zip(read(original), read(alt), strict=True)
                    )
                    if a != b
                }
                if k == 2:
                    want = {2} if u == 0 else set()
                else:
                    chosen = (u == k) == (key != "p")
                    want = ({1} if key == "n" else {2}) if chosen else set()
                assert changed == want
            print(
                "版、选择、名称、受影响的原文任务",
                k,
                ("latter", "former")[u],
                read(original)[1],
                {
                    key: sorted(
                        i
                        for i, (a, b) in enumerate(
                            zip(
                                read(original),
                                read(change_last(original, *EDITS[key])),
                                strict=True,
                            )
                        )
                        if a != b
                    )
                    for key in addresses[k]
                },
            )
    assert len(data) == len(set(data.values())) == 20
    return data, addresses


def run(pdf, token):
    tk, rec, forms = examples(pdf, token)
    certificates(tk, rec, forms)
    return controlled(tk, forms)


if __name__ == "__main__":
    if not __debug__ or len(argv) != 3:
        raise SystemExit(__doc__)
    run(*map(Path, argv[1:]))
