"""复核 MatchIt 第13页的共同漏报、事后候选及改写。保留第一批文件不动。
python -B -X utf8 check_matchit_roles.py paper.pdf tokenizer.json example.R
只读定版材料，不执行 R，不读模型。
"""

from itertools import product
from pathlib import Path
import re
from sys import argv

import check_matchit as source
from propose_crossed_roles import continuations, cross, repeated_ops

KEY = (193, 195, 200, 201)
SHAPE = ("control group", "treated units", "treatment group", "control group")


def props(parts, **kw):
    proposed = list(cross(parts, **kw))
    found = []
    for group in proposed:
        indices = tuple(q.row for q in group)
        text = tuple(parts[q.row][1][q.start : q.end] for q in group)
        found.append((indices, text))
    ends = [
        (i, parts[i][1][a0:a1], tuple(q.row for q in item))
        for _, i, (a0, a1, item) in continuations(parts, proposed, n=kw.get("n", 5))
    ]
    return found, ends


def regularity(report):
    rows = report["rows"]
    for n, count in [(2, 29), (3, 6), (4, 1), (5, 0)]:
        pairs = list(repeated_ops(rows, n))
        assert len(pairs) == count
        if n == 3:
            assert [(i, j) for i, j, _ in pairs] == [
                (17, 23),
                (24, 28),
                (17, 35),
                (23, 35),
                (24, 36),
                (28, 36),
            ]
            print(
                "同序三步及紧接的操作", [(i, j, rows[j + n]["op"]) for i, j, _ in pairs]
            )
        if n == 4:
            assert pairs[0][:2] == (23, 35)
    parts = report["prose"]["parts"]
    assert all("□" not in parts[i][1] for i in (193, 200, 201, 203, 204))
    assert not any("att.ev" in text or "s.out2" in text for _, text in parts)
    a, b = props(parts)
    assert a == [(KEY, SHAPE)] and b == [(204, "controls", (193, 201))]
    print("只看正文", a, b)
    for n in (3, 4, 5, 6, 7, 10):
        raw, ends = props(parts, n=n, history=False)
        fine, targets = props(parts, n=n)
        print("词首长度、裸候选、有前文支持、推论重提", n, len(raw), len(fine), targets)
        assert (len(raw), len(fine)) == ((6, 1) if n <= 5 else (2, 0))
        assert len(ends) == (4 if n <= 5 else 2)
        if n > 5:
            assert all(row[1][1] == "treatment indicator" for row in raw)
        else:
            assert fine == a and targets == b
    count = {n: len(props(parts, distance=n)[0]) for n in (3, 4, 5, 6, 7, 10, 25)}
    assert count == {3: 0, 4: 0, 5: 1, 6: 1, 7: 2, 10: 2, 25: 5}
    print("间隔与候选数", count)
    earlier = {i: row[1] for i, row in enumerate(parts) if i < KEY[0]}
    for u, v in [
        ("control", "units"),
        ("treatment", "group"),
        ("treated", "group"),
        ("control", "group"),
    ]:
        hits = [
            i for i, s in earlier.items() if re.search(rf"\bthe {u} {v}\b", s, re.I)
        ]
        print("支持词面", u, v, hits)
        assert hits
    for j in (52, 90, 158):
        z = [r if i != j else (r[0], "") for i, r in enumerate(parts)]
        assert len(props(z)[0]) == int(j == 52)
    return parts


def variants(parts):
    def one(j, x, y):
        assert parts[j][1].count(x) == 1
        return [
            r if i != j else (r[0], r[1].replace(x, y)) for i, r in enumerate(parts)
        ]

    for j, x, y, counts, picks in [
        (
            195,
            "the treatment indicator",
            "an indicator for treatment",
            (1, 1),
            (193, 201),
        ),
        (201, "the control group", "the control units", (0, 0), ()),
        (204, "Hence,", "For this reason,", (1, 0), ()),
        (204, "reverse", "retain", (1, 1), (193, 201)),
        (204, "reverse", "flip", (1, 1), (193, 201)),
        (204, "controls.", "controls, not the treatment group.", (1, 1), (195, 200)),
        (195, "the treated units", "the control units", (0, 0), ()),
    ]:
        q, t = props(one(j, x, y))
        print("改句", j, y, len(q), t)
        assert (len(q), len(t)) == counts and (t[0][2] if t else ()) == picks
    for text in ("Next, we check balance.", "Next, we check the overall balance."):
        z = parts[:196] + [[13, text]] * 2 + parts[196:]
        assert not props(z)[0]
        assert len(props(z, compressed=True, distance=3)[0]) == int("the" not in text)
    # 操作实参没动。改变分段、位置或可见历史只用于查提议，不能当作作者新增了研究。
    merged = (
        parts[:193]
        + [[13, " ".join(parts[j][1] for j in (193, 194, 195))]]
        + parts[196:]
    )
    # 原来误判合段会丢掉全部候选。程序改从前一页回取同一拟合组。
    assert props(merged) == (
        [((188, 193, 198, 199), SHAPE)],
        [(202, "controls", (188, 199))],
    )
    together = parts[:200] + [[13, parts[200][1] + " " + parts[201][1]]] + parts[202:]
    assert not props(together)[0]
    assert not props(parts[190:206])[0]
    print("合段、抽出第13页、插话均核实")


def read_sign(text):
    # 只核本例的明文动作，不负责推断采用者为何执行这一动作。
    m = re.fullmatch(
        r"Hence, to combine treatment effects just (reverse|flip|retain|keep) "
        r"the signs of the estimated treatment effect of controls\.",
        text,
    )
    assert m is not None
    return -1 if m[1] in ("reverse", "flip") else 1


def read_join(line):
    atom = r"([+-]?)s\.out([12])\$qi\$att\.ev"
    m = re.fullmatch(r"ate\.all<-c\(" + atom + "," + atom + r"\)", source.clean(line))
    assert m
    return tuple((int(m[k + 1]), -1 if m[k] == "-" else 1) for k in (1, 3))


def edits(page, tk, parts, commands):
    def encode(s):
        return tk.encode(s, add_special_tokens=False)

    v = encode(page)
    assert len(v.ids) == 607

    def span(i, j):
        return page[v.offsets[i][0] : v.offsets[j - 1][1]].strip()

    for a, b, t in [
        (81, 84, "control group only"),
        (248, 253, "values of the treated units"),
        (369, 373, "to the treatment group"),
        (444, 448, "for the control group"),
        (534, 535, "minus"),
        (545, 546, "Hence"),
        (548, 549, "combine"),
        (552, 553, "reverse"),
        (554, 555, "signs"),
        (561, 562, "controls"),
        (575, 577, "att.ev"),
        (578, 579, "-"),
        (581, 582, "2"),
        (585, 587, "att.ev"),
    ]:
        assert span(a, b) == t
    assert span(545, 563) == parts[204][1] and span(565, 588) == commands[31]

    def change(swaps):
        new = page
        for i, word in sorted(swaps.items(), reverse=True):
            a, b = v.offsets[i]
            new = new[:a] + word + new[b:]
        ids = encode(new).ids
        diff = {j for j, (x, y) in enumerate(zip(v.ids, ids, strict=True)) if x != y}
        assert diff == set(swaps)
        return new, [(i, v.ids[i], ids[i]) for i in sorted(diff)]

    for i, w in (
        (534, " plus"),
        (552, " retain"),
        (552, " flip"),
        (552, " keep"),
        (578, " +"),
        (581, "1"),
        (571, "2"),
        (446, " treatment"),
        (81, " treatment"),
        (251, " control"),
        (371, " control"),
    ):
        new, delta = change({i: w})
        print("原生位置、旧号、新号", w, delta)
    # 只对明文指令和实现分别询问。局部变体可以矛盾，不当作正确替代研究。
    for verb, sign, target in product(
        ("reverse", "retain", "flip"), ("-", "+"), ("2", "1")
    ):
        changed = {
            i: w
            for i, w in [(552, " " + verb), (578, " " + sign), (581, target)]
            if span(i, i + 1) != w.strip()
        }
        text, _ = change(changed)
        inst = text[text.index("Hence,") : text.index(" R> ate.all")]
        join = text.split(" R> ate.all")[1].split(" The point")[0]
        what = read_sign(inst)
        pair = read_join("ate.all" + join)
        assert (what, pair) == (
            -1 if verb != "retain" else 1,
            ((1, 1), (int(target), -1 if sign == "-" else 1)),
        )
        assert (pair == ((1, 1), (2, what))) == (
            (what == -1) == (sign == "-") and target == "2"
        )
    print("指令3种、符号2种、来源2种，12组局部明文读法，非12份合法估计")
    # 对完整支路重命名，不变更 R 求值次序或随机数流。
    orig = commands[31]
    truth = ((1, 1), (2, -1))
    assert read_join(orig) == truth
    rename = str.maketrans("12", "21")
    assert tuple((3 - j, z) for j, z in read_join(orig.translate(rename))) == truth
    assert read_join(orig.replace("s.out2", "s.out1")) == ((1, 1), (1, -1))
    # 只改两个输入的来源，保留运算符的位置。
    assert dict(read_join(orig.translate(rename))) == {1: -1, 2: 1}


def run(pdf, token, example):
    report, pages, commands, tk = source.run(pdf, token, example)
    parts = regularity(report)
    variants(parts)
    assert "Yi(1) −bYi(0)" in pages[4]
    assert "fit a model to the matched data" in pages[5]
    assert "fit a model without T" in pages[5]
    assert (
        "observed control outcome minus the imputed outcome under treatment"
        in parts[203][1]
    )
    assert (
        "the treatment group" in parts[200][1]
        and "for the control group" in parts[201][1]
    )
    edits(pages[13], tk, parts, commands)


if __name__ == "__main__":
    if not __debug__ or len(argv) != 4:
        raise SystemExit(__doc__)
    run(*map(Path, argv[1:]))
