"""从成稿中的平行预测、检验目的和结果语句提议连接。开发材料，附静态核对。
python -B -X utf8 check_prediction_bridge.py 成稿.pdf tokenizer.json [方法.rmd 主稿.rmd]
"""

from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import re
from sys import argv

from check_derived_reference import METHOD
from check_hu import checked
from check_latter_pairs import SPLIT, TERM, pages
from check_latter_text import propose
from check_named_effect import token_span

PURPOSE = re.compile(r"\bto test (?:the |an? )?([a-z]+(?:-[a-z]+)*)\b", re.I)
RESULT = re.compile(
    r"\bwe (?:also )?found (?:no |the |an? )?([a-z]+(?:-[a-z]+)*)\b", re.I
)
LISTING = re.compile(
    r"\bexperiments?\s+\(?([1-9]\d?[a-z]?(?:(?:,\s+(?:and\s+)?|\s+and\s+)[1-9]\d?[a-z]?)*)\b",
    re.I,
)
SELECT = re.compile(r"\bif the (former|latter) is correct\b", re.I)
PAIR = re.compile(r": ([^:]+) or ([^:]+)\.$", re.I)
THEN = re.compile(r"\bthere (?:will|should) be (no|an?|the) ([a-z-]+)\b", re.I)


@dataclass(frozen=True, order=True)
class Mark:
    page: int
    idx: int
    start: int
    end: int
    value: str

    def span(self, ps, tk):
        assert ps[self.page][self.start : self.end].lower() == self.value
        return token_span(tk, ps[self.page], self.start, self.end)

    @property
    def sid(self):
        return self.page, self.idx


def sentences(ps):
    for n, t in ps.items():
        offset = 0
        for j, s in enumerate(SPLIT.split(t)):
            start = t.index(s, offset)
            offset = start + len(s)
            yield (n, j), (start, s)


def anchors(text, expr):
    out = defaultdict(list)
    for (n, j), (i, s) in text.items():
        for m in expr.finditer(s):
            a, b = m.span(1)
            out[m[1].lower()].append(Mark(n, j, i + a, i + b, m[1].lower()))
    return out


def scan(text, k):
    frames = defaultdict(list)
    for (n, j), (i, s) in text.items():
        assert len(s.lower()) == len(s)
        seq = list(TERM.finditer(s.lower()))
        v = tuple(m[0] for m in seq)
        for r in range(k, len(seq) - k):
            a, b = seq[r].span()
            frames[v[r - k : r], v[r + 1 : r + k + 1]].append(
                Mark(n, j, i + a, i + b, v[r])
            )
    return frames


def distinct_count(items):
    by = Counter(z.value for z in items)
    return (len(items) ** 2 - sum(x * x for x in by.values())) // 2


def contrast(text, k):
    goals = anchors(text, PURPOSE)
    reports = anchors(text, RESULT)
    frames = scan(text, k)
    total = purpose = 0
    choices = []
    for (left, right), items in frames.items():
        count = distinct_count(items)
        total += count
        h = right[0]
        if not count or h not in goals:
            continue
        purpose += count
        if h not in reports:
            continue
        for x, y in combinations(items, 2):
            if x.value != y.value:
                choices.append((h, x, y))
    return (total, purpose, len(choices)), sorted(choices)


def scope(text):
    """最近一次明写的实验编号。只在同一页继承，保留提议所靠的句号。"""
    active = {}
    current = {}
    for (n, j), (_, s) in text.items():
        candidates = [
            tuple(re.findall(r"\b[1-9]\d?[a-z]?\b", m[1].lower()))
            for m in LISTING.finditer(s)
        ]
        if candidates:
            current[n] = ((n, j), candidates[0] if len(candidates) == 1 else ())
        if n in current:
            active[n, j] = current[n]
    return active


def resolve(text, x, y):
    """先后追指可以跨若干句，找不到唯一局部前件就不接。只处理显式二分。"""
    a, b = x.sid, y.sid
    if x.page != y.page or not re.match(r"Otherwise\b", text[b][1], re.I):
        return None
    # 否则只有一个近端 if 才进入候选。这个约定没有排除插语或别的段落中另有前件。
    antecedents = [
        (x.page, j)
        for j in range(x.idx, y.idx)
        if re.search(r"\bif\b", text[x.page, j][1], re.I)
    ]
    if antecedents != [a]:
        return None
    label = SELECT.search(text[a][1])
    if not label:
        return None
    other = (x.page, x.idx - 1)
    m = PAIR.search(text.get(other, (0, ""))[1])
    if not m or any(" or " in t for t in m.groups()):
        return None
    idx = 1 + int(label[1].lower() == "latter")

    def outcome(z):
        start, s = text[z.sid]
        for m in THEN.finditer(s):
            if start + m.start(1) == z.start:
                return m[2].lower(), m[1].lower() != "no"

    left, right = outcome(x), outcome(y)
    if left is None or right is None or left[0] != right[0]:
        return None
    return (other, m[idx], left, ("not", m[idx]), right)


def main_probe(ps):
    text = dict(sentences(ps))
    keys = scope(text)
    purposes = anchors(text, PURPOSE)
    reports = anchors(text, RESULT)
    print("检验、报告词交集", sorted(purposes.keys() & reports.keys()))
    for k, expected in ((1, (5734, 26, 2)), (2, (305, 2, 1)), (3, (159, 0, 0))):
        counts, items = contrast(text, k)
        print("左右宽度、不同填词对、接检验、再接报告", k, counts)
        assert counts == expected
        if k == 1:
            for h, x, y in items:
                print(
                    "候选", h, x.sid, x.value, keys[x.sid], y.sid, y.value, keys[y.sid]
                )
            same = [
                (h, x, y)
                for h, x, y in items
                if keys[x.sid][1] and keys[x.sid][1] == keys[y.sid][1]
            ]
            assert len(same) == 1
        if k == 2:
            assert items == same
    ((h, x, y),) = same
    assert h == "interaction" and x.value == "no" and y.value == "an"
    assert x.sid == (15, 12) and y.sid == (15, 13)
    assert [m.sid for m in purposes[h]] == [(15, 14)]
    assert [m.sid for m in reports[h]] == [(19, 5), (19, 10)]
    assert keys[16, 3][1] == ("4a",)
    assert {keys[v.sid][1] for v in [x, y, *purposes[h], *reports[h]]} == {
        ("3a", "3b", "6b")
    }
    result = resolve(text, x, y)
    print("假设及其相反情形", result)
    assert result == (
        (15, 11),
        "the valence effect alone",
        ("interaction", False),
        ("not", "the valence effect alone"),
        ("interaction", True),
    )
    assert text[x.sid][1].endswith("conditions.") and text[y.sid][1].endswith(
        "conditions."
    )
    assert next(propose(ps[x.page])).text.endswith(", i.")
    # 只按范围提议，不写死所涉解释，更不把备选自动升格为已证实的机制。
    launches = [
        j
        for j, (start, group) in keys.items()
        if j == start and group == keys[x.sid][1]
    ]
    print("同名单的明写句", launches)
    assert launches == [(8, 6), (12, 4), (13, 3), (14, 3), (15, 0), (15, 10), (19, 0)]
    return h, x, y, purposes[h], reports[h]


def edits(ps):
    def test(replacements):
        para = dict(ps)
        for p, a, b in replacements:
            assert para[p].count(a) == 1
            para[p] = para[p].replace(a, b)
        tx = dict(sentences(para))
        _, pairs = contrast(tx, 2)
        keys = scope(tx)
        return [
            (h, resolve(tx, x, y), keys.get(x.sid), keys.get(y.sid))
            for h, x, y in pairs
        ]

    a = "the valence effect alone"
    b = "an interaction between the valence effect and self-relevance"
    flip = (15, a + " or " + b, b + " or " + a)
    switch = (15, "If the former", "If the latter")
    baseline = test([])
    assert test([flip, switch]) == baseline
    assert test([flip]) == test([switch]) != baseline
    assert test([flip])[0][1][1] == b
    note = (
        15,
        "Otherwise, there will",
        "This prediction concerns the same comparison. Otherwise, there will",
    )
    assert test([note]) == baseline
    assert (
        test([(15, "Otherwise, there will", "In the opposite case, there will")])[0][1]
        is None
    )
    no = (15, "there will be no interaction", "there will be an interaction")
    assert test([no]) == []
    assert (
        test([(15, "To test the interaction,", "To investigate the interaction,")])
        == []
    )
    assert (
        test([(15, "there will be no interaction", "there should be no interaction")])[
            0
        ][1]
        is None
    )
    print(
        "两处换序保持，单改一处变指。插句保持。改写连接、否定、检验、情态分别暴露漏读或错配。"
    )


def branches(ps):
    # 第二入口不读结果、检验词、固定编号或预期肯否。仅提出明写的条件，不补第二项成立。
    text = dict(sentences(ps))
    pending = {}
    records = []
    for (n, j), (start, s) in text.items():
        if re.search(r"\bif\b", s, re.I):
            pending[n] = None
            if SELECT.search(s) and (m := THEN.search(s)):
                pending[n] = Mark(
                    n, j, start + m.start(1), start + m.end(1), m[1].lower()
                )
        if re.match(r"Otherwise\b", s, re.I) and pending.get(n):
            x = pending.pop(n)
            if m := THEN.search(s):
                y = Mark(n, j, start + m.start(1), start + m.end(1), m[1].lower())
                result = resolve(text, x, y)
                if result:
                    records.append((x, y, result))
    return records


def branch_test(ps, tk):
    def read(t):
        ((x, y, r),) = branches({15: t})
        return r[1], r[2][1], r[4][1]

    t = ps[15]
    ((x, y, r),) = branches(ps)
    assert read(t) == (r[1], False, True)
    assert (x.span(ps, tk), y.span(ps, tk)) == ((371, 372), (408, 409))
    assert read(
        t.replace("there will be no interaction", "there will be an interaction")
    ) == (r[1], True, True)
    assert read(
        t.replace("there will be an interaction", "there will be no interaction")
    ) == (r[1], False, False)
    assert read(
        t.replace("there will be no interaction", "there should be no interaction")
    ) == (r[1], False, True)
    assert read(
        t.replace("To test the interaction", "To investigate the interaction")
    ) == (r[1], False, True)
    assert not branches({15: t.replace("Otherwise,", "In the opposite case,")})
    # 否定只改了前半，后面的 i.e. 仍写 similar pattern。冲突不可当成完整保义改写。
    assert read(
        t.replace("Otherwise,", "A separate question remains. Otherwise,")
    ) == read(t)
    print("独立按条件句读，两边同答时仍保留。Otherwise 换写会丢失。")


def inspect_source(method, src, ps):
    assert sha256(method.read_bytes()).hexdigest() == METHOD
    body = method.read_text(encoding="utf8").splitlines()[104]
    lines = [""] + checked(src, 0).read_text(encoding="utf8").splitlines()
    assert 'child = "general_method.rmd"' in lines[221]
    sentences15 = SPLIT.split(ps[15])
    assert body.startswith(" ".join(sentences15[10:14]))
    assert "$(good - neutral)_{self}$ vs. $(good - neutral)_{other}$" in body
    assert body.endswith(
        "We then tested the difference of difference with SEXIT approach."
    )
    assert "We then tested the difference of difference with SEXIT approach." in ps[16]
    rows = re.findall(
        r"df([0-9]+[a-z])\.v_meta\[selected_columns\]", " ".join(lines[679:682])
    )
    assert rows == ["3a", "3b", "6b"]
    for first, last, start, select, stop, check, report in (
        (810, 818, 806, 820, 822, 873, 877),
        (981, 989, 978, 990, 993, 1089, 1104),
    ):
        inputs = {}
        for i in range(first, last + 1):
            m = re.search(r"(\w+)\s*=\s*(\w+)\s*-\s*(\w+)", lines[i])
            assert m
            inputs[m[1]] = m[2], m[3]
        cols = re.findall(
            r"[\w.]+",
            " ".join(lines[select : stop + 1]).split("select(")[1].split(")")[0],
        )
        assert len(cols) == 13 and cols[4:] == list(inputs)
        assert cols[11] == "diff_diff_GN" and inputs[cols[11]] == (cols[4], cols[6])
        assert cols[12] == "diff_diff_BN" and inputs[cols[12]] == (cols[5], cols[7])
        for group, col in (("Self", 4), ("Other", 6)):
            for lv, index in (("Good", col), ("Bad", col + 1)):
                a, b = inputs[cols[index]]
                assert a.endswith("_" + group + "_" + lv) and b.endswith(
                    "_" + group + "_Neutral"
                )
        name = lines[start].split(" <- ")[0]
        assert re.search(r"sexit\(" + re.escape(name) + r"\[,?5:13\]\)", lines[check])
        assert not any(
            re.match(r"\s*" + re.escape(name) + r"\s*<-", z)
            for z in lines[start + 1 : check]
        )
        assert re.search(r"we (?:also )?found an interaction", lines[report])
        assert "bad-neutral" in lines[report] and "good-neutral" in lines[report]
        print("静态定义、送入调用的写法、正文", start, name, check, cols[11:], report)
    assert "not solely driven" in lines[1106]
    print("同版方法和主稿行核对完毕。没有运行脚本或验证输出数值。")


def run(pdf, path, *sources):
    from tokenizers import Tokenizer

    tk = Tokenizer.from_file(str(checked(path, 2)))
    ps = pages(pdf)
    h, x, y, goals, reports = main_probe(ps)
    spans = [(v.page, v.span(ps, tk)) for v in (x, y, *goals, *reports)]
    assert spans == [
        (15, (371, 372)),
        (15, (408, 409)),
        (15, (438, 439)),
        (19, (144, 145)),
        (19, (470, 471)),
    ]
    print("关键页内词号", spans)
    edits(ps)
    branch_test(ps, tk)
    if sources:
        inspect_source(*sources, ps)


if __name__ == "__main__":
    if not __debug__ or len(argv) not in (3, 5):
        raise SystemExit(__doc__)
    run(*map(Path, argv[1:]))
