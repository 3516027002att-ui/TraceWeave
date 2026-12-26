"""先从 PDF 找跨页续接和同名对照。可另给方法和主稿静态核对。
python -B -X utf8 check_prediction_seams.py 成稿.pdf tokenizer.json [方法.rmd 主稿.rmd]
开发材料。只验证可见写法、范围及窄规则，不运行作者代码。
"""

from collections import Counter, defaultdict
from hashlib import sha256
from itertools import pairwise
from pathlib import Path
import re
from statistics import median
from sys import argv

import fitz
from check_hu import checked
from check_prediction_bridge import METHOD, pages, token_span


CAPTION = re.compile(r"^(?:Table|Figure)\s+\d+\b", re.I)
REPORT = re.compile(
    r"\bFor the ([^,.;]{1,65}), we (?:also )?found an? ([a-z-]+)\b", re.I
)
ITEM = re.compile(r"\b([a-z]+-[a-z]+) differences\b", re.I)
NUM = re.compile(r"mediandiff\s*=\s*(-?\d+(?:\.\d+)?)\b", re.I)
END = re.compile(r"\bFurther analyses\b|\bFor the [^,.;]+,\s+we\b", re.I)


def layout(pdf, ps):
    hdr, n = Counter(" ".join(s.split()[:4]) for s in ps.values()).most_common(1)[0]
    assert n > len(ps) / 2
    body = {i: s.removeprefix(hdr + " ") for i, s in ps.items()}
    width, caption = {}, set()
    with fitz.open(pdf) as doc:
        for i, pg in enumerate(doc, 1):
            lines = [
                s.strip()
                for s in pg.get_text().splitlines()
                if s.strip() and not s.strip().isdigit()
            ][1:]
            width[i] = median([len(s) for s in lines]) if lines else 0
            if any(CAPTION.match(s) for s in lines):
                caption.add(i)
    short = {i for i, w in width.items() if w < median(width.values()) / 2}
    print(
        "页眉、页数、中位行长、短行页、行首图表题",
        hdr,
        n,
        median(width.values()),
        sorted(short),
        sorted(caption),
    )
    return body, short, caption


def seams(body, floats, *, allow_formula=True):
    seq = [i for i in body if i not in floats]
    for i, j in zip(seq, seq[1:]):
        a, b = body[i], body[j]
        if not a or not b or a[-1] in ".?!":
            continue
        if b[0].islower() or (allow_formula and a.endswith("=") and b[0] == "["):
            yield i, j


def segments(body, links):
    """保留每个可见字符的页内地址。拼接空格没有原始地址。"""
    starts = {j for _, j in links}
    nxt = dict(links)
    for i in body:
        if i in starts:
            continue
        data, index = [], []
        while True:
            if data:
                data.append(" ")
                index.append(None)
            data.append(body[i])
            index.extend((i, u) for u in range(len(body[i])))
            if i not in nxt:
                break
            i = nxt[i]
        yield "".join(data), index


def report_blocks(body, links):
    out = defaultdict(list)
    for text, index in segments(body, links):
        for m in REPORT.finditer(text):
            cut = END.search(text, m.end())
            stop = cut.start() if cut else len(text)
            items = list(ITEM.finditer(text, m.end(), stop))
            records = []
            for q, item in enumerate(items):
                end = items[q + 1].start() if q + 1 < len(items) else stop
                numbers = list(NUM.finditer(text, item.end(), end))
                if len(numbers) != 1:
                    continue
                val = numbers[0]
                records.append(
                    (item[1], val[1], index[item.start()], index[val.start(1)])
                )
            out[m[2]].append((m[1], index[m.start()], records))
    return out


def compare_scopes(body, links):
    """必须有同段报告、前一项及指示词。只读显式比较。缺项时不猜。"""
    out = []
    for text, index in segments(body, links):
        for m in REPORT.finditer(text):
            cut = END.search(text, m.end())
            stop = cut.start() if cut else len(text)
            items = list(ITEM.finditer(text, m.end(), stop))
            for left, right in pairwise(items):
                gap = text[left.end() : right.start()]
                cue = re.search(
                    r"\bthis pattern was (much|somewhat) (weaker|stronger) for $",
                    gap,
                    re.I,
                )
                if cue and len(list(NUM.finditer(gap))) == 1:
                    out.append((m[1], left[1], right[1], cue[1], cue[2]))
    return out


def long_stream(body, insert):
    return list(pairwise(i for i in body if i not in insert))


def check_proposals(pdf, ps, tk):
    body, short, caption = layout(pdf, ps)
    insert = short & caption
    assert insert == {11, 18, 20, 24}
    links = list(seams(body, insert))
    print("续接候选", links)
    assert [r for r in links if r[1] - r[0] > 1] == [(10, 12), (19, 21), (23, 25)]
    assert set(links) - set(seams(body, insert, allow_formula=False)) == {(16, 17)}
    assert (15, 16) not in links
    assert (19, 21) not in set(seams(body, set()))
    assert (13, 14) not in set(seams(body, short)) and (13, 14) in links
    assert (17, 19) not in links
    raw = report_blocks(body, [])
    fixed = report_blocks(body, links)
    assert set(fixed) == {"similar", "interaction"}
    ((h, found),) = [(k, v) for k, v in fixed.items() if len(v) > 1]
    assert h == "interaction"
    assert [len(v) for _, _, v in raw[h]] == [2, 1]
    coord = []
    for name, pos, items in found:

        def where(mark, label):
            page, i = mark
            s = ps[page]
            start = i + len(s) - len(body[page])
            assert s[start:].startswith(label)
            return page, token_span(tk, s, start, start + len(label))

        print("报告范围", name, where(pos, "For the " + name + ","))
        for key, value, km, vm in items:
            row = key, value, where(km, key + " differences"), where(vm, value)
            coord.append(row)
            print(row)
    assert coord == [
        ("good-neutral", "0.48", (19, (156, 159)), (19, (185, 189))),
        ("bad-neutral", "0.0087", (19, (245, 248)), (19, (254, 260))),
        ("good-neutral", "-148", (19, (481, 484)), (19, (502, 506))),
        ("bad-neutral", "-47", (21, (12, 15)), (21, (20, 23))),
    ]
    for n, phrase, span in (
        (19, "However, this", (556, 559)),
        (21, "pattern was much weaker", (7, 11)),
        (21, "These results suggested", (391, 394)),
        (21, "not solely", (402, 404)),
        (21, "self-relevance modulated", (415, 420)),
        (21, "only when", (432, 434)),
    ):
        assert ps[n].count(phrase) == 1
        a = ps[n].index(phrase)
        assert token_span(tk, ps[n], a, a + len(phrase)) == span

    # 分清语义变化与投递失败。仍用同一规则读局部诊断，不重设页号筛选。
    end = "However, this"
    top = "pattern was much weaker"

    def edited(replacements):
        t = dict(body)
        for i, a, b in replacements:
            assert t[i].count(a) == 1
            t[i] = t[i].replace(a, b)
        return report_blocks(t, list(seams(t, insert)))[h]

    def read(blocks):
        return [(k, [(x, y) for x, y, *_ in rows]) for k, _, rows in blocks]

    moved = edited([(19, ". " + end, "."), (21, top, end + " " + top)])
    assert [len(v) for _, _, v in moved] == [2, 1]
    carried = edited([(19, end, end + " pattern"), (21, top, "was much weaker")])
    assert read(carried) == read(found)
    duplicated = edited([(21, "mediandiff= -47,", "mediandiff= 0.0087,")])
    assert read(duplicated)[1][1][1] == read(duplicated)[0][1][1]
    assert duplicated[1][2][1][2] != duplicated[0][2][1][2]
    reverse = edited([(21, top, "pattern was much stronger")])
    assert read(reverse) == read(found)
    print("同句改分页会丢一项。保留同数两处。弱换强后四项未变，提议尚未读出比较方向。")
    flat = long_stream(body, set())
    flow = long_stream(body, insert)
    truth = [("RTs of matched trials", "good-neutral", "bad-neutral", "much", "weaker")]
    # 直接连所有页，不分出图也能得到相同的四项数字。
    assert read(report_blocks(body, flat)[h]) == read(found)
    assert compare_scopes(body, flat) == []
    assert compare_scopes(body, links) == compare_scopes(body, flow) == truth
    # 只在原句内不同空白处挪动分页。正文字符流不动，号码重新对应。
    start = body[19].index("For the RTs of matched trials")
    stop = body[21].index(" Further analyses")
    article = body[19][start:] + " " + body[21][:stop]
    ok = all_cuts = 0
    for space in re.finditer(" ", article):
        a, b = space.span()
        t = {
            **body,
            19: body[19][:start] + article[:a],
            21: article[b:] + body[21][stop:],
        }
        assert t[19] + " " + t[21] == body[19] + " " + body[21]
        all_cuts += 1
        ok += compare_scopes(t, list(seams(t, insert))) == truth
        assert compare_scopes(t, flow) == truth
    print(
        "已固定图文分工，分页位置、只接未完句的命中、串正文的命中",
        all_cuts,
        ok,
        all_cuts,
    )
    assert 0 < ok < all_cuts
    for before, after, k in (("much", "somewhat", 3), ("weaker", "stronger", 4)):
        t = {**body, 21: body[21].replace(before, after)}
        rec = compare_scopes(t, flow)
        expected = list(truth[0])
        expected[k] = after
        assert rec == [tuple(expected)]
        assert read(report_blocks(t, flow)[h]) == read(found)
    # 换语序及作用域的两个反例。即使把字面流读通，仍会漏掉或指错。
    paraphrase = body[21].replace(
        "pattern was much weaker for bad-neutral differences",
        "pattern was considerably weaker for bad-neutral differences",
    )
    assert not compare_scopes({**body, 21: paraphrase}, flow)
    note = body[19].replace("However, this", "We now turn to accuracy. However, this")
    assert compare_scopes({**body, 19: note}, flow) == truth
    print("换程度副词漏掉。另起指标仍照接。二者都是窄规则失手。")
    return body


def check_source(body, method, src):
    assert sha256(method.read_bytes()).hexdigest() == METHOD
    met = [""] + method.read_text(encoding="utf8").splitlines()
    lines = [""] + checked(src, 0).read_text(encoding="utf8").splitlines()
    for a, b, line, L, R in (
        (10, 12, met[33], "combine data from different", "experiments."),
        (
            19,
            21,
            lines[1104],
            "However, this",
            "pattern was much weaker for bad-neutral differences",
        ),
        (
            23,
            25,
            lines[1942].replace("*d*’", "d’"),
            "response times and d’",
            "scores for the shape-label",
        ),
    ):
        assert body[a].endswith(L) and body[b].startswith(R)
        assert L + " " + R in line
    assert body[16].endswith("95% HDI =") and body[17].startswith("[2.24 2.72]")
    assert "95% HDI = [`r ll_d_m1_good` `r ul_d_m1_good`]" in lines[422]
    assert lines[877].startswith("For the *d* prime,")
    assert lines[1104].startswith("For the RTs of matched trials,")
    for i, a, b in ((877, "0.48", "0.0087"), (1104, "-148", "-47")):
        start = lines[i].split("Further analyses")[0]
        assert re.findall(r"([a-z]+-neutral) differences", start) == [
            "good-neutral",
            "bad-neutral",
        ]
        assert re.findall(r"median_\{diff\}\$ = (-?[\d.]+),", start) == [a, b]
    assert lines[1106].startswith("These results suggested")
    print(
        "同版方法 33、主稿 422、877、1104、1106、1942。422 只核到插值字段，未核数值生成。"
    )


def run(pdf, path, *sources):
    from tokenizers import Tokenizer

    tk = Tokenizer.from_file(str(checked(path, 2)))
    ps = pages(pdf)
    body = check_proposals(pdf, ps, tk)
    if sources:
        check_source(body, *sources)


if __name__ == "__main__":
    if not __debug__ or len(argv) not in (3, 5):
        raise SystemExit(__doc__)
    run(*map(Path, argv[1:]))
