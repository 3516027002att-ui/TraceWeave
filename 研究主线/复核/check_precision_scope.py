"""两处跨段照应与印刷区间。一次开发核算，不做自动判义。
python -B -X utf8 check_precision_scope.py [--bmj FILE] [--zh FILE] [--tokenizer FILE]
默认从临时目录读已核 BioC 文档。仅可选的原词检查使用分词器，不读模型。
"""
from argparse import ArgumentParser
from collections import defaultdict
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
import re
from tempfile import gettempdir
from typing import NamedTuple
import xml.etree.ElementTree as ET

SHA = "7b2d271ad0a9fcd4c2ef7e3c77b9d7bf3b55d66c073bc03999cb4d1be59b416c"


def stem(word):
    return re.sub(r"(?<=.{4})(?:ed|s)$", "", word)


def propose(paragraphs):
    """仅给段落号和正文。未给表、目标词、数字、先行段或正确解释。"""
    hits = defaultdict(list)
    for i, text in paragraphs.items():
        for j, sentence in enumerate(re.split(r"(?<=[.?!])\s+", text)):
            words = re.findall("[a-z]+", sentence.lower())
            if not set(words) & {"this", "that", "these", "those"}:
                continue
            roots = {stem(w) for w in words if len(stem(w)) >= 5}
            for w in words:
                if len(w) >= 6 and w.endswith(("ed", "s")):
                    hits[stem(w)].append((i, j, w, roots))
    for v, items in hits.items():
        for a, b in combinations(items, 2):
            shared = sorted(a[3] & b[3])
            if a[0] != b[0] and {a[2], b[2]} == {v + "s", v + "ed"} and len(shared) >= 2:
                yield a[:3], b[:3], shared


class Cell(NamedTuple):
    # 整数以 0.01 为单位
    point: int
    lo: int
    hi: int

    @property
    def width(self):
        return self.hi - self.lo


def parse_cell(s):
    number = r"(-?\d+\.\d\d)"
    m = re.fullmatch(rf"{number} \({number} to {number}\)", s.replace("−", "-"))
    if not m:
        raise ValueError(s)
    c = Cell(*(int(x.replace(".", "")) for x in m.groups()))
    assert c.lo <= c.point <= c.hi
    return c


class Row(NamedTuple):
    table: str
    source: str
    outcome: str
    a: Cell
    b: Cell
    diff: Cell
    rr: Cell

    @property
    def key(self):
        return f"{self.table}{self.source}-{self.outcome}"


def parse_rows(passages):
    for p in passages:
        meta = p["infons"]
        if meta["type"] != "table" or meta["id"] not in {"tbl2", "tbl3"}:
            continue
        rows = [["".join(c.itertext()).strip() for c in tr]
                for tr in ET.fromstring(meta["xml"]).findall(".//tr")]
        assert [h for h in rows[1] if h][-4:] == ["B−A", "A v control", "B v control", "B v A"]
        source = None
        for row in rows[2:]:
            if len(row) == 1:
                source = {"End point": "H", "Logbook": "L"}[row[0].split(" cohort")[0]]
            elif row[0] != "No in group":
                assert source and len(row) == 12 and row[4] == row[8] == ""
                name = row[0].removeprefix("Total ")
                yield Row(meta["id"][-1], source, name, *(parse_cell(row[z]) for z in (2, 3, 7, 11)))


def gap(h):
    return min(h.a.hi, h.b.hi) - max(h.a.lo, h.b.lo)


def check_rows(rows):
    hhs = [x for x in rows if x.source == "H"]
    logs = [x for x in rows if x.source == "L"]
    assert (len(hhs), len(logs)) == (8, 4)
    all_pairs = list(product(hhs, logs))
    # 逐个判定是否经得住各个印刷端点独立移动半个末位。
    assert min(abs(gap(h)) for h in hhs) > 1
    assert min(abs(x.rr.lo - 100) for x in rows) > F(1, 2)
    pairs = all_pairs
    counts = [len(pairs)]
    filters = [
        ("调查两区间重叠", lambda h, log: gap(h) > 0),
        ("调查相对风险下界过一", lambda h, log: h.rr.lo > 100),
        ("登记簿相对风险下界过一", lambda h, log: log.rr.lo > 100),
        ("登记簿相对风险区间原刻度变窄", lambda h, log: h.rr.width > log.rr.width),
        ("表号相同", lambda h, log: h.table == log.table),
        ("结局相同", lambda h, log: h.outcome == log.outcome),
        ("登记簿相对风险区间在调查区间内部",
         lambda h, log: h.rr.lo < log.rr.lo and log.rr.hi < h.rr.hi),
    ]
    for i, (what, rule) in enumerate(filters):
        if i == 3:
            print("宽差逐对", [(h.key, log.key, h.rr.width - log.rr.width) for h, log in pairs])
            fragile = [(h, log) for h, log in pairs if abs(h.rr.width - log.rr.width) <= 2]
            [(x, y)] = fragile
            assert (x.table, y.table, x.rr.width, y.rr.width) == ("2", "3", 28, 28)
            assert x.outcome == y.outcome == "No of immunisations"
            assert sum(h.rr.width - log.rr.width > 2 for h, log in pairs) == 5
            assert sum(h.rr.width - log.rr.width > -2 for h, log in pairs) == 6
            print("舍入未决", x.key, y.key, "同表要求排除这一对")
        if i == 6:
            assert all(abs(h.rr.lo - log.rr.lo) > 1 and abs(h.rr.hi - log.rr.hi) > 1
                       for h, log in pairs)
        pairs = [(h, log) for h, log in pairs if rule(h, log)]
        counts.append(len(pairs))
        print(what, len(pairs), [(h.key, log.key) for h, log in pairs] if len(pairs) <= 5 else "")
    assert counts == [32, 28, 8, 8, 5, 3, 2, 1]
    [(h, log)] = pairs
    assert (h.table, h.outcome) == ("3", "Completely immunised")
    equal = [(x, y) for x, y in all_pairs if x.rr.point == y.rr.point]
    assert equal == pairs
    print("印刷点相等", len(equal), h.rr, log.rr)
    assert h.rr == Cell(191, 106, 277) and log.rr == Cell(191, 136, 245)
    assert (h.diff, log.diff) == (Cell(11, 5, 18), Cell(30, 15, 45))
    assert log.diff.width - h.diff.width > 2
    # log 区间宽度排序等同于端点比的排序，取两边最不利的舍入值。
    lowest = F(2 * h.diff.hi - 1, 2 * h.diff.lo + 1)
    highest = F(2 * log.diff.hi + 1, 2 * log.diff.lo - 1)
    assert lowest > highest
    print("差值原宽", h.diff.width, log.diff.width, "最不利端点比", lowest, highest)
    # 字面结局与地理范围已足以在这张候选表中定位。保留这一廉价对照。
    direct = [(x, y) for x, y in all_pairs if x.table == y.table == "3"
              and x.outcome == y.outcome == "Completely immunised"]
    assert direct == pairs
    for x, y in all_pairs:
        if x.table == y.table and x.outcome == y.outcome:
            print("同表同结局", x.key, y.key, x.rr, y.rr)
            assert min(x.rr.point, y.rr.point) > 100
            if x.table == "2":
                assert abs(x.rr.point - y.rr.point) > 1
    assert not (F(105, 10) <= F(3600, 265) <= F(115, 10))
    print("36/265 对应百分数", F(3600, 265))


def anchors(ps, zh, tok):
    if zh:
        from check_huwen_gaps import anthology
        chinese, _ = anthology(zh)
        clauses = [(i, s[m.start():m.start()+10]) for i, s in enumerate(chinese)
                   for m in re.finditer("不曾", s)]
        print("不曾及右邻", clauses)
        assert [i for i, _ in clauses] == [51, 62, 66, 75, 75, 85, 89, 91]
    if not tok:
        return
    from check_hu import checked
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(checked(tok, 2)))

    def locate(xs, items):
        for i, group in items.items():
            offsets = tokenizer.encode(xs[i], add_special_tokens=False).offsets
            for query, left, right in group:
                ranges = []
                for m in re.finditer(re.escape(query), xs[i]):
                    a, b = m.span()
                    indices = [k for k, (u, v) in enumerate(offsets) if a < v and u < b]
                    ranges.append((a, b, indices[0], indices[-1]+1))
                assert any(r[2:] == (left, right) for r in ranges), (query, ranges)
                print(i, query, ranges)

    locate(ps, {
        26: [("from any village", 197, 200)],
        32: [("at least one immunisation in the camp", 103, 111)],
        63: [("confirms", 6, 7), ("these results", 7, 9), ("in the camps", 19, 22)],
        65: [("These confidence intervals overlap", 82, 86), ("relative risk", 89, 91),
             ("greater than one", 93, 96), ("completely immunised", 102, 105),
             ("neighbouring", 107, 108)],
        71: [("This analysis", 0, 2), ("confirmed", 3, 4), ("in the logbook data", 4, 9),
             ("more precise", 13, 15), ("at least one", 39, 42), ("completely immunised", 58, 61)],
    })
    if zh:
        locate(chinese, {
            51: [("歸於失敗了", 410, 414), ("Noeyes", 416, 418), ("不曾參加他們的實驗生活", 472, 477)],
            89: [("不曾試驗過的", 150, 153), ("功用還不能決定", 198, 202)],
            91: [("不曾實行的主義", 127, 131), ("表面上沒有效果可說", 133, 138),
                 ("其實也有了許多效果", 139, 143)],
            94: [("本來是作什麼用的", 68, 73), ("究竟能不能作什麼用的", 84, 89)],
        })


def main():
    ap = ArgumentParser()
    ap.add_argument("--bmj", type=Path,
                    default=Path(gettempdir()) / "openo1_bmj_c2220_pmc2871989_20261219.json")
    ap.add_argument("--zh", type=Path)
    ap.add_argument("--tokenizer", type=Path)
    args = ap.parse_args()
    data = args.bmj.read_bytes()
    if sha256(data).hexdigest() != SHA:
        raise ValueError("请核对 BioC 版本")
    passages = json.loads(data)[0]["documents"][0]["passages"]
    ps = {i: p["text"] for i, p in enumerate(passages) if p["infons"]["type"] == "paragraph"}
    proposals = list(propose(ps))
    print("全文字面提议", proposals)
    assert {(a[0], b[0]) for a, b, _ in proposals} == {(31, 32), (63, 71), (77, 79)}
    assert len(proposals) == 3
    # 以下回查已看过的段落与表格。不得当作盲评。
    assert "36/265 children (11%" in ps[65]
    assert "relative risk" in ps[65] and "more precise" in ps[71]
    check_rows(list(parse_rows(passages)))
    anchors(ps, args.zh, args.tokenizer)


if __name__ == "__main__":
    main()
