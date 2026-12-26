"""开发用原文定位。先从字面开出回查位置，再用表格复算读者可核的比较。
python -B -X utf8 check_scope_uses.py 论文集版.pdf v7.pdf fine.pdf 合编本.html [tokenizer.json]
不读权重，不解析全部语义，不将多版当独立观测。
"""

from dataclasses import dataclass
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path
import re
import sys
from unicodedata import normalize

import fitz
from bs4 import BeautifulSoup

from check_hu import checked
from check_huwen_roles import DIGEST
from check_table3 import PDF_HASH, extract, recover
from trace_address import read

V7_HASH = "bdfaa68d8984f0dc02beaca527b76f207d99b666d31d1da728ee0728182df697"
BACK = re.compile(
    r"\b(former|latter|both cases|both of these|either of the two|neither of the two)\b",
    re.I,
)
DUAL = re.compile(r"\btwo\b[^.?!;:]{0,110}[:.]\s*first,\s*", re.I)
SECOND = re.compile(r"(?:;|\.)\s*second,\s*", re.I)
OPEN = re.compile(r"(?:無論|不論|不管)[^，。？！；]+(?:，或[^，。？！；]+)?")
PAIR = re.compile(
    r"([^，。？！；：]{2})[^，。？！；：]{1,12}，([^，。？！；：]{2})[^，。？！；：]{1,45}[。；]"
    r"\1[^，。？！；：]{1,12}，\2[^，。？！；：]{1,45}"
)
# 局部合称。只取并列开头的两个连续单元，各有相同类型的若干字面成分。
FRAME = re.compile(r"\bboth\s+([^,.!?;:]+?)\s+and\s+([^,.!?;:]+)", re.I)
WORD = re.compile(r"\S+")


@dataclass(frozen=True)
class Hit:
    page: int
    start: int
    body: str

    def show(self, pages, enc):
        s = pages[self.page]
        end = self.start + len(self.body)
        assert s[self.start : end] == self.body
        tokens = ""
        if enc:
            offsets = enc.encode(s, add_special_tokens=False).offsets
            ids = [i for i, (a, b) in enumerate(offsets) if self.start < b and a < end]
            tokens = f" token[{ids[0]},{ids[-1] + 1})"
        print(f"{self.page} 字符[{self.start},{end}){tokens}", self.body)


def hits(pages, pattern):
    return [
        Hit(i, m.start(), m[0]) for i, s in pages.items() for m in pattern.finditer(s)
    ]


def paired_titles(pages):
    """首部相同的短并列。只认两项各一个不同的空白分隔词，保留右侧尾巴。"""
    for i, s in pages.items():
        for m in FRAME.finditer(s):
            a, b = (list(WORD.finditer(s, *m.span(k))) for k in (1, 2))
            if len(a) < 2 or len(a) > len(b):
                continue
            if [x[0] for x in a[:-1]] != [x[0] for x in b[: len(a) - 1]]:
                continue
            u, v = a[-1], b[len(a) - 1]
            if u[0] == v[0]:
                continue
            yield (
                Hit(i, m.start(), m[0]),
                (Hit(i, u.start(), u[0]), Hit(i, v.start(), v[0])),
            )


def references(pages):
    """与同页更早出现的整组配对，不读任何分数。保留未解。"""
    groups = list(paired_titles(pages))
    for m in hits(pages, BACK):
        if m.body.lower() not in ("former", "latter"):
            continue
        candidates = [
            (g, ab[m.body.lower() == "latter"])
            for g, ab in groups
            if g.page == m.page and g.start + len(g.body) <= m.start
        ]
        yield m, candidates


def backtrack(pages, q, count=2):
    """仅返回可能的连接位置。窗口含当前未完的句子。"""
    s = pages[q.page][: q.start]
    bounds = list(re.finditer(r"(?<=[.?!])\s+", s))
    start = bounds[-count].end() if len(bounds) >= count else 0
    return [
        Hit(q.page, start + m.start(), m[0])
        for m in re.finditer(r"\b(and|or)\b", s[start:], re.I)
    ]


def citation_pair(pages, q):
    """只对带两处并列方括号的书目提出号码，未验证作品或对象。"""
    s = pages[q.page][: q.start]
    for j in backtrack(pages, q):
        left = re.search(r"\[(\d+)\]\s*$", s[: j.start])
        right = re.match(r"\s+[^,.;:?!\[\]]+?\[(\d+)\]", s[j.start + len(j.body) :])
        if left and right:
            yield left[1], right[1]


def enumerate_two(pages):
    for i, s in pages.items():
        for m in DUAL.finditer(s):
            sep = SECOND.search(s, m.end())
            if not sep or re.search(r"[.!?;]", s[m.end() : sep.start()]):
                yield Hit(i, m.start(), m[0]), None
                continue
            v = re.match(r"[^.!?;]+", s[sep.end() :])
            if v:
                yield Hit(i, m.start(), m[0]), (s[m.end() : sep.start()], v[0])
            else:
                yield Hit(i, m.start(), m[0]), None


def check_binding(pages, enc):
    proposals = list(references(pages))
    for selector, candidates in proposals:
        selector.show(pages, enc)
        for c in backtrack(pages, selector):
            c.show(pages, enc)
        print("补查引文", list(citation_pair(pages, selector)))
        for group, target in candidates:
            group.show(pages, enc)
            target.show(pages, enc)
    assert [len(c) for _, c in proposals] == [0, 1]
    assert [len(backtrack(pages, m)) for m, c in proposals] == [1, 1]
    assert [len(list(citation_pair(pages, m))) for m, c in proposals] == [1, 0]
    sel, ((g, target),) = proposals[1]
    p = sel.page
    s = pages[p]
    ((group, (a, b)),) = [(q, xy) for q, xy in paired_titles(pages) if q == g]
    assert (
        target == a and a.body == "English-to-German" and b.body == "English-to-French"
    )
    b.show(pages, enc)
    assert s[sel.start :].startswith(
        "former task our best model outperforms even all previously reported ensembles."
    )
    Hit(p, sel.start, s[sel.start :].split(".")[0]).show(pages, enc)
    for reverse in (False, True):
        for second in (False, True):
            u = (
                s[: sel.start]
                + ("latter" if second else sel.body)
                + s[sel.start + len(sel.body) :]
            )
            if reverse:
                u = (
                    u[: a.start]
                    + b.body
                    + u[a.start + len(a.body) : b.start]
                    + a.body
                    + u[b.start + len(b.body) :]
                )
            ((_, ((_, out),)),) = references({p: u})
            assert out.body == (a.body, b.body)[reverse ^ second]
            if enc:
                base = enc.encode(s, add_special_tokens=False).ids
                changed = enc.encode(u, add_special_tokens=False).ids
                diff = [i for i, (x, y) in enumerate(zip(base, changed)) if x != y]
                anchor = 720 if p == 9 else 538
                expected = [anchor - k for k in (28, 27, 16, 15)] if reverse else []
                assert len(base) == len(changed) and diff == expected + (
                    [anchor] if second else []
                )
                print(
                    "换序、改指、词数差、同位词号差",
                    reverse,
                    second,
                    len(changed) - len(base),
                    diff[:12],
                )
            print("指向", out.body)
    # 刻意删除合称词，保持次序与后句。窄规则应暴露漏检。
    t = s[: g.start] + s[g.start + len("both ") :]
    assert list(references({p: t}))[0][1] == []
    assert len(backtrack({p: t}, hits({p: t}, BACK)[0])) == 1
    return sel, group


def check_exception(path, pages, enc):
    """从替换句反查原值。在页面中只提议位置，不根据同数直接给出逻辑边。"""
    pat = re.compile(
        r"\b(\d+\.\d+)\s*,?\s+(?:instead of|rather than|versus|vs\.?)\s+(\d+\.\d+)\b",
        re.I,
    )
    (item,) = hits(pages, pat)
    item.show(pages, enc)
    delta = pat.fullmatch(item.body)
    old = hits(pages, re.compile(r"(?<![\d.])" + re.escape(delta[2]) + r"(?!\d|\.\d)"))
    for h in old:
        h.show(pages, enc)
    assert [h.page for h in old] == [8, 9]
    with fitz.open(path) as doc:
        p = doc[8]
        words = p.get_text("words")
        x, y, _, _, _, *_ = next(w for w in words if w[4] == "big")
        assert x < 150 and y < 400
        assert {
            (round(w[0]), w[4]) for w in words if abs(w[1] - y) < 1 and 305 < w[0] < 335
        } == {(315, delta[2])}
    for page, frag in (
        (8, "including ensembles"),
        (8, "more than 2.0 BLEU"),
        (8, "bottom line of Table 3"),
        (8, "single models"),
        (9, "new state of the art"),
    ):
        Hit(page, pages[page].index(frag), frag).show(pages, enc)


def check_prose(fine, cn, enc):
    pdf = dict(enumerate(read(fine), 1))
    for item in hits(pdf, BACK):
        item.show(pdf, enc)
        print("同页两句内的连接", [(c.start, c.body) for c in backtrack(pdf, item)])
    for item, pair in enumerate_two(pdf):
        item.show(pdf, enc)
        print("并列候选", pair)
    assert [h.page for h in hits(pdf, BACK)] == [10, 12, 15, 16]
    assert [len(backtrack(pdf, h)) for h in hits(pdf, BACK)] == [0, 1, 3, 1]
    assert [h.page for h, _ in enumerate_two(pdf)] == [8, 10]
    root = BeautifulSoup(cn.read_text(encoding="utf-8"), "html.parser")
    ps = [
        p.get_text().strip()
        for p in root.select_one("div.mw-parser-output").find_all("p")
    ]
    assert sha256("\n".join(ps).encode()).hexdigest() == DIGEST
    txt = dict(enumerate(ps))
    print("条件、同形双句")
    for pattern in (OPEN, PAIR):
        found = hits(txt, pattern)
        print(len(found))
        for item in found:
            item.show(txt, enc)
    assert len(hits(txt, OPEN)) == 14
    assert [h.page for h in hits(txt, PAIR)] == [54, 61, 81, 94]
    key = next(h for h in hits(txt, OPEN) if "與" in h.body)
    for term in key.body[2:].split("與"):
        starts = [m.start() for m in re.finditer(term, txt[key.page])]
        print("同段逐项重现", term, starts)
        assert starts == {"失敗": [381, 682], "成功": [384]}[term]
    for j, right in (
        (8, "Any model, or explanation, of these results has to provide"),
        (12, "This equilibrium yields three predictions"),
        (13, "These predictions perfectly match our data"),
        (14, "This social norm by itself is not sufficient"),
        (14, "With the two social norms stated so far"),
        (14, "This norm and second clause of the first norm"),
        (14, "three norms seem necessary to explain three facts"),
        (15, "we cannot refute either of the two"),
    ):
        Hit(j, pdf[j].index(right), right).show(pdf, enc)


def interval(s):
    """显示值最后一位的半个单位，端点保守并入。"""
    r = F(1, 2 * 10 ** len(s.split(".")[1]))
    return (F(s) - r, F(s) + r)


def check_table(page, body):
    """专用于同一论文第 8 页。表注、两个分组、版面和名称均用于核对，未给提议器。"""
    lines = sorted(
        d["rect"].y0
        for d in page.get_drawings()
        if d["rect"].width > 344 and d["rect"].height < 1
    )
    assert len(lines) == 5
    words = page.get_text("words")
    headers = sorted(
        (x0 + x1) / 2
        for x0, y, x1, _, w, *_ in words
        if lines[0] < y < lines[1] and w in ("EN-DE", "EN-FR")
    )
    assert len(headers) == 4
    vals = []
    for start, end in zip(lines[1:4], lines[2:5], strict=True):
        cols = [[], []]
        for x, y, x1, _, word, *_ in words:
            if start < y < end and re.fullmatch(r"\d+\.\d+", word):
                for j, h in enumerate(headers[:2]):
                    if abs((x + x1) / 2 - h) < 6:
                        cols[j].append((y, word))
        vals.append([[v for _, v in sorted(c)] for c in cols])
    print("按表线分组的两列", vals)
    singles, ensembles, models = vals
    assert [len(c) for c in singles] == [4, 4]
    assert [len(c) for c in ensembles] == [2, 3]
    assert [len(c) for c in models] == [2, 2]
    for label, cols in (("单模型", singles), ("集成", ensembles)):
        for col, runs in zip(cols, models, strict=True):
            best = max(col, key=F)
            ours = runs[-1]
            difference = F(ours) - F(best)
            lo = interval(ours)[0] - max(interval(x)[1] for x in col)
            hi = interval(ours)[1] - max(interval(x)[0] for x in col)
            print(
                label,
                ours,
                best,
                "显示差与舍入界",
                *[f"{float(x):.3f}" for x in (difference, lo, hi)],
            )
    assert models[0][-1] == "28.4" and max(ensembles[0], key=F) == "26.36"
    assert max(ensembles[1], key=F) == "41.29" and max(singles[1], key=F) == "40.56"
    de = models[0][-1]
    assert interval(de)[0] - interval("26.36")[1] == F("1.985")
    assert interval(de)[1] - interval("26.36")[0] == F("2.095")
    abstract = re.search(
        r"single-model state-of-the-art BLEU score of (\d+\.\d+)", body[1]
    )
    prose = re.search(r"our big model achieves a BLEU score of (\d+\.\d+)", body[8])
    print("英法摘要、表格、正文", abstract[1], models[1][-1], prose[1])
    return (abstract[1], models[1][-1], prose[1])


def covers(row, target):
    return all(x >= y for x, y in zip(row, target, strict=True))


def base_and_group_c(path):
    """仅从表 3 读八行显式数。按 PPL、BLEU、参数量统一到越大越好。"""
    table = extract(path)
    centers, rows = recover(table)
    data = {}
    for k, (label, _, _, _, (ppl, bleu)) in enumerate(rows):
        if label not in ("base", "(C)"):
            continue
        (param,) = [s for x, s in table[k][2] if abs(centers["params"] - x) < 2]
        data[k] = (-F(ppl), F(bleu), -F(param))
    assert sorted(data) == [0, *range(7, 14)]
    assert all(rows[i][2]["train"] == "100K" for i in data)
    return data


def check_joint(path):
    """检查器设方向，自动发现逐对成立的反例。"""
    data = base_and_group_c(path)

    def witnesses(subset, target):
        sets = [
            {i for i, v in subset.items() if v[j] >= x} for j, x in enumerate(target)
        ]
        return [sorted(a & b) for a, b in combinations(sets, 2)], sorted(
            set.intersection(*sets)
        )

    for include in (False, True):
        sub = {i: r for i, r in data.items() if include or i}
        # 逐列写出候选要求，仅为开发用的第二种复算。
        failures = set()
        for target in product(
            *(sorted(set(v)) for v in zip(*sub.values(), strict=True))
        ):
            pairs, all_rows = witnesses(sub, target)
            if all(pairs) and not all_rows:
                failures.add(target)
        triples = []
        for idx in combinations(sub, 3):
            mid = tuple(
                sorted(col)[1] for col in zip(*(sub[i] for i in idx), strict=True)
            )
            if not any(covers(row, mid) for row in sub.values()):
                triples.append((idx, mid))
        print(
            "含基线",
            include,
            "逐对能给的整组空缺",
            len(failures),
            "未被覆盖的中位向量",
            len(triples),
        )
        if not include:
            assert not failures and not triples
            continue
        (q,) = failures
        assert q == (-F("4.88"), F("25.8"), -80)
        assert triples == [((0, 9, 11), q), ((0, 9, 13), q)]
        assert witnesses(data, q) == ([[11, 13], [9], [0]], [])
        print("目标按好方向记", tuple(map(float, q)), "逐对与同时", witnesses(data, q))
        for i, r in sub.items():
            print(i, tuple(map(float, r)))

    # 下例仅证一次未发现不能排除三项以上的错接。
    # 四项上有共同证据的二元组 vs. 外包允许任三项。
    base = {
        tuple(int(i in pair) for i in range(4)) for pair in combinations(range(4), 2)
    }
    single = base | {
        tuple(sorted(col)[1] for col in zip(*rows, strict=True))
        for rows in combinations(base, 3)
    }
    double = single | {
        tuple(sorted(col)[1] for col in zip(*rows, strict=True))
        for rows in combinations(single, 3)
    }
    assert max(map(sum, single)) == 3 and max(map(sum, double)) == 4


def check_width():
    """同一补全内求差。四方向例子和三元素上的全部非空向下族。"""

    def down(names):
        return {
            frozenset(s) for j in range(len(names) + 1) for s in combinations(names, j)
        }

    def closure(f, k):
        return {s for s in universe if all(t in f for t in down(s) if len(t) <= k)}

    def rank(f):
        return max(map(len, f))

    def width_bounds(low, high, k):
        lower = min(
            rank(closure(low | down(t), k)) - max(rank(low), len(t))
            for t in high
            if not any(t < other for other in high)
        )
        c = rank(closure(high, k))
        return lower, c - max(rank(low), min(k, c))

    universe = down("1234")
    low = {s for s in universe if len(s) <= 2 and s != frozenset("34")}
    high = low | down("134")
    pairs = []
    for x in down(high - low):
        f = low | x
        if all(down(s) <= f for s in f):
            pairs.append((rank(f), rank(closure(f, 2))))
    assert sorted(pairs) == [(2, 3), (2, 4), (3, 4)]
    lower, upper = width_bounds(low, high, 2)
    assert (lower, upper) == (1, 2)
    assert {q - p for p, q in pairs} == set(range(lower, upper + 1))
    print("四方向的实际与逐对宽度", sorted(pairs), "差值范围", lower, upper)

    universe = down("123")
    families = [f for f in down(universe) if f and all(down(s) <= f for s in f)]
    assert len(families) == 19
    # 每一位取 0 或 1，三个方向的单位独立。直接按缺失坐标计算式 (3)。
    scales = {"1": 2, "2": 3, "3": 5}

    def loss(targets, actual):
        return max(
            min(max((F(1, scales[i]) for i in t - x), default=F(0)) for x in actual)
            for t in targets
        )

    count = 0
    for k in (1, 2, 3):
        projected = {f: closure(f, k) for f in families}
        errors = {f: loss(projected[f], f) for f in families}
        for low, high in product(families, repeat=2):
            if not low <= high:
                continue
            options = [f for f in families if low <= f <= high]
            gaps = [rank(projected[f]) - rank(f) for f in options]
            assert (min(gaps), max(gaps)) == width_bounds(low, high, k)
            attained = frozenset(projected[low] & high)
            assert attained in options
            assert min(errors[f] for f in options) == loss(projected[low], high)
            assert errors[attained] == loss(projected[low], high)
            count += 1
    assert count == 444
    print("三元素两档，非空向下族、可比内外界与 k 组合", len(families), count)


def check_files(paths):
    enc = None
    if len(paths) == 5:
        from tokenizers import Tokenizer

        enc = Tokenizer.from_file(str(checked(paths[4], 2)))
    docs = []
    for path, digest in zip(paths[:2], (PDF_HASH, V7_HASH), strict=True):
        assert sha256(path.read_bytes()).hexdigest() == digest
        with fitz.open(path) as doc:
            pages = {
                j: " ".join(normalize("NFKC", p.get_text()).split())
                for j, p in enumerate(doc, 1)
            }
        docs.append(pages)
    items = [check_binding(pages, enc) for pages in docs]

    def subsection(pages, sel, group):
        return pages[sel.page][
            group.start : pages[sel.page].index("ensembles.", sel.start)
            + len("ensembles.")
        ]

    assert subsection(docs[0], *items[0]) == subsection(docs[1], *items[1])
    check_exception(paths[0], docs[0], enc)
    check_prose(paths[2], paths[3], enc)
    records = []
    for path, body in zip(paths[:2], docs, strict=True):
        with fitz.open(path) as doc:
            records.append(check_table(doc[7], body))
    assert records == [("41.0", "41.0", "41.0"), ("41.8", "41.8", "41.0")]
    check_joint(paths[0])
    check_width()


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) not in (5, 6):
        raise SystemExit(__doc__)
    check_files(list(map(Path, sys.argv[1:])))
