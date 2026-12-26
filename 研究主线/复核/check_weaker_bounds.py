"""核对 Hu 等同版第 19、21 页的六项印刷量，构造两份端点见证。
python -B -X utf8 check_weaker_bounds.py [成稿.pdf [主稿.rmd [tokenizer.json]]]
不运行作者代码，不读取样本或加载模型。单位为百分之一毫秒及万分之一概率。
"""

from collections import Counter, defaultdict
from decimal import Decimal
from itertools import combinations, pairwise
from pathlib import Path
import re
from sys import argv

from check_hu import checked
from check_hu_consequences import quantile
from check_prediction_seams import layout, pages, segments, token_span

# 依印刷次序先把前四列反号，统一为数值越大越接近所报方向。
EXPECTED = (
    (14800, -7300, 41300, 9605, 9605),
    (4700, -18200, 28000, 7991, 7988),
    (5900, 2200, 11500, 9887, 9887),
    (10900, 3100, 22700, 9865, 9865),
    (8501, -11200, 32800, 9216, 9215),
    (4400, -14600, 26800, 8003, 7999),
)
NUM = r"(-?\d+(?:\.\d+)?)"
SUMMARY = re.compile(
    rf"mediandiff\s*=\s*{NUM}, 95% HDI \[{NUM}, {NUM}\]"
    rf"\)+ has an? {NUM}% probability of being (negative|positive) \(([<>]) 0\)"
    rf"(?:,| and) {NUM}% of being significant \(([<>]) (-?0\.05)\)"
)
RAW = (
    "M_Self_Good",
    "M_Self_Neutral",
    "M_Self_Bad",
    "M_Other_Good",
    "M_Other_Neutral",
    "M_Other_Bad",
)
NAMES = (
    "diff_GN_M_S",
    "diff_BN_M_S",
    "diff_GN_M_O",
    "diff_BN_M_O",
    "diff_SO_G",
    "diff_SO_N",
    "diff_SO_B",
    "diff_diff_GN",
    "diff_diff_BN",
)
PAIRS = ((0, 1), (2, 1), (3, 4), (5, 4), (0, 3), (1, 4), (2, 5), (6, 8), (7, 9))


def scaled(s):
    y = Decimal(s) * 100
    assert y == int(y)
    return int(y)


def prose(ps, omit):
    seq = [i for i in ps if i not in omit]
    return next(segments(ps, list(pairwise(seq))))


def read_report(pdf, tk_path=None):
    ps = pages(pdf)
    body, short, caption = layout(pdf, ps)
    txt, idx = prose(body, short & caption)
    start = txt.index("For the RTs of matched trials, we also found")
    stop = txt.index("These results suggested", start)
    ms = list(SUMMARY.finditer(txt, start, stop))
    assert len(ms) == txt.count("mediandiff", start, stop) == 6
    out = []
    for j, m in enumerate(ms):
        x, left, h, p, word, sgn, q, sgn2, t = m.groups()
        assert sgn == sgn2 == ("<" if j < 4 else ">")
        assert word == ("negative" if j < 4 else "positive")
        assert scaled(t) == (-5 if j < 4 else 5)
        med, lo, hi = map(scaled, (x, left, h))
        if j < 4:
            med, lo, hi = -med, -hi, -lo
        out.append((med, lo, hi, scaled(p), scaled(q)))
    assert tuple(out) == EXPECTED
    print("成稿六行", out)
    if tk_path:
        from tokenizers import Tokenizer

        tk = Tokenizer.from_file(str(checked(tk_path, 2)))
        for lo, hi in [m.span(i) for m in ms[:2] for i in (1, 4, 7)] + [
            (k := txt.index(w, start, stop), k + len(w))
            for w in ("this pattern", "much", "weaker")
        ]:
            parts = []
            original = txt[lo:hi]
            while lo < hi:
                if idx[lo] is None:
                    lo += 1
                    continue
                n, pos = idx[lo]
                pos += len(ps[n]) - len(body[n])
                end = lo + 1
                while end < hi and idx[end] and idx[end][0] == n:
                    end += 1
                assert ps[n][pos : pos + end - lo] == txt[lo:end]
                parts.append((n, token_span(tk, ps[n], pos, pos + end - lo)))
                lo = end
            print("原句", original, parts)
        token_edits(tk, ps)
    return tuple(out)


def token_edits(tk, ps):
    edits = (
        ("much", "somewhat", 9),
        ("weaker", "stronger", 10),
        ("79.88%", "79.89%", 63),
    )
    s = ps[21]
    ids = tk.encode(s, add_special_tokens=False).ids
    for subset in range(1 << len(edits)):
        target = s
        intended = set()
        for j, (before, after, i) in enumerate(edits):
            if (subset >> j) & 1:
                assert target.count(before) == 1
                target = target.replace(before, after)
                intended.add(i)
        alt = tk.encode(target, add_special_tokens=False).ids
        assert {
            k for k, (a, b) in enumerate(zip(ids, alt, strict=True)) if a != b
        } == intended
        groups = [m.groups() for m in SUMMARY.finditer(target)]
        assert len(groups) == 5 and scaled(groups[0][6]) == 7988 + int(63 in intended)
    print("八种局部写法只动了", [(i, tk.decode([ids[i]])) for _, _, i in edits])


def check_source(src):
    lines = [""] + checked(src, 0).read_text(encoding="utf8").splitlines()
    labels = RAW + NAMES
    for i, (a, b) in enumerate(PAIRS):
        expr = re.search(r"(\w+)\s*=\s*(\w+)\s*-\s*(\w+)", lines[981 + i])
        assert expr and expr.groups() == (NAMES[i], labels[a], labels[b])
    assert "df_ms_m1_plot_rt_diff <- df_ms_m1_plot_rt" in lines[978]
    assert (
        "Exp3a_THU" in lines[933]
        and "Exp3b_WZU" in lines[933]
        and "Exp6b_THU" in lines[933]
    )
    assert re.findall(r"\w+", " ".join(lines[991:994]).split(")")[0]) == list(NAMES)
    assert 'condition == "Overall"' in lines[999]
    assert all(w in lines[1001] for w in (".chain", ".iteration", ".draw"))
    assert 'centrality = "median"' in lines[1008]
    assert "sexit(df_ms_m1_plot_rt_diff[,5:13])" in lines[1089]
    assert "this pattern was much weaker" in lines[1104] and "`r " not in lines[1104]
    assert "Experiments 4a and 4b" in lines[1110]
    assert "df_exp4a_m1_plot_rt_diff_wide" in lines[1513]
    assert "diff_diff_GB_SO = diff_GB_S_RT_M - diff_GB_O_RT_M" in lines[1529]
    assert "M_Self_Good - M_Self_Bad" in lines[1521]
    assert "M_Other_Good - M_Other_Bad" in lines[1524]
    print("九列及两路汇总写法已核。另一个 GB 属于 4a。")


def rings():
    """给每环各行的共同质量、C 与 (U,V,B)。整毫秒可直接写整数。"""
    for weight, v, b in ((389, -17, -6), (3, 3, "0.02"), (2, 3, -6), (1, "0.02", -6)):
        yield (
            weight,
            104,
            [
                (39, -112, -182),
                (22, v, b),
                (22, 8, 26),
                (22, 15, 34),
                (29, 16, 42),
                (59, 6, 47),
            ],
        )
    for weight, u, tail in ((113, -140, 115), (22, 59, 200)):
        yield weight, -573, [(u, 148 - u, -6), (tail, 800 - tail, 500)]
    yield 365, -186, [(85, 328, -6), (200, 600, 500)]
    yield (
        190,
        1,
        [
            (22, a - 22, b)
            for a, b in zip(
                (30, 32, 34, 36, 38, 40, 42, 45, 47),
                (-6, 31, 33, 35, 37, 39, 41, 44, 46),
                strict=True,
            )
        ],
    )
    for weight in (400, 132):
        yield (
            weight,
            -90,
            [
                (59, 62, -6),
                ("62.99", "85.01", 130),
                (59, 101, 155),
                (90, 87, 170),
                (100, 99, 185),
                (110, 100, 205),
                (115, 105, 215),
                (115, 120, 230),
            ]
            + ([(115, 145, 250)] if weight == 132 else [])
            + [(115, 202, 280)],
        )


def attach(total):
    """把 T 贴到带 B 的行上。只分裂权重，不展开成一万条样本。"""
    pieces = ((1997, -146), (4, "0.02"), (5499, 44), (2000, 268), (500, 840))
    assert total == sum(w for w, _ in pieces)
    for w, t in pieces:
        yield w, scaled(t)


def matched_rings(r):
    assert 0 <= r <= 190
    for n, c, tab in rings():
        if c == 104:
            u, v, b = tab[1]
            tab[1] = (u, v, -6)
        if c == -90:
            n = {400: 370, 132: 159}[n]
        if c == 1:
            if r:
                yield r, c, tab[:-1]
                u, v, b = tab[-1]
                yield r, c, [(u, v, "0.02")]
            n -= r
        if n:
            yield n, c, tab


def weighted_rings(variant=None):
    records = list(rings() if variant is None else matched_rings(variant))
    pool = attach(sum(w * len(r) for w, _, r in records))
    left = 0
    for w, c, raw in records:
        rows = [tuple(map(scaled, r)) for r in raw]
        parts = []
        cuts = {0, w}
        for _ in rows:
            a = 0
            spans = []
            while a < w:
                if not left:
                    left, t = next(pool)
                used = min(w - a, left)
                spans.append((a, a + used, t))
                left -= used
                a += used
                cuts.add(a)
            parts.append(spans)
        for a, b in pairwise(sorted(cuts)):
            yield (
                b - a,
                scaled(c),
                [
                    (*r, next(t for low, h, t in tab if low <= a < b <= h))
                    for r, tab in zip(rows, parts, strict=True)
                ],
            )
    assert not left and next(pool, None) is None


def complete(raw):
    out = list(raw)
    assert len(out) == 6 and min(out) > 0
    for i, j in PAIRS:
        out.append(out[i] - out[j])
    return tuple(out)


def six(r):
    return -r[13], -r[14], -r[6], -r[10], r[8], r[9]


def build(shift, variant=None):
    law = Counter()
    for w, c, ring in weighted_rings(variant):
        for i, (u, v, _, _) in enumerate(ring):
            _, _, b, t = ring[(i + shift) % len(ring)]
            on = 200000
            sn = on - c
            r = complete((sn - u, sn, sn + t - b, on + v, on, on + t))
            a = u + v
            assert six(r) == (a, b, u, a + c, v, t)
            assert (a > b) == (not shift or i == len(ring) - 1)
            assert a - b == (r[3] - r[5]) - (r[0] - r[2])
            law[r] += w
    assert sum(law.values()) == 10000
    return law


def marginal(law, fun):
    out = Counter()
    for row, w in law.items():
        out[fun(row)] += w
    return out


def summary(h):
    assert sum(h.values()) == 10000 and max(h.values()) < 9500
    m = quantile(h, 5000)
    assert m == quantile(h, 5001)
    spans = sorted(
        (r - left, left, r)
        for left, r in combinations(sorted(h), 2)
        if sum(w for x, w in h.items() if left <= x <= r) >= 9500
    )
    width, lo, hi = spans[0]
    assert len(spans) == 1 or spans[1][0] > width
    assert sum(w for x, w in h.items() if lo <= x <= hi) == 9500
    return m, lo, hi, *(sum(w for x, w in h.items() if x > t) for t in (0, 5))


def conditional_bounds(law):
    """只给 (两项中性, A) 与 (两项中性, B)。同步扫两列的有序支点。"""
    groups = defaultdict(lambda: (Counter(), Counter()))
    for row, w in law.items():
        x, y = groups[row[1], row[4]]
        x[-row[13]] += w
        y[-row[14]] += w
    lo = hi = 0
    for x, y in groups.values():
        i = j = gap = bad = 0
        for k in sorted(x.keys() | y.keys()):
            i += x[k]
            bad = max(bad, i - j)
            j += y[k]
            gap = max(gap, j - i)
        assert i == j
        # 两列有同一个最强切点，分别核到每组。
        assert gap == sum(w for t, w in y.items() if t <= 5) - sum(
            w for t, w in x.items() if t <= 5
        )
        lo += gap
        hi += i - bad
    print("两组共用中性条件，组数和精确范围", len(groups), lo, hi)
    return lo, hi


def verify(expected, variant=None):
    upper, lower = build(0, variant), build(1, variant)
    for j in range(15):
        assert marginal(upper, lambda r: r[j]) == marginal(lower, lambda r: r[j])
    # 连给两组共有中性条件的四元联合信息都一样。
    for cols in ((0, 1, 3, 4), (2, 1, 5, 4)):

        def sub(r):
            return tuple(r[k] for k in cols)

        assert marginal(upper, sub) == marginal(lower, sub)
    for law in (upper, lower):
        assert (
            tuple(summary(marginal(law, lambda r: six(r)[i])) for i in range(6))
            == expected
        )
    cuts = sorted({r[k] for r in upper for k in (13, 14)})
    diffs = [
        sum(w * ((r[13] < t) - (r[14] < t)) for r, w in upper.items())
        for t in cuts + [0, -5]
    ]
    bound = max(expected[0][k] - expected[1][k] for k in (3, 4))
    assert max(diffs) == bound == (1617 if variant is None else 1614 + variant)
    assert conditional_bounds(upper) == (bound, 10000)
    for law, goal, median in ((upper, 10000, 700), (lower, bound, -600)):
        gap = marginal(law, lambda r: r[14] - r[13])
        count = sum(w for a, w in gap.items() if a > 0)
        assert count == goal and quantile(gap, 5000) == quantile(gap, 5001) == median
        print(
            "不同支点、P(A>B) 万分数、中位数（百分之一毫秒）", len(law), count, median
        )
    print("原量六列与差值九列、两张四列联合表、三十个印刷数均一致。")


if __name__ == "__main__":
    if not __debug__ or len(argv) > 4:
        raise SystemExit(__doc__)
    args = list(map(Path, argv[1:]))
    values = (
        read_report(args[0], args[2] if len(args) == 3 else None) if args else EXPECTED
    )
    if len(args) >= 2:
        check_source(args[1])
    verify(values)
    for r in (3, 2):
        print("只动门槛读数，万分数", 7991 - r)
        altered = list(values)
        altered[1] = (*values[1][:-1], 7991 - r)
        verify(tuple(altered), r)
