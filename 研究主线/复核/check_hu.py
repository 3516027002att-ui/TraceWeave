"""静态核对 Hu、Peng、Sui 同一仓库修订的 Rmd 和成稿，不运行 R。
python -B check_hu.py manuscript.rmd manuscript.pdf [tokenizer.json]
定位仅适用于文档指定的版本与坐标系。算例是自造的离散分布。
"""
from fractions import Fraction as F
from hashlib import sha256
from itertools import permutations
from pathlib import Path
import re
from statistics import median
from sys import argv
from unicodedata import normalize

import fitz

DIGESTS = (
    "5677e3944ca23ee600852d0ccccbda020021cc50a69a77d9dc658133ac1f3c56",
    "7bcbdf6b9ecd3a9383cafd03238299676f3e37f9b69e3447b011f21dc65f7858",
    "fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927",
)
INLINE = re.compile(r"`r ([^\x60]+)`")


def checked(path, index):
    if sha256(path.read_bytes()).hexdigest() != DIGESTS[index]:
        raise ValueError(f"材料版本不符 {path.name}")
    return path


def contrasts(src, first, last, selection):
    # 仅接受指定行段的逐列相减。按 select 给出的顺序还原送入 sexit 的列。
    ops = {}
    for n in range(first, last + 1):
        m = re.fullmatch(r"\s*(\w+)\s*=\s*(\w+)\s*-\s*(\w+),?\s*", src[n])
        if not m or m[1] in ops:
            raise ValueError(f"非预期表达式 {n}")
        ops[m[1]] = (m[2], m[3])
    assert "select(`.chain`, `.iteration`, `.draw`," in src[last + 2]
    assert f"{next(iter(ops))}:{next(reversed(ops))}" in src[last + 3]
    cols = [".chain", ".iteration", ".draw", *ops]
    indices = re.search(r"\[, c\(([0-9, ]+)\)\]", src[selection])
    assert indices and "bayestestR::sexit(" in src[selection]
    return ops, [cols[int(s) - 1] for s in indices[1].split(",")]


def check_source(path):
    src = [""] + checked(path, 0).read_text(encoding="utf-8").splitlines()
    inline = {k: INLINE.findall(s) for k, s in enumerate(src) if INLINE.search(s)}
    assert {k: len(v) for k, v in inline.items()} == {422: 9, 668: 9, 670: 9, 1377: 12, 1628: 12}
    for n, val, match in [(668, "-44", "m"), (670, "-18", "nm")]:
        assert inline[n][::3] == [f"med_rt_{match}_m1_{g}" for g in ["good", "neut", "bad"]]
        assert re.search(r"median_\{diff\}\$\s*=\s*" + val + ",", src[n])
        assert not any("diff" in e for e in inline[n])
    assert "diff_GN_NM = Good_NM - Neutral_NM" in src[557]
    assert "diff_GN_M = Good_M - Neutral_M" in src[560]
    assert "centrality = \"median\"" in src[607] and "med_diff_rt_nm_m1_GN <-" in src[644]
    cross = [k for k, s in enumerate(src) if "df_m1_rt_fixed_effect$CI_low[" in s
             and "df_m1_std_fixed_effect$Valence" in s and "df_m1_rt_fixed_effect$Match" in s]
    assert cross == [612, 616, 620, 633, 637, 641]
    assert "value = exp(value)" in src[1405] and "value = value * 1000" in src[1406]
    assert "centrality = \"median\"" in src[1445]
    # 查的是正文直接嵌入的表达式，不猜文字常量如何抄入。
    for i, (k, label) in enumerate([(1459, "Good_Self"), (1448, "Neutral_Self"),
                                     (1492, "Good_Other"), (1481, "Neutral_Other")]):
        name = inline[1628][3 * i]
        assert src[k].startswith(name + " <- df_exp4a_rt1_hdi")
        assert f'Parameter == "{label}"' in src[k] and "select(Median)" in src[k]
        assert "round(., digits = 0)" in src[k + 2]
    assert re.findall(r"median = (-?\d+),", src[1628]) == ["-8", "12", "-19"]
    assert "test_res_rt_4a" not in src[1628] and "diff_" not in src[1628]
    a, sel_a = contrasts(src, 1519, 1530, 1613)
    b, sel_b = contrasts(src, 1830, 1838, 1907)
    assert list(b.items()) == list(a.items())[:9]
    assert sel_a == ["diff_GN_S_RT_M", "diff_GN_O_RT_M", "diff_diff_GN_SO"]
    assert sel_b == ["diff_SO_G_RT_M", "diff_SO_N_RT_M", "diff_SO_B_RT_M"]
    assert a[sel_a[2]] == tuple(sel_a[:2])
    # 同一输出可由两套不同的直接输入给出。用原始四列作为基，精确比系数。
    basis = ["M_Self_Good", "M_Self_Neutral", "M_Other_Good", "M_Other_Neutral"]
    def diff(u, v):
        return tuple(i - j for i, j in zip(u, v, strict=True))
    def coef(x):
        if x in basis:
            return tuple(int(name == x) for name in basis)
        u, v = a[x]
        return diff(coef(u), coef(v))
    assert coef(sel_a[2]) == diff(coef(sel_b[0]), coef(sel_b[1])) == (1, -1, -1, 1)
    assert "p_exp4a_rt_diff_val" in src[1927] and "p_exp4b_rt_diff_id" in src[1927]
    print("行内表达式", sum(map(len, inline.values())), "跨表下界索引行", cross)
    print("4a、4b 所选列", sel_a, sel_b, "4a 交互系数", coef(sel_a[2]))


# 页码从 1 开始。offset 按页从 0 开始，保留行号。先找字符，再取所有交叠 token。
ANCHORS = [
    (9, "we reversed the role", 179, 183),
    (16, "if there exists a spontaneous binding", 95, 101),
    (16, "there should be an interaction", 111, 116),
    (16, "difference between these differences", 157, 161),
    (17, "583", 306, 309), (17, "626", 341, 344), (17, "-44", 373, 376),
    (17, "657", 584, 587), (17, "673", 621, 624), (17, "-18", 653, 656),
    (21, "we model their data separately", 586, 591),
    (22, "RTs in matched trials", 455, 460),
    (22, "633", 489, 492), (22, "647", 523, 526), (22, "-8", 554, 556),
    (22, "94.55%", 573, 579), (22, "733", 635, 638), (22, "713", 670, 673),
    (22, "12", 699, 701), (22, "93.00%", 718, 724),
    (22, "The difference between these 436 effects", 754, 763),
    (22, "-19", 766, 769), (22, "94.90%", 786, 792),
    (22, "experiment 4b", 827, 831),
    (22, "task-irrelevant", 852, 856),
    (24, "Valence effect (RTs)", 167, 174),
    (24, "Effect of self−relevance (RTs)", 283, 293),
    (25, "was not supported", 152, 155),
    (26, "A possible explanation", 529, 532),
    (27, "we did not claim", 166, 170),
    (27, "both sensory information but also memory", 423, 429),
]


def check_pdf(path, tok=None):
    with fitz.open(checked(path, 1)) as doc:
        pages = {i + 1: " ".join(normalize("NFKC", p.get_text()).split()) for i, p in enumerate(doc)}
    section = pages[22].split("RTs in matched trials.")[1].split("In experiment 4b")[0]
    values = [int(v) for v in re.findall(r"median = (-?\d+),", section)]
    assert values == [633, 647, -8, 733, 713, 12, -19]
    probs = [int(v.replace(".", "")) for v in re.findall(r"(\d+\.\d\d)%", section)]
    assert probs == [9455, 9450, 9300, 9283, 9490, 9488]
    assert "being negative (< 0)" in section and "being positive (> 0)" in section
    assert "goodself−neutralselfand 321 goodother−neutralother" in pages[16]
    if tok:
        from tokenizers import Tokenizer
        enc = Tokenizer.from_file(str(checked(tok, 2)))
        offsets = {i: enc.encode(pages[i], add_special_tokens=False).offsets
                   for i in {a[0] for a in ANCHORS}}
    for i, phrase, lo, hi in ANCHORS:
        start = { (22, "12"): 1750, (22, "task-irrelevant"): 2050 }.get((i, phrase), 0)
        at = pages[i].index(phrase, start)
        if tok:
            hits = [k for k, (a, b) in enumerate(offsets[i]) if a < at + len(phrase) and b > at]
            assert hits == list(range(lo, hi)), (phrase, hits)
    print("已查原文位置", len(ANCHORS), "含 token 核对" if tok else "仅查文字")
    print("六项方向和阈值概率，万分数", probs, "前两方向蕴含的保守下界", probs[0] + probs[2] - 10000)
    return values, probs


def small_example():
    s = [(633, 667), (639, 647), (625, 609)]
    o = [(733, 748), (707, 695), (735, 713)]
    out = []
    for order in permutations(o):
        a, b = [x - y for x, y in s], [x - y for x, y in order]
        assert [median(x) for x in zip(*s)] + [median(x) for x in zip(*order)] == [633, 647, 733, 713]
        assert (median(a), median(b)) == (-8, 12)
        out.append(median(x - y for x, y in zip(a, b, strict=True)))
    assert out == [-19, -19, -6, -30, 4, -20]
    print("只固定四组与两个差值的中位数", out)


def weighted_median(rows):
    ordered = sorted(rows)
    total = sum(n for x, n in ordered)
    cum = 0
    for x, n in ordered:
        cum += n
        if 2 * cum >= total:
            assert 2 * cum != total
            return x
    raise ValueError("空分布")


def two_worlds(values, probs):
    s = [(633, 649), (639, 647), (628, 630)]
    o = [(733, 730), (721, 709), (735, 713)]
    core = (2919, 2918, 2918)
    tails = [(17, 100, 2), (2, 98, 100), (526, 100, 200), (5, -2, -100),
             (488, -100, -200), (207, -200, -100)]
    pairs = []
    for order, target in [((0, 2, 1), -19), ((0, 1, 2), -20)]:
        rows = [(n, *si, *o[j]) for n, si, j in zip(core, s, order, strict=True)]
        rows += [(n, 647 + F(a, 100), 647, 713 + F(b, 100), 713) for n, a, b in tails]
        assert sum(r[0] for r in rows) == 10000
        data = []
        for n, sg, sn, og, on in rows:
            a, b = sg - sn, og - on
            assert (a - b) == (sg - og) - (sn - on)
            data.append((n, [sg, sn, a, og, on, b, a - b]))
        pairs.append([sorted((n, x[k], x[k+1]) for n, x in data) for k in (0, 3)])
        medians = [weighted_median([(x[k], n) for n, x in data]) for k in range(7)]
        counts = [sum(n for n, x in data if x[k] * sign > margin)
                  for k, sign in [(2, -1), (5, 1), (6, -1)] for margin in (0, F(1, 20))]
        assert counts == probs
        assert medians == values[:-1] + [target]
        # 独立核对两个中间次序统计量，不展开成大量样本。
        assert sum(n for n, x in data if x[-1] < target) < 5000
        assert sum(n for n, x in data if x[-1] > target) < 5000
        print("九点构造", medians, "六项概率", counts)
    assert pairs[0] == pairs[1]


if __name__ == "__main__":
    if not __debug__ or len(argv) not in (3, 4):
        raise SystemExit("请启用断言。用法 check_hu.py manuscript.rmd manuscript.pdf [tokenizer.json]")
    check_source(Path(argv[1]))
    medians, counts = check_pdf(Path(argv[2]), Path(argv[3]) if len(argv) == 4 else None)
    small_example()
    two_worlds(medians, counts)
