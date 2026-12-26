"""单份开发稿。核对名称提议、方向概率、按页位置和特定源码行。没有模型推理。
python -B check_hu_uses.py manuscript.pdf [manuscript.rmd [tokenizer.json]]
"""
from collections import defaultdict
from itertools import product
from pathlib import Path
import re
from sys import argv

import fitz
from check_hu import checked, contrasts
from check_hu_roles import read

TERM = re.compile(r"\b[a-z]+(?:[-'][a-z]+)*\b")
PCT = re.compile(r"(\d+\.\d\d)%")
ONE = 10000


def paired(pages, width=6):
    """全文定位。无中心词表、页号或论点名。页间只比较两个局部候选。"""
    pairs, count = defaultdict(list), 0
    for n, p in pages.items():
        assert len(p.lower()) == len(p)
        w = list(TERM.finditer(p.lower()))
        count += len(w)
        for i in range(1, len(w)):
            for j in range(i+2, min(len(w), i+width+1)):
                x, y = w[i-1][0], w[j-1][0]
                if w[i][0] != w[j][0] or x == y:
                    continue
                between = {m[0] for m in w[i+1:j-1]} & {"and", "or"}
                key = (w[i][0], *sorted([x, y]))
                pairs[key].append((n, w[i-1].start(), w[j-1].start(), between))
    chosen = {k: v for k, v in pairs.items()
              if any(t[-1] == {"and"} and u[-1] == {"or"} and t[0] != u[0]
                     for t in v for u in v)}
    return count, len(pairs), sum(map(len, pairs.values())), chosen


def check_pairs(pages):
    key = ("account", "self-binding", "valence")
    for d in (4, 5, 6, 12):
        n, types, total, found = paired(pages, d)
        print("跨度、词数、配法、实例、提议", d, n, types, total, found)
        if d == 6:
            assert (n, types, total) == (8332, 458, 558)
        assert found == ({} if d == 4 else
                         {key: [(5, 1270, 1290, {"and"}), (8, 854, 880, {"or"})]})
    for before, after, expected in [
        ("valence account and self-binding account",
         "valence account as well as self-binding account", False),
        ("valence account and self-binding account",
         "valence account and self-binding", False),
        ("valence account and self-binding account",
         "self-binding account and valence account", True),
        ("valence account or by the self-binding account",
         "valence account or by the rival self-binding account", True),
    ]:
        edited = {i: p.replace(before, after) for i, p in pages.items()}
        assert sum(p.count(before) for p in pages.values()) == 1
        assert (key in paired(edited)[-1]) == expected


def interval(p, q, r, a=None, b=None, t=None, one=ONE):
    """Pr(X>0), Pr(-Y>0), Pr(X-Y>0)，后三项可选，门槛统一换成同一正数。"""
    if not all(0 <= x <= one for x in (p, q, r)):
        return None
    lo, hi = max(0, p+q-one), min(p, q, r, p+q-r)
    if a is not None:
        if not (0 <= a <= p and 0 <= b <= q and 0 <= t <= min(r, p+b, q+a)):
            return None
        lo, hi = max(lo, t-a-b), min(hi, t+p-a, t+q-b)
    return (lo, hi) if lo <= hi else None


def make_rows(values, u):
    """按证明构造点质量。X 与 -Y 用 δ/4 作单位，所有非零支点避开边界。"""
    p, q, r, a, b, t = values
    i, j = max(0, a-p+u), max(0, b-q+u)
    weights = defaultdict(int)
    weights[-2, -2] += ONE-p-q+u
    weights[6, 6] += min(i, j)
    weights[6, 1] += max(0, i-j)
    weights[1, 6] += max(0, j-i)
    both_low = u-max(i, j)
    more = min(t-max(i, j), both_low)
    weights[3, 3] += more
    weights[1, 1] += both_low-more
    high, mid = t-max(i, j)-more, r-u-(t-max(i, j)-more)
    for swap, h in [(False, a-i), (True, b-j)]:
        point = lambda x, y: (y, x) if swap else (x, y)
        use = min(high, h)
        weights[point(6, -1)] += use
        high -= use
        extra = min(mid, h-use)
        weights[point(6, -3)] += extra
        weights[point(6, -7)] += h-use-extra
        mid -= extra
    for swap, low in [(False, p-u-a+i), (True, q-u-b+j)]:
        use = min(mid, low)
        weights[(-1, 2) if swap else (2, -1)] += use
        weights[(-3, 2) if swap else (2, -3)] += low-use
        mid -= use
    assert high == mid == 0
    assert min(weights.values()) >= 0 and sum(weights.values()) == ONE
    obs = [sum(w for (x, y), w in weights.items() if (x, y, x+y)[k] > d)
           for d in (0, 4) for k in range(3)]
    assert obs == list(values)
    assert sum(w for (x, y), w in weights.items() if x > 0 and y > 0) == u
    return {k: w for k, w in weights.items() if w}


def reports(pages):
    # 以下指定字符是独立于名称提议的原文复核。绝不称为自动发现数值角色。
    stats = {k: {m.start(): int(m[1].replace(".", "")) for m in PCT.finditer(p)}
             for k, p in pages.items()}
    names = [
        [(21, 366, 417), (21, 836, 887), (19, 2094, 2142)],
        [(22, 445, 489), (22, 815, 859), (22, 992, 1036)],
        [(22, 1436, 1487), (22, 1799, 1850), (22, 1968, 2019)]]
    vals = []
    for triples in names:
        v = tuple(stats[n][row[j]] for j in range(2) for n, *row in triples)
        vals.append(v)
    assert vals == [(9887, 9216, 9605, 9887, 9215, 9605),
                    (8160, 8903, 9288, 6433, 7138, 8508),
                    (9455, 9300, 9490, 9450, 9283, 9488)]
    for v in vals:
        lo, hi = interval(*v[:3])
        assert interval(*v) == (lo, hi)
        # 端点都能构造，任意混合保持边际。只核六个概率，不核中位数或 HDI。
        for u in (lo, hi):
            make_rows(v, u)
        # 独立允许百分数±0.005 个百分点。只取三个方向量，闭区间外包。
        corners = []
        for err in product((-1, 1), repeat=3):
            p, q, r = [2*k+e for k, e in zip(v, err)]
            a, b = interval(p, q, r, one=2*ONE)
            corners.append((a, b, r-b, r-a))
        print(v, "u", (lo, hi), "r−u", (v[2]-hi, v[2]-lo),
              "舍入，单位为两万分之一", [f(col) for f, col in zip((min, max, min, max), zip(*corners))])
    p, q, r, a, b, t = vals[0]
    w, ww = stats[21][521], stats[21][568]
    assert p+w-ONE-r == 147 and interval(p, w, r) is None
    for bad in [(w, q, r, ww, b, t), (p, q, w, a, b, ww)]:
        for u in interval(*bad):
            make_rows(bad, u)
    print("98.65% 替代 q 矛盾，替代 p 或 r 六个概率仍相容")
    for v, target in [((7000, 7000, 8000, 500, 500, 6000), (5000, 6000)),
                      ((7000, 7000, 8000, 6000, 6000, 3000), (4000, 4000))]:
        assert interval(*v[:3]) == (4000, 6000) and interval(*v) == target
        for u in target:
            make_rows(v, u)


def source(path):
    src = [""] + checked(path, 0).read_text(encoding="utf8").splitlines()
    assert src[113].strip() == "<!--" and src[127].strip() == "-->"
    assert "social categorization" in src[118] and "moral true self" in src[122]
    for i, s in [(929, "condition = 'Overall'"), (932, "bind_rows"),
                 (981, "M_Self_Good - M_Self_Neutral"), (983, "M_Other_Good - M_Other_Neutral"),
                 (985, "M_Self_Good - M_Other_Good"), (988, "diff_GN_M_S - diff_GN_M_O"),
                 (1089, "sexit(df_ms_m1_plot_rt_diff[,5:13])"), (1104, "98.65%")]:
        assert s in src[i]
    for i in (999, 1043, 1078):
        assert 'filter(condition == "Overall")' in src[i]
    for first, last, selection in [(1249, 1260, 1373), (1519, 1530, 1613)]:
        ops, selected = contrasts(src, first, last, selection)
        assert ops[selected[-1]] == tuple(selected[:2])
    print("已核对按组筛选的不同路径、选列和一段注释，未执行源码")


def tokens(pages, path):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(checked(path, 2)))
    for n, marks in {
        2: [(166, 168, "the latter")], 5: [(427, 429, "only occurred")],
        8: [(170, 181, "3a, 3b, and 6b")],
        15: [(427, 431, "valence effect alone"), (458, 460, "no interaction")],
        19: [(624, 630, "96.05%")],
        21: [(132, 138, "98.87%"), (203, 209, "98.65%"), (307, 313, "92.16%"),
             (446, 449, "These results suggested"), (457, 459, "not solely"),
             (474, 479, "self-relevance modulated"), (495, 497, "only when")],
        25: [(60, 63, "self-binding account"), (113, 116, "valence account"),
             (138, 143, "general positivity bias towards all"),
             (152, 158, "was not supported by the findings")],
        26: [(407, 410, "not prioritized"), (477, 480, "the effect persisted"),
             (499, 502, "indicating an implicit")],
        27: [(166, 170, "we did not claim")],
    }.items():
        offsets = tok.encode(pages[n], add_special_tokens=False).offsets
        for a, b, s in marks:
            text = pages[n][offsets[a][0]:offsets[b-1][1]].strip()
            assert s in text, (n, a, b, s, text)
    print("已核对页内位置，不运行模型")


if __name__ == "__main__":
    if not __debug__ or len(argv) not in (2, 3, 4):
        raise SystemExit("启用断言，依次给出成稿、可选写作源文件、可选分词器。")
    with fitz.open(checked(Path(argv[1]), 1)) as doc:
        pages, _, _ = read(doc)
    check_pairs(pages)
    reports(pages)
    if len(argv) > 2:
        source(Path(argv[2]))
    if len(argv) > 3:
        tokens(pages, Path(argv[3]))
