"""用 Hu、Peng、Sui 的两次相邻修订查中间减式、后用、显示精度和后验中位数。
python -B -X utf8 check_revision_medians.py [--history DIR] [--pdf FILE --rmd FILE] [--tokenizer FILE]
DIR 下每个 openo1_445_八位提交号 目录中各放同版的 PDF 和 Rmd，命名同原仓库。
无参数只做有理数构造及舍入检查。不下载、不运行 R、不执行模型。
"""

from argparse import ArgumentParser
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
from pathlib import Path
import re
from statistics import median
from unicodedata import normalize

BASE = "Notebook_Pos_Self_Salience_APA"
DIGESTS = {
    "92994d24": (
        "8aea410e19bcfff282cb021c649a7360a785dd47142c8ce1308d14b335d43606",
        "33bfa4f01a30099379ecfc7578288e9cae980feb014a3f7231e35d003b5a0da1",
    ),
    "7e33284a": (
        "c6289bc34d0688521cb6dc52b69a06ebd3422552bc21c562bd5918c8b1048058",
        "2b3f6b3762c47dc8af402de0c5524f64d40d5a0e2df6c8de2b42b70f276fb20d",
    ),
    "b2794870": (
        "397106fc784ef6d602fda6a59135689ffa00e43bb4b0ea10ae0463f77d1cd898",
        "e2821a6cc1bd1d5c0e1151abbf985b274b47129fc32a6a10dd112849339c9d53",
    ),
    "cebc1c56": (
        "08c4660176c113518f4de73c85a2f9dc23bb06b53ba40666bf51296d1bb9734d",
        "fd71edd7413b61855578e20e0096660b8829cfb9f02b6235958da418038424de",
    ),
}

TARGET = re.compile(
    r"\bthe ([A-Za-z]+) between (?:the|these|those|theses)(?: two)? "
    r"([A-Za-z]+)\s*\(([A-Za-z]+)\s*=\s*(-?\d+(?:\.\d+)?)", re.I
)
LEAVES = [[int(i == j) for j in range(4)] for i in range(4)]
ROWS = LEAVES + [[1, -1, 0, 0], [0, 0, 1, -1], [1, -1, -1, 1]]
DEC = [641, 649, 733, 722, F("-7.87"), F("11.64"), F("-19.46")]
INT = [641, 649, 733, 722, -8, 12, -19]
LAST = [633, 647, 733, 713, -8, 12, -19]


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def plane(points):
    """在按横坐标排序的平面点上，构造不超过点数的最大奇数条直线。"""
    n = len(points)
    assert n and all(points[i][0] < points[i+1][0] for i in range(n-1))
    indices, lines = list(range(n)), []
    if n % 2 == 0:
        # 在下凸壳上从第 1 个点走到第 n 个，取一条从奇到偶的边，序号从一开始。
        i = 0
        while True:
            x, y = points[i]
            slope, j = min((F(points[k][1] - y, points[k][0] - x), k)
                           for k in range(i+1, n))
            intercept = y - slope * x
            assert all(intercept + slope * t <= z for t, z in points)
            if j % 2:
                break
            i = j
        indices.remove(i)
        indices.remove(j)
        lines.append((intercept, slope))
    steep = 1 + max([F(0)] + [
        abs(F(y - z, x - t)) for x, y in points for t, z in points if x != t
    ])
    for k, i in enumerate(indices):
        x, y = points[i]
        a = (-1) ** k * steep
        lines.append((y - a*x, a))
    assert len(lines) == n - (n % 2 == 0)
    for x, y in points:
        assert median([a + b*x for a, b in lines]) == y
    return lines


def sharp():
    # 仅用几个边界例，覆盖奇数、偶数、共线、跳过下壳第一条边、非等距横坐标。
    for n in range(1, 9):
        lines = plane([(j, (-1)**j) for j in range(n)])
        assert sum(any((a+b*j)*(a+b*(j+1)) < 0 for a, b in lines)
                   for j in range(n-1)) == n-1
    for y in ([0, 9, -2, 0], [1, 1, 1, 1], [2, 0, 1, 5, 4, 3]):
        plane([(i*i, v) for i, v in enumerate(y)])
    print("奇偶项的平面构造、交替符号下界与共线边界通过")


def make(vals):
    """每个取值是一个线性型的指定中位数。对七个不同方向选同一张平面。"""
    u, v = [3, 1, 2, 1], [-2, -2, -2, 1]
    assert all(dot(c, u) > 0 for c in ROWS)
    slope = [F(dot(c, v), dot(c, u)) for c in ROWS]
    assert len(set(slope)) == len(ROWS) == 7
    data = []
    for i, j in enumerate(sorted(range(7), key=slope.__getitem__)):
        c, center = ROWS[j], vals[:4]
        shift = F(vals[j] - dot(c, center), dot(c, c))
        start = [x + y * shift for x, y in zip(center, c, strict=True)]
        assert dot(c, start) == vals[j]
        direction = [(-1) ** i * (dot(u, c) * x - dot(v, c) * y)
                     for x, y in zip(v, u, strict=True)]
        other = [k for k in range(7) if k != j]
        scale = 1 + int(max(
            abs(F(vals[k] - dot(ROWS[k], start), dot(ROWS[k], direction)))
            for k in other
        ))
        row = [x + scale * y for x, y in zip(start, direction, strict=True)]
        assert min(row) > 0  # 三份实际目标的附加核查。一般定理不要求原量为正。
        data.append(row)
    for c, t in zip(ROWS, vals, strict=True):
        x = [dot(c, row) for row in data]
        assert median(x) == t and x.count(t) == 1
    print("指定七项", list(map(float, vals)))
    for row in data:
        print(" ", *[float(v) for v in row])


def arithmetic():
    sharp()
    for vals in (DEC, INT, LAST):
        make(vals)
        gap2 = vals[4] - vals[5] - vals[6]
        gap4 = dot(ROWS[6], vals[:4]) - vals[6]
        print("按两项及按四项直接算的有符号偏差", float(gap2), float(gap4))
    signs = [-1, 1, -1]
    fine, coarse = [-787, 1164, -1946], [-800, 1200, -1900]
    for choice in product((0, 1), repeat=3):
        vals = [fine[i] if k else coarse[i] for i, k in enumerate(choice)]
        gap = abs(vals[0] - vals[1] - vals[2])
        tol = sum(1 if k else 100 for k in choice)
        print("以百分之一毫秒作单位", choice, gap, tol / 2)
        assert (2 * gap > tol) == (sum(choice) == 3)
    assert [v % 10 for v in map(abs, fine)] == [7, 4, 6]
    assert min(abs(7 + 4 - 6 - 10 * k) for k in (0, 1)) == 5
    # 缺任一整项，改那一个数，即能令另外两项完全不动，保持符号及宽度。
    alt = [-782, 1159, -1951]
    for i, v in enumerate(alt):
        xs = fine.copy()
        xs[i] = v
        assert xs[0] - xs[1] == xs[2]
        assert all(x * y > 0 and len(str(x)) == len(str(y))
                   for x, y in zip(xs, fine, strict=True))
        assert signs[i] * v > 0
    # 整数的闭区间内有严格相容的数。
    assert F("-7.7") - F("11.6") == F("-19.3")
    assert [round(F(v)) for v in ("-7.7", "11.6", "-19.3")] == INT[-3:]


def candidates(text):
    """只要求后文出现指代式比较和一个括号读数。先提议，再核含义。"""
    out = []
    for m in TARGET.finditer(text):
        prev = list(re.finditer(
            r"\b([A-Za-z]+)\s*\(" + m[3] + r"\s*=\s*(-?\d+(?:\.\d+)?)",
            text[:m.start()], re.I))[-6:]
        names = [k[1].lower() for k in prev]
        ids = [i for i, w in enumerate(names) if w + "s" == m[2].lower()]
        out.append((m[1].lower(), m[2].lower(), m[3].lower(), m[4], names, ids,
                    [k[2] for k in prev]))
    return out


def manuscript(path, key, tk):
    import fitz

    with fitz.open(path) as doc:
        pages = [normalize("NFKC", p.get_text()) for p in doc]
    plain = " ".join(" ".join(pg.split()) for pg in pages)
    washed = " ".join(" ".join(t.strip() for t in pg.splitlines()[2:]
                               if not t.strip().isnumeric()) for pg in pages)
    washed = " ".join(washed.split())
    rows, raw = candidates(washed), candidates(plain)
    print(key, "清理前的目标与同名位置", [(t[3], t[5]) for t in raw])
    print(key, "去页头及数字单行后", [(t[3], t[5]) for t in rows])
    if key == "92994d24":
        assert not rows and "This effect was reversed" in washed
        return
    assert len(rows) == 2 and rows[0][5] == [] and rows[1][5] == [2, 5]
    assert rows[0][4][2] == rows[0][4][5] == "difference"
    head, obj, stat, end, names, ids, vals = rows[1]
    assert (head, obj, stat) == ("difference", "effects", "median")
    target = [F(vals[i]) for i in (0, 1, 3, 4, 2, 5)] + [F(end)]
    expect = DEC if key in ("7e33284a", "b2794870") else INT if key == "cebc1c56" else LAST
    assert target == expect
    if key == "cebc1c56":
        assert len(raw) == 2 and len(raw[1][5]) == 1
    if key == "latest":
        assert len(raw) == 1
    if key not in ("b2794870", "cebc1c56"):
        return
    decimal = key == "b2794870"
    result = washed.split("A similar pattern was found for RTs in matched trials.")[1]
    result = result.split("In experiment 4b,")[0]
    assert result.count("of being large") == (3 if decimal else 0)
    method = "as well as the difference between " + ("them" if decimal else "these differences")
    assert method in " ".join(pages[13].split())
    if not tk:
        return
    for j, checks in [
        (13, [(method, (419, 426) if decimal else (420, 428))]),
        (18, [("The difference between the effects", (311, 316) if decimal else (252, 257))]),
    ]:
        s = " ".join(pages[j].split())
        e = tk.encode(s, add_special_tokens=False)
        for word, (first, last) in checks:
            assert tk.decode(e.ids[first:last]).strip() == word
    intervals = [(60, 65), (226, 231), (319, 325)] if decimal else [(57, 59), (197, 199), (260, 263)]
    assert [tk.decode(e.ids[a:b]).strip() for a, b in intervals] == [vals[i] for i in ids] + [end]
    if decimal:
        assert [tk.decode(e.ids[k:k+1]) for k in (64, 230, 324)] == ["7", "4", "6"]
    print("页内数字位置", key, intervals)


def sources(paths):
    from check_hu import contrasts, INLINE

    block = None
    old, new = None, None
    for key, (_, path) in paths.items():
        src = [""] + path.read_text(encoding="utf8").splitlines()
        first, take, text = {
            "92994d24": (1818, None, 1916),
            "7e33284a": (1794, 1885, 1900),
            "b2794870": (1580, 1674, 1689),
            "cebc1c56": (1580, 1674, 1689),
            "latest": (1519, 1613, 1628),
        }[key]
        this = [v.strip() for v in src[first:first+12]]
        if block is None:
            block = this
        assert block == this
        if take:
            ops, inputs = contrasts(src, first, first + 11, take)
            assert inputs == ["diff_GN_S_RT_M", "diff_GN_O_RT_M", "diff_diff_GN_SO"]
            assert ops[inputs[2]] == tuple(inputs[:2])
            assert "sexit(df_exp4a_m1_plot_rt_diff_wide[" in src[take]
            assert "test_res_rt_4a" not in src[text]
            assert len(INLINE.findall(src[text])) == 12
        else:
            assert not any("sexit(df_exp4a_m1_plot_rt" in s for s in src)
            assert len(INLINE.findall(src[text])) == 18
        if key == "b2794870":
            old = src
        if key == "cebc1c56":
            new = src
        print("同形减式、选列、结果段", key, first + 9, take, text)
    if old and new:
        assert old[1442:1689] == new[1442:1689]
        assert INLINE.findall(old[1689]) == INLINE.findall(new[1689])
        assert old[1689].count("of being large") == 3 and "of being large" not in new[1689]
        freq = r"(\d+\.\d+)% (?:probability )?of being (?:positive|negative|significant)"
        assert re.findall(freq, old[1689]) == re.findall(freq, new[1689]) == [
            "94.55", "94.50", "93.00", "92.83", "94.90", "94.88"]


def main():
    parser = ArgumentParser(description=__doc__)
    for key in ("history", "pdf", "rmd", "tokenizer"):
        parser.add_argument("--" + key, type=Path)
    args = parser.parse_args()
    if not __debug__ or bool(args.pdf) != bool(args.rmd):
        parser.error("启用断言，同版 pdf 与 rmd 同时给出")
    arithmetic()
    if not any((args.history, args.pdf)):
        return
    tk = None
    if args.tokenizer:
        from tokenizers import Tokenizer
        from check_hu import checked
        tk = Tokenizer.from_file(str(checked(args.tokenizer, 2)))
    paths = {}
    if args.history:
        for key, digest in DIGESTS.items():
            root = args.history / ("openo1_445_" + key)
            files = tuple(root / (BASE + ext) for ext in (".pdf", ".rmd"))
            assert tuple(sha256(f.read_bytes()).hexdigest() for f in files) == digest
            paths[key] = files
    if args.pdf:
        from check_hu import checked
        paths["latest"] = (checked(args.pdf, 1), checked(args.rmd, 0))
    for key, (p, _) in paths.items():
        manuscript(p, key, tk)
    sources(paths)


if __name__ == "__main__":
    main()
