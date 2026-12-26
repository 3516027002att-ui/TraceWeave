"""对照论文第 7 页图 2 与附录 B。探索性复核，无图形修复或重绘。
python -B -X utf8 check_fine_graph.py fine.pdf
"""

import re
from hashlib import sha256
from itertools import groupby
from pathlib import Path
from statistics import linear_regression, mean, median
from sys import argv

import fitz

from check_fine_anova import predict, table


def pixels(path):
    with fitz.open(path) as doc:
        assert [im[0] for im in doc[6].get_images()] == [26, 27]
        bitmap = fitz.Pixmap(doc, 27)
        assert (bitmap.width, bitmap.height, bitmap.n) == (1350, 657, 1)
        p = bitmap.samples
    assert sha256(p).hexdigest() == (
        "3ef6296b8338543f3a3c69cb8631bc6f62eb549b4c72061db5995914ecd4959c"
    )
    return p


def calibrate(p):
    # 横轴周次在 1 和 20 两端的刻度间等距。纵轴六个刻度逐个核原行。
    def n(y):
        return p[1350 * y + 83 : 1350 * y + 95].count(0)

    assert all(p[583 * 1350 + x] == 0 for x in [89, 1334])
    assert all(n(y) >= 11 for y in [581, 582, 468, 469, 355, 356, 242, 128])
    assert [x for x in range(83, 95) if p[1350 * 13 + x] == 0] == [86, 87, 91, 92]
    marks = [581.5, 468.5, 355.5, 242, 128, 13]
    fit = linear_regression([i / 20 for i in range(6)], marks)
    assert (
        max(abs(fit.intercept + i * fit.slope / 20 - y) for i, y in enumerate(marks))
        < 1.1
    )
    print("刻度拟合", fit)
    return fit


def column(i):
    return round(89 + i * (1334 - 89) / 19)


def dense_bands(p, i, cut):
    """不读周表。找处理组的实心菱形。交叉符号干扰时可能缺失或偏移。"""
    x = column(i)

    def dark(a, y):
        return sum(
            p[1350 * (y + b) + a - 8 + abs(b) : 1350 * (y + b) + a + 9 - abs(b)].count(
                0
            )
            for b in range(-8, 9)
        )

    ok = []
    for y in range(30, 571):
        if p[1350 * y + x - 5 : 1350 * y + x + 6].count(0) < 6:
            continue
        if max(dark(a, y) for a in range(x - 2, x + 3)) >= cut * 145:
            ok.append(y)
    return [
        mean(y for _, y in g)
        for _, g in groupby(enumerate(ok), lambda pair: pair[0] - pair[1])
    ]


def coords(sizes, values, axis, middle=median):
    per_day = [x / (5 * n) for n, x in zip(sizes, values, strict=True)]
    a, b = axis
    return [b + a * f(per_day) for f in (max, middle, min)]


def empty(p, ns, ws, axis, rough=False):
    # 只数全白的窗口。出现墨点不能说明找到了正确系列。
    out = []
    for i, values in enumerate(zip(*ws, strict=True)):
        x = round(88.5 + 1245 * i / 19) if rough else column(i)
        for j, v in enumerate(coords(ns, values, axis)):
            if all(
                p[1350 * y + x - 4 : 1350 * y + x + 5].count(0) == 0
                for y in range(round(v) - 7, round(v) + 8)
            ):
                out.append((i + 1, j))
    return out


def check(path):
    pages, ns, weekly = table(path)
    assert "To strengthen this observation" in pages[6]
    p = pixels(path)
    fit = calibrate(p)
    original = ns[:6]
    alternative = ns[:5] + [38]
    weeks = list(zip(*weekly[:6], strict=True))
    for rough, axis in [(True, (-2274, 582)), (False, fit)]:
        n0, n1 = [
            len(empty(p, x, weekly[:6], axis, rough)) for x in (original, alternative)
        ]
        print("粗坐标" if rough else "刻度坐标", "空白窗口数", n0, n1)
        assert n0 == (11 if rough else 8) and n1 == 0
    assert not empty(p, ns[6:], weekly[6:], fit)

    def score(s, middle=median):
        errs = [
            abs(t - v)
            for i in full
            for t, v in zip(bands[i], coords(s, weeks[i], fit, middle), strict=True)
        ]
        return max(errs), mean(errs), sum(v > 3 for v in errs)

    for cut in (0.85, 0.90, 0.95):
        bands = [dense_bands(p, i, cut) for i in range(20)]
        full = [i for i, y in enumerate(bands) if len(y) == 3]
        trials = [
            (score(original[:j] + [v] + original[j + 1 :]), j + 1, v)
            for j in range(6)
            for v in range(20, 46)
        ]
        for index in (0, 1):
            best = min(r[0][index] for r in trials)
            assert [(j, v) for s, j, v in trials if s[index] == best] == [(6, 38)]
        print(
            "密度",
            cut,
            "周次",
            [i + 1 for i in full],
            "原表",
            score(original),
            "替代",
            score(alternative),
        )
        if cut == 0.90:
            assert (
                len(full) == 12
                and score(original)[2] == 14
                and score(alternative)[2] == 0
            )
            assert (
                bands[9] == [328, 441] and bands[18][1] == 331 and bands[19][2] == 426.5
            )
            for i, j in ((9, 0), (18, 1), (19, 2)):
                print(
                    "周次",
                    i + 1,
                    "图中候选纵坐标",
                    bands[i][j],
                    "两版计算",
                    [coords(s, weeks[i], fit)[j] for s in (original, alternative)],
                )
            for n in (37, 38, 39):
                print("只替换第6园", n, score(ns[:5] + [n]))
            same = min((score([n] * 6), n) for n in range(20, 46))
            print(
                "同分母最佳",
                same,
                "中间换均值",
                score(original, mean),
                score(alternative, mean),
            )
            assert (
                min(same[0][0], score(original, mean)[0], score(alternative, mean)[0])
                > 10
            )
    refs = [
        float(v)
        for v in re.findall(r"F\(\d+, \d+\) 5 ([.0-9]+),", " ".join(pages[15:17]))
    ]
    assert len(refs) == 20
    for s, expected in [(original, 0), (alternative, 17)]:
        stats = predict(s + ns[6:], weekly)
        bad = [
            a[0]
            for a, y in zip(stats, refs, strict=True)
            if f"{a[-1]:.2f}" != f"{y:.2f}"
        ]
        assert len(bad) == expected
        print("第6园分母", s[-1], "与印刷 F 不同的项目", len(bad), bad)
    print("只检查指定读法与印刷结果，不据此断言实际人数或当年如何制图。")


if __name__ == "__main__":
    if not __debug__ or len(argv) != 2:
        raise SystemExit("用法  python -B -X utf8 check_fine_graph.py fine.pdf")
    check(Path(argv[1]))
