"""用已公布的周表复算 A Fine Is a Price 附录 B 的 20 个 F，不推断实际日记录。
python -B -X utf8 check_fine_anova.py fine.pdf
只依赖标准库和同目录的 PDF 读取代码。试算用的比较口径已见过原文。
"""

from itertools import combinations
from math import asin, isclose, sqrt
from pathlib import Path
import re
from statistics import mean
from sys import argv

from check_fine import records
from check_hidden_windows import numeric_tables
from trace_address import read


def table(path):
    pages = read(path)
    _, weekly = records(path)
    (raw,) = [
        rows
        for _, _, _, rows in numeric_tables(pages)
        if len(rows) == 10 and len(rows[0]) == 22
    ]
    assert [list(map(int, row[2:])) for row in raw] == weekly
    sizes = [int(row[1]) for row in raw]
    assert sizes == [37, 35, 35, 34, 33, 28, 35, 34, 34, 32]
    assert weekly[2][3] == 9 and "nine cases" in pages[4]
    assert "5/4 times the actual number" in pages[3]
    return pages, sizes, weekly


def cols(y):
    return [mean(c) for c in zip(*y, strict=True)]


def baseline(y, group_equal):
    y = [row[:4] for row in y]
    a = [mean(row) for row in y]
    b = cols(y)
    u = mean(a)
    group = [0] * 6 + [1] * 4
    g = [mean(a[:6]), mean(a[6:])]
    c = [cols(y[:6]), cols(y[6:])]
    mse = (
        sum(
            (v - a[i] - c[group[i]][j] + g[group[i]]) ** 2
            for i, row in enumerate(y)
            for j, v in enumerate(row)
        )
        / 24
    )
    within = 4 * sum((v - g[group[i]]) ** 2 for i, v in enumerate(a)) / 8
    if group_equal:
        # 两组均值各取 1/2。每个园等权时的竞争读法列在下方。
        weight = 4 / (1 / 6 + 1 / 4)
        week = weight * sum(
            ((c[0][j] + c[1][j] - g[0] - g[1]) / 2) ** 2 for j in range(4)
        )
    else:
        week = 10 * sum((v - u) ** 2 for v in b)
    interact = sum((c[t][j] - g[t] - b[j] + u) ** 2 for t in group for j in range(4))
    yield "罚前组", 1, 8, 4 * sum((g[t] - u) ** 2 for t in group) / within
    yield "罚前组内园", 8, 24, within / mse
    yield "罚前周", 3, 24, week / (3 * mse)
    yield "罚前组×周", 3, 24, interact / (3 * mse)


def control(y):
    a = [mean(row) for row in y]
    b = cols(y)
    u = mean(a)
    mse = (
        sum(
            (v - a[i] - b[j] + u) ** 2
            for i, row in enumerate(y)
            for j, v in enumerate(row)
        )
        / 57
    )
    yield "对照园", 3, 57, 20 * sum((v - u) ** 2 for v in a) / (3 * mse)
    yield "对照周", 19, 57, 4 * sum((v - u) ** 2 for v in b) / (19 * mse)


def treated(y):
    a = [mean(row) for row in y]
    b = cols(y)
    u = mean(a)
    g = [mean(b[j : j + 4]) for j in range(0, 20, 4)]
    c = [[mean(r[j : j + 4]) for j in range(0, 20, 4)] for r in y]
    mse = (
        sum(
            (v - c[i][j // 4] - b[j] + g[j // 4]) ** 2
            for i, row in enumerate(y)
            for j, v in enumerate(row)
        )
        / 75
    )
    overall = 24 * sum((v - u) ** 2 for v in g) / (4 * mse)
    yield "时段", 4, 75, overall
    tests = []
    for i, j in combinations(range(5), 2):
        f = 12 * (g[i] - g[j]) ** 2 / mse
        tests.append(f)
        yield f"时段{i + 1}-{j + 1}", 1, 75, f
    assert isclose(mean(tests), overall, abs_tol=1e-10)
    yield "处理园", 5, 75, 20 * sum((v - u) ** 2 for v in a) / (5 * mse)
    yield (
        "段内周",
        15,
        75,
        6 * sum((v - g[j // 4]) ** 2 for j, v in enumerate(b)) / (15 * mse),
    )
    interaction = sum(
        (v - a[i] - g[j] + u) ** 2 for i, r in enumerate(c) for j, v in enumerate(r)
    )
    yield "园×时段", 20, 75, 4 * interaction / (20 * mse)


def predict(
    sizes, weekly, group_equal=True, transform=lambda x, n: asin(sqrt(x / (5 * n)))
):
    y = [[transform(x, n) for x in row] for n, row in zip(sizes, weekly, strict=True)]
    return [*baseline(y, group_equal), *control(y[6:]), *treated(y[:6])]


def check(path):
    pages, sizes, weekly = table(path)
    text = " ".join(pages[15:17])
    assert "arcsine of square-root transformation of the daily percentage" in text
    # 此版本的 PDF 把等号提取成 5。按附录印刷顺序核对，不做最近值匹配。
    refs = [
        (int(d), int(e), float(x))
        for d, e, x in re.findall(r"F\((\d+), (\d+)\) 5 ([.0-9]+),", text)
    ]
    assert len(refs) == 20
    assert re.findall(r"Block (\d) versus block (\d)", text) == list(
        combinations("12345", 2)
    )
    exact = predict(sizes, weekly)
    for (label, d, e, f), (rd, re_, v) in zip(exact, refs, strict=True):
        assert (d, e) == (rd, re_) and f"{f:.2f}" == f"{v:.2f}", (label, f, v)
        print(f"{label}\tF({d},{e})\t{f:.8f}\t{v:.2f}")
    assert isclose(mean(v for _, _, v in refs[7:17]), 41.828)
    # 第二条实现由指定的执行模型用零和编码及 SVD 投影独立复算。
    # 以下是保留的首次输出，按论文列序重排，不用于生成任何计算步骤。
    projection = (
        0.65476694,
        5.94770618,
        0.67723435,
        0.78013590,
        33.82468677,
        1.03811828,
        41.82853675,
        15.51727998,
        83.44356724,
        112.30326261,
        97.35249238,
        26.99371040,
        44.33063497,
        35.13571596,
        2.13913532,
        0.53581171,
        0.53375694,
        25.22862936,
        2.90289142,
        0.87990431,
    )
    assert all(
        f"{x[-1]:.8f}" == f"{v:.8f}" for x, v in zip(exact, projection, strict=True)
    )
    for name, alt in [
        ("罚前周按园等权", predict(sizes, weekly, False)),
        ("全部按35名", predict([35] * 10, weekly)),
        ("仅每日比例", predict(sizes, weekly, transform=lambda x, n: x / (5 * n))),
        ("只取周人次", predict(sizes, weekly, transform=lambda x, n: x)),
    ]:
        bad = [
            (r[0], round(r[-1], 4))
            for r, (_, _, v) in zip(alt, refs, strict=True)
            if f"{r[-1]:.2f}" != f"{v:.2f}"
        ]
        if name == "罚前周按园等权":
            assert bad == [("罚前周", 0.4528)]
        print(name, "不同项数", len(bad), "最先出现的差别", bad[:1])
    print(
        "20 个自由度组合、F 的印刷值与投影复算通过。未复核 p 值、Duncan 检验或原始日记录。"
    )


if __name__ == "__main__":
    if len(argv) != 2:
        raise SystemExit("用法  python -B -X utf8 check_fine_anova.py fine.pdf")
    check(Path(argv[1]))
