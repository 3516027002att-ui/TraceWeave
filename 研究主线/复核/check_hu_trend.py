"""复算同一开发稿六项概率对共同区分的约束。只读 PDF，不打分。
python -B check_hu_trend.py manuscript.pdf
"""
from decimal import Decimal
from itertools import permutations, product
from pathlib import Path
import re
from sys import argv

import fitz
from check_hu import checked
from check_hu_roles import read, RESULT, WORD, norm

# 只为这份稿件识别数值报告。把左栏行号按版面坐标取出，限单独成行者。
REPORT = re.compile(
    r"(-?\d+(?:\.\d+)?), 95% HDI \[[-.\d]+, [-.\d]+\]\) (?:and )?has an? "
    r"([\d.]+)% probability of being (positive|negative) "
    r"\(([<>]) 0\) and ([\d.]+)% of being significant \(\4 (-?0\.05)\)")


def observations(pdf):
    with fitz.open(checked(pdf, 1)) as doc:
        pages, terms, cuts = read(doc)
        gutters = {}
        for n, page in enumerate(doc, 1):
            nums = {w[4] for w in page.get_text("words") if w[0] < 65 and w[4].isdigit()}
            lines = page.get_text().splitlines(keepends=True)
            start = 0
            offsets = []
            for line in lines:
                word = line.strip()
                if word in nums:
                    i = len(norm(page.get_text()[:start])) + 1
                    assert pages[n][i:i+len(word)] == word
                    offsets.append((i, i+len(word)))
                start += len(line)
            gutters[n] = offsets
    groups = {}
    for n, p in pages.items():
        prev = 0
        for m in RESULT.finditer(p):
            tail = p[m.end():m.end()+230]
            for lo, hi in reversed(gutters[n]):
                if m.end() <= lo < m.end()+230:
                    tail = tail[:lo-m.end()] + tail[hi-m.end():]
            r = REPORT.match(norm(tail))
            if r:
                key = (m[1].lower(), n, sum(k <= m.start() for k in cuts[n]))
                assert (r[3] == "positive") == (r[4] == ">") == (r[6] == "0.05")
                groups.setdefault(key, []).append((
                    p[prev:m.start()], m.start(), r[1], r[4],
                    int(Decimal(r[2])*100), int(Decimal(r[5])*100)))
            prev = m.end()
    # 以前一步找到的固定条件为候选，试各段中恰好三项的同名报告。
    sets = {}
    for n, fixed, left, right in terms:
        sets.setdefault((n, left, right), []).append(fixed)
    matches = []
    for levels in sets.values():
        if len(levels) != 3:
            continue
        for key, rows in groups.items():
            if len(rows) != len(levels):
                continue
            out = {}
            for before, *row in rows:
                members = [m[0].lower() for m in WORD.finditer(before) if m[0].lower() in levels]
                if members:
                    out[members[-1]] = tuple(row)
            if set(out) == set(levels):
                print(key, out)
                matches.append([out[name] for name in levels])
    return matches


def comparable(rows, target, pooled=True, dims=(0, 1), rounded=False):
    # 闭区间外包。反向严格尾部最多为 1 - 原方向概率，不把并列强制归一。
    bounds = []
    for i, (_, _, sign, p, q) in enumerate(rows):
        def bound(x, digits):
            radius = (100 if digits == 0 else 1) if rounded else 0
            return max(0, 2*x-radius), min(20000, 2*x+radius)
        low, high = zip(bound(p, 0 if p == 10000 else 2), bound(q, 2))
        if i >= 3 and target is not None and sign != target:
            high = (20000-low[0],)*2
            low = (0, 0)
        bounds.append((low, high))
    return {(i, j) for i, (_, hi) in enumerate(bounds)
            for j, (lo, _) in enumerate(bounds)
            if (pooled or i//3 == j//3) and all(hi[k] <= lo[k] for k in dims)}


def options(edges, assignment=(0, 1, 2), anchor=None):
    # 只为三组核算。跨段要求相同结论时排除常数，给首段后允许次段先自由变化。
    valid = []
    for v in product((0, 1), repeat=3):
        if anchor is None and len(set(v)) == 1:
            continue
        y = (v if anchor is None else anchor) + tuple(v[k] for k in assignment)
        if all(y[i] <= y[j] for i, j in edges):
            valid.append("".join(map(str, v)))
    return valid


def check(rows):
    assert [x[0] for x in rows] == [457, 692, 874, 1213, 1469, 1706]
    assert [x[1] for x in rows] == ["0.14", "0.04", "0.10", "-55", "11", "5"]
    assert [x[2:] for x in rows] == [
        (">", 9235, 8180), (">", 6720, 4480), (">", 7703, 6462),
        ("<", 10000, 10000), (">", 9820, 9815), (">", 6945, 6927)]
    for target, expected in [(None, []), (">", []), ("<", ["100"])]:
        edges = comparable(rows, target)
        print("方向", target, "同一划分", options(edges),
              "给首段，推次段", options(edges, anchor=(1, 0, 0)),
              "段内比较", options(comparable(rows, target, False)))
        for rounded in (False, True):
            for dims in [(0,), (0, 1)]:
                assert options(comparable(rows, target, dims=dims, rounded=rounded)) == expected
        possible = {p: options(edges, p) for p in permutations(range(3)) if options(edges, p)}
        print("未给条件对应时还可能", possible)
        if target == "<":
            assert possible == {(0, 1, 2): ["100"], (0, 2, 1): ["100"]}
        if target is None:
            assert possible == {(0, 2, 1): ["101"], (2, 0, 1): ["101"]}
    assert options(comparable(rows, None, False)) == ["100"]
    assert options(comparable(rows, None), anchor=(1, 0, 0)) == ["110", "111"]
    assert options(comparable(rows, "<"), anchor=(1, 0, 0)) == ["100"]
    print("中性和不良两处方向冲突的概率下界，万分数",
          [rows[i][3]+rows[i+3][3]-10000 for i in (1, 2)])


if __name__ == "__main__":
    if not __debug__ or len(argv) != 2:
        raise SystemExit("启用断言，输入成稿 PDF 路径。")
    a, b = observations(Path(argv[1]))
    check(a+b)
