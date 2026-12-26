"""读过原文之后的诊断，不能补记为首次发现。不加载模型权重。
python -B -X utf8 check_rate_roles.py [text.json | --notebook notebook.ipynb --rules truth_tables.py] [--tok tokenizer.json]
不给正文时仍能复算匿名表、舍入界与分叉。
"""

import argparse
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import permutations, product
from hashlib import sha256
from pathlib import Path
import json
import re
from check_two_uses import DOC, PAIRS, ROOT, TOK, checked, compact, load_notebook, table


@dataclass(frozen=True)
class Entry:
    p: int
    start: int
    num: F
    half: F
    sign: int


def entries(ps):
    found = []
    for p, s in enumerate(ps):
        for m in re.finditer(r"(?<![\d.])(\d+(?:\.\d+)?)\s*%", s):
            v = m[1]
            scale = len(v.partition(".")[2])
            a = s[: m.start()].lower().rstrip()
            b = s[m.end() :].lower().lstrip()
            sign = (
                -1
                if re.match(r"less\b", b)
                else int(bool(re.match(r"more\b", b) or re.search(r"\bby$", a)))
            )
            found.append(Entry(p, m.start(), F(v), F(1, 2 * 10**scale), sign))
    return found


def triples(ps, interval=False, exclude_changes=False):
    """先不看顺序和语义。符号词只区分目标。各印刷值用开区间，避开恰好半格。"""
    terms = entries(ps)
    accepted = set()
    for c in terms:
        if not c.sign:
            continue
        goal = 1 + c.sign * c.num / 100
        for x, y in permutations(terms, 2):
            if c in (x, y) or (exclude_changes and (x.sign or y.sign)):
                continue
            dx, dy = (x.half, y.half) if interval else (0, 0)
            assert y.num > dy
            if (x.num - dx) / (y.num + dy) < goal + c.half / 100 and (x.num + dx) / (
                y.num - dy
            ) > goal - c.half / 100:
                accepted.add((c.p, x.p, y.p))
    return accepted


def adjacent(ps, threshold=4):
    # 只提议一个统计名到两个分组值的接法。局部词序颠倒不取消同一个短语。
    seeds = []
    for p, s in enumerate(ps):
        for m in re.finditer(r"\b(true|false)\s+(positive|negative)\s+rate\b", s, re.I):
            predicted = int(m[2].lower() == "positive")
            actual = predicted ^ int(m[1].lower() == "false")
            seeds.append((p, actual, predicted))
    anchors = []
    for goal, left, right in sorted(triples(ps, True, True)):
        for start, actual, predicted in seeds:
            block = [start, goal, left, right]
            if max(block) - min(block) >= threshold or len(set(block)) < 4:
                continue
            if not all(
                re.search(r"\b(?:higher|lower)\b", ps[q], re.I) for q in (left, right)
            ):
                continue
            rec = re.search(
                r"\b(higher|lower) score and (not|then) go on to commit\b",
                ps[goal],
                re.I,
            )
            status = "未覆盖"
            if rec:
                event = int(rec[2].lower() == "then"), int(rec[1].lower() == "higher")
                status = "相合" if event == (actual, predicted) else "冲突"
            anchors.append((start, left, right, goal, status))
    return anchors


def ratio_table():
    src = json.loads(
        checked(
            ROOT / "独立复算" / "input.json",
            "4638c2baa58ff500bdf7c8f12e0d490bd8356a47a8ce98fe9d47260dc17ecd12",
        )
    )["cells"]

    def pair(i, j):
        return tuple(table(src[str(k)]["output"]) for k in (i, j))

    ratios = {}
    for i, j in PAIRS:
        x, y = pair(i, j)
        for k in range(4):
            row = (0, 1) if k < 2 else (2, 3)
            column = (0, 2) if k % 2 == 0 else (1, 3)
            for name, group in (("实际", row), ("全组", range(4)), ("预测", column)):
                rate = F(
                    x[k] * sum(y[b] for b in group), y[k] * sum(x[b] for b in group)
                )
                for direction, q in enumerate((rate, 1 / rate)):
                    ratios[i, k, name, direction] = 100 * (q - 1)
    assert len(ratios) == 72
    assert [k for k, v in ratios.items() if round(v) == 91] == [(75, 1, "实际", 0)]
    assert not [k for k, v in ratios.items() if round(v, 1) == F("70.4")]
    print("72 种受限比较中高 91% 的一个解释，70.4% 无精确近舍命中")
    print(
        "普通再犯，按实际行，TN FP FN TP",
        [round(float(ratios[75, k, "实际", 0]), 4) for k in range(4)],
    )
    return pair(75, 77)


def overall(x, y):
    # 总体四格来自 c71，完整原件模式另核。读者改动不代表真实数据。
    total = (2681, 1282, 1216, 2035)
    residual = [c - a - b for a, b, c in zip(x, y, total, strict=True)]
    assert residual == [552, 128, 223, 161]
    a, b = F("44.85"), F("23.45")
    left = -residual[1]
    right = residual[0]

    def base(t):
        return round(F(100 * (1282 + t), 3963), 2)

    def printed(t, k):
        z = base(t)
        return round(100 * (round(a / z, k) / round(b / z, k) - 1))

    def keep(t):
        return b < base(t) < a

    assert (left, right) == (-128, 552)
    assert keep(left) and keep(495) and not keep(496)
    # 只允许两组数各自仍然高于、低于总体的情形。若放松该条件，应另查。
    domain = range(left, 496)
    assert len(domain) == 624 and all(
        keep(t) and (a / base(t)) / (b / base(t)) == a / b for t in domain
    )
    assert all(printed(0, k) == 91 for k in (3, 4))
    violations = [t for t in domain if printed(t, 3) != 91]
    assert violations == [397] and all(printed(t, 4) == 91 for t in domain)
    # 先按精度给不依赖枚举的保证。
    for k in (3, 4):
        e = base(495) * F(1, 2 * 10**k)
        lo, hi = 100 * ((a - e) / (b + e) - 1), 100 * ((a + e) / (b - e) - 1)
        assert F("90.5") < lo < F("91.5")
        assert (hi < F("91.5")) == (k == 4)
        print("中间保留位数", k, "上下界", float(lo), float(hi))
    print(
        "总体值的合法偏移",
        left,
        495,
        "三位首次分开",
        min(violations, key=abs),
        "共",
        len(violations),
        "四位全部相容",
    )
    print(
        "t=397",
        base(397),
        round(a / base(397), 3),
        round(b / base(397), 3),
        printed(397, 3),
    )


def split_sides(x, y):
    """两项独立改写仅涉及匿名汇总，读者构造。类别顺序为实际行、全组、预测列。"""
    rest = (552, 128, 223, 161)
    total = tuple(sum(row) for row in zip(x, y, rest, strict=True))

    def move(a, t):
        tn, fp, fn, tp = a
        return (tn + t, fp, fn, tp - t)

    def versions(t, u):
        rows = (move(x, t), move(y, u), move(rest, -t - u))
        assert all(min(z) >= 0 for z in rows)
        assert [sum(z) for z in rows] == list(map(sum, [x, y, rest]))
        assert tuple(map(sum, zip(*rows, strict=True))) == total
        return rows[:2]

    def ratio(a, b, j):
        def den(z):
            tn, fp, fn, tp = z
            return (tn + fp, sum(z), tp + fp) if j == 1 else (tp + fn, sum(z), tn + fn)

        # 两侧分别选择口径，键固定先 B 再 W。假阴性方向取倒数。
        pairs = {}
        for i, k in product(range(3), repeat=2):
            q = F(a[j] * den(b)[k], b[j] * den(a)[i])
            pairs[i, k] = 100 * ((q if j == 1 else 1 / q) - 1)
        return pairs

    def signs(t, u, j, digits=None):
        rows = [
            ratio(*versions(left, right), j) for left, right in ((0, 0), (t, 0), (0, u))
        ]

        def fmt(a):
            return round(a, digits) if digits is not None else a

        def sign(a, b):
            return (fmt(a) > fmt(b)) - (fmt(a) < fmt(b))

        return {
            key: tuple(sign(z[key], base) for z in rows[1:])
            for key, base in rows[0].items()
        }

    expected = {(i, k): (i - 1, 1 - k) for i, k in product(range(3), repeat=2)}
    for j in (1, 2):
        assert signs(1, 1, j) == expected
        # 没有第三部分接收变化，固定两组汇总，只改 t,-t 时至少三项同向。
        before = ratio(x, y, j)
        after = ratio(*versions(1, -1), j)
        assert all(after[p] < before[p] for p in ((0, 0), (0, 1), (1, 0)))
        for digits in (0, 1):
            # 逐侧单调，一旦全分开，以后加大同向幅度也不会重新重合。
            t = next(i for i in range(1, 30) if signs(i, i, j, digits) == expected)
            assert t == ((22, 22) if digits == 0 else (2, 3))[j - 1]
            assert len(set(signs(t - 1, t - 1, j, digits).values())) < 9
            print(
                "FP" if j == 1 else "FN", "增幅小数位", digits, "同向等步长首次分全", t
            )
        assert len(set(signs(21, 21, j, 0).values())) == 8
        for t, u in ((0, 0), (22, 0), (0, 22)):
            r = ratio(*versions(t, u), j)
            print(
                "计数偏移",
                t,
                u,
                "同口径增幅",
                *[round(float(r[k, k]), 4) for k in range(3)],
            )


def compare_text(ps, tok_file):
    terms = entries(ps)
    assert len(terms) == 13 and sum(bool(e.sign) for e in terms) == 6
    baseline = {(6, 18, 22), (24, 22, 23)}
    assert triples(ps) == baseline
    assert triples(ps, True) == baseline | {(6, 24, 29), (24, 6, 23), (25, 10, 6)}
    assert triples(ps, True, True) == baseline
    assert adjacent(ps) == [(21, 22, 23, 24, "相合")]
    print(
        "正文百分数 13，增幅目标 6，点值/区间/排除增幅作分子分母后",
        *[sorted(t) for t in [triples(ps), triples(ps, True), triples(ps, True, True)]],
    )
    if tok_file:
        from tokenizers import Tokenizer

        checked(tok_file, TOK)
        tok = Tokenizer.from_file(str(tok_file))

    def changed(q):
        if not tok_file:
            return None

        def ids(z):
            return tok.encode("\n".join(z), add_special_tokens=False).ids

        return [
            i for i, (x, y) in enumerate(zip(ids(ps), ids(q), strict=True)) if x != y
        ]

    for first, second in product((False, True), repeat=2):
        q = list(ps)
        if first:
            q[21] = q[21].replace("false positive rate", "true positive rate")
        if second:
            q[24] = q[24].replace("not go on", "then go on")
        assert triples(q) == baseline
        assert adjacent(q) == [(21, 22, 23, 24, "相合" if first == second else "冲突")]
        indices = changed(q)
        if tok_file:
            assert indices == [i for i, yes in [(1066, first), (1127, second)] if yes]
        print("改动", int(first), int(second), indices, adjacent(q))
    q = list(ps)
    q[24] = q[24].replace("higher score and not", "lower score and not")
    assert triples(q) == baseline and adjacent(q) == [(21, 22, 23, 24, "冲突")]
    if tok_file:
        assert changed(q) == [1124]
    q = list(ps)
    q[24] = q[24].replace("91% more", "91% less")
    assert (24, 22, 23) not in triples(q)
    if tok_file:
        assert changed(q) == [1119]
    # 仅检查被指角色，不假设所有改写保留同样的自然语气。
    for order in [(24, 21, 22, 23), (21, 23, 22, 24)]:
        q = list(ps)
        q[21:25] = [ps[i] for i in order]
        rows = adjacent(q)
        assert [
            (order[a - 21], order[b - 21], order[c - 21], order[e - 21], s)
            for a, b, c, e, s in rows
        ] == [(21, 22, 23, 24, "相合")]
    # 改主语、承诺或改作另一种等义表达，局部程序会误过或漏报。
    for a, b, status in [
        ("black defendants", "white defendants", "相合"),
        ("Which means", "It is false that", "相合"),
        (
            "not go on to commit more crimes",
            "subsequently commit no further crimes",
            "未覆盖",
        ),
    ]:
        q = list(ps)
        q[24] = q[24].replace(a, b)
        assert q != ps and adjacent(q) == [(21, 22, 23, 24, status)]
    print("调序两次能找回，主体和外层否定各放过一次，局部改述一次未覆盖。")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("请保留断言")
    cli = argparse.ArgumentParser(description=__doc__)
    source = cli.add_mutually_exclusive_group()
    source.add_argument("text", nargs="?", type=Path)
    source.add_argument("--notebook", type=Path)
    cli.add_argument("--rules", type=Path)
    cli.add_argument("--tok", type=Path)
    args = cli.parse_args()
    if bool(args.notebook) != bool(args.rules):
        cli.error("--notebook 与 --rules 必须同时指定")
    if args.tok and not (args.text or args.notebook):
        cli.error("词位检查须提供正文或笔记和统计源码")
    pair = ratio_table()
    overall(*pair)
    split_sides(*pair)
    if args.text:
        pars = json.loads(args.text.read_bytes())
        assert sha256(compact(pars)).hexdigest() == DOC
        compare_text(pars, args.tok)
    elif args.notebook:
        pars, cells = load_notebook(args.notebook, args.rules)
        assert table(cells[71][1]) == (2681, 1282, 1216, 2035)
        assert tuple(table(cells[i][1]) for i in PAIRS[0]) == pair
        compare_text(pars, args.tok)
