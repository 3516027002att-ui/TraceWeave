"""恢复 Synth 两表投影复核。复用原件读取和分组舍入算法，不接触模型权重。
python -B -X utf8 check_synth_projections.py 论文.pdf [tokenizer.json]
"""

from collections import Counter
from fractions import Fraction as F
from itertools import combinations, product
from pathlib import Path
import re
import sys

import fitz
from check_late_evidence import changes, pick, subsets, minimum


def project(row, group):
    return tuple(row[i] for i in sorted(group))


def missed(old, new, k, view=lambda x: x):
    n = len(view(next(iter(old))))
    columns = list(combinations(range(n), k))
    ok = [{project(view(x), g) for x in new} for g in columns]
    return {
        x
        for x in old - new
        if all(project(view(x), g) in col for g, col in zip(columns, ok, strict=True))
    }


def width(old, new):
    return next(k for k in range(len(next(iter(old))) + 1) if not missed(old, new, k))


def run(pdf, tk=None):
    v, p = pick(pdf, tk)
    if tk:
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(tk))
        from unicodedata import normalize

        with fitz.open(pdf) as source:
            t = " ".join(normalize("NFKC", source[7].get_text()).split())
        enc = tok.encode(t, add_special_tokens=False)
        digits = [
            t.index(".", m.start(1)) + 2
            for m in re.finditer(r"school\.[a-z.]+ (\d+\.\d+)", t)
        ]
        indices = [
            i for i, (a, b) in enumerate(enc.offsets) if any(a <= j < b for j in digits)
        ]
        assert indices == [293, 308, 320, 332, 345]
        print("百分位所在词号", indices, "词内只变一位")
    unit = F(1, 100)
    orig = tuple(int(x / unit) % 10 for x in v)
    assert orig == (8, 4, 5, 2, 7)
    ok, profiles = changes(v, p, unit)
    assert (ok, profiles) == changes(v, p, unit, F(0))
    assert [len(s) for s in profiles] == [32, 31, 21, 17, 8]
    for loss in set(profiles[2]) - set(profiles[3]):
        assert {0, 2} <= loss
        assert minimum(
            {g for g in subsets(loss) if not any(g <= u <= loss for u in profiles[3])}
        ) == {frozenset([0, 2])}
    for scale in (1, 10, 10**6):
        _, prof = changes(v, p, F(1, scale))
        for x, y in zip(prof, prof[1:], strict=False):
            for loss in set(x) - set(y):
                assert all(
                    len(g) < 2
                    for g in minimum(
                        {g for g in subsets(loss) if not any(g <= u <= loss for u in y)}
                    )
                )

    def passed(row):
        diff = [x - y for x, y in zip(row, orig, strict=True)]
        return {
            j
            for j, delta in enumerate(diff[:3] + [sum(diff[3:])])
            if (sum(diff), delta) in ok[j]
        }

    # 只生成同时符合前两行的完整数字组。
    def rows():
        for k, a in ok[0]:
            for total, b in ok[1]:
                if k != total:
                    continue
                for c, d in product(range(10), repeat=2):
                    e = sum(orig) + k - (orig[0] + a) - (orig[1] + b) - c - d
                    if 0 <= e < 10:
                        yield (orig[0] + a, orig[1] + b, c, d, e)

    start = set(rows())
    third = {x for x in start if 2 in passed(x)}
    fourth = {x for x in start if 3 in passed(x)}
    both = third & fourth
    assert list(map(len, (start, third, fourth, both))) == [1644, 230, 220, 140]
    for s, t in ((start, 2), (third, 3), (both, 4)):
        assert (
            Counter(frozenset(i for i in range(5) if row[i] != orig[i]) for row in s)
            == profiles[t]
        )
    assert len(missed(start, third, 1)) == 182
    bad = missed(start, third, 2)
    assert bad == {(8, 3, 5, u, 8 - u) for u in range(9)}
    for x in bad:
        reject = {
            g
            for g in subsets(range(5))
            if not any(project(y, g) == project(x, g) for y in third)
        }
        assert minimum(reject) == {frozenset([0, 3, 4]), frozenset([1, 3, 4])}

    def widths(x, y, z, u):
        return width(x, y), width(y, u), width(x, z), width(z, u), width(x, u)

    a, b, c, d = [{r[:3] for r in s} for s in (start, third, fourth, both)]
    assert widths(start, third, fourth, both) == (3, 2, 2, 2, 2)
    assert widths(a, b, c, d) == (2, 2, 3, 2, 2)
    assert missed(a, c, 2) == {(8, lvl, 4) for lvl in (7, 8, 9)}
    for s in ["87509", "80409", "97409"]:
        x = tuple(map(int, s))
        assert (
            x in fourth
            and sum(i == j for i, j in zip(x[:3], (8, 7, 4), strict=True)) == 2
        )
    assert tuple(map(int, "83517")) in bad
    for s in ("83527", "83418", "97517", "97527", "83427"):
        assert tuple(map(int, s)) in third
    assert tuple(map(int, "97427")) in start - third

    def fails(restrictions, which):
        # 固定合计以后逐组相交，再检查组和是否能拼回合计。
        for k in range(-sum(orig), 46 - sum(orig)):
            totals = {0}
            for j, group in enumerate(((0,), (1,), (2,), (3, 4))):
                choices = [
                    (restrictions[i],) if i in restrictions else range(10)
                    for i in group
                ]
                t = {sum(r) - sum(orig[i] for i in group) for r in product(*choices)}
                totals = {
                    z + h
                    for z in totals
                    for h in t
                    if j not in which or (k, h) in ok[j]
                }
            if k in totals:
                return False
        return True

    for clue, terms in [
        ({1: 3, 3: 1, 4: 7}, {0, 1, 2}),
        ({1: 3, 3: 1, 4: 7}, {2, 3}),
        ({3: 1, 4: 7}, {0, 3}),
    ]:
        assert fails(clue, terms)
        assert all(
            not fails({j: val for j, val in clue.items() if j != i}, terms)
            for i in clue
        )
        assert all(not fails(clue, terms - {j}) for j in terms)
    for i, s in enumerate(["97517", "83427", "83418", "93417", "83417", "83517"]):
        x = tuple(map(int, s))
        vals = [x[1] == 3, x[3] == 1, x[4] == 7] + [j in passed(x) for j in range(3)]
        assert [k for k, y in enumerate(vals) if not y] == [i]

    valid_by_stage = []
    for stage, target, want in (
        ("前三行", third, ["ad", "ae", "de"]),
        ("完整后表", both, ["ab", "de"]),
    ):
        valid = []
        for i, j in combinations(range(5), 2):

            def view(x):
                return (x[i] + x[j],) + tuple(
                    v for h, v in enumerate(x) if h not in (i, j)
                )

            if not missed(start, target, 2, view):
                valid.append("abcde"[i] + "abcde"[j])
        print(stage, "合并可行", valid)
        assert valid == want
        valid_by_stage.append(set(valid))
    assert set.intersection(*valid_by_stage) == {"de"}
    candidates = [
        [
            sorted(g)
            for g in subsets(range(5))
            if g and abs(100 * sum(v[i] for i in g) / sum(v) - q) < F(1, 2000)
        ]
        for q in p
    ]
    assert candidates == [[[0]], [[1]], [[2]], [[3, 4]]]
    print(
        "完整 / 可见前三位的宽度",
        widths(start, third, fourth, both),
        widths(a, b, c, d),
    )
    print("两两检查漏放", len(bad), "六份见证、改动范围和按原数验式通过")


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) not in (2, 3):
        raise SystemExit(__doc__)
    run(*map(Path, sys.argv[1:]))
