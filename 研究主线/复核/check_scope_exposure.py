"""从 JSS 的显式调用检查通用规则何时才可辨，另算限定改写下的极小取字。
python -B -X utf8 check_scope_exposure.py article.pdf example.R [tokenizer.json]
"""

from collections import Counter
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path
import sys

from check_synth_uses import R, audit, calls, scope, parse_years, vector


def cover(rows):
    edges = {frozenset([pool, pool | {t}]) for t, pool in rows}
    assert all(len(e) == 2 and len({len(p) % 2 for p in e}) == 2 for e in edges)
    vertices = set().union(*edges)
    for k in range(1, 4):
        solutions = [
            frozenset(z)
            for z in combinations(vertices, k)
            if all(e.intersection(z) for e in edges)
        ]
        if solutions:
            return edges, solutions
    raise ValueError("当前小例限于 3 张底表")


def profile(rows, keys):
    # 可交换的背景由 keys 给定。只核两边都有机会出现的成员。
    pairs = {}
    for i, j in combinations(range(len(rows)), 2):
        if keys[i] != keys[j]:
            continue
        a, b = rows[i], rows[j]
        residual = (a[1] ^ b[1]) - {a[0], b[0]}
        if residual:
            pairs[i, j] = residual
    return pairs


def fitsets(rows):
    return set.intersection(*[{p, p | {t}} for t, p in rows])


def tables(universe, rows):
    t = rows[0][0]
    u = rows[1][0]
    small = universe - {t}
    assert fitsets(rows[:1]) == {universe, small}
    assert fitsets(rows[:2]) == {small}
    assert not fitsets(rows)
    p = profile(rows, [0] * len(rows))
    same = profile(rows, [r[0] for r in rows])
    assert len(p) == 16 and Counter(map(tuple, p.values())) == {(t,): 16}
    assert len(same) == 1 and same == {(1, 2 + u - min(universe)): {t}}
    assert not profile(rows, [r[0] for r in rows[:2]] + ["loop"] * (len(rows) - 2))
    print("全部同一底表、按处理对象、单分循环时的冲突数", len(p), len(same), 0)
    print("第一对核到的底表", fitsets(rows[:2]), "同对象冲突", same)
    edges, solutions = cover(rows)
    assert len(rows) == 19 and len(edges) == 18
    assert set(solutions) == {
        frozenset([universe, small]),
        frozenset([universe, small - {u}]),
    }
    initial = rows[:2]
    for new in rows[2:]:
        assert (not fitsets(initial + [new])) == (new[0] != t)
    counts = []
    common_loop = 0
    for sol in solutions:
        possible = [{p, p | {j}} & sol for j, p in rows]
        assignments = list(product(*possible))
        common_loop += sum(len(set(a[2:])) == 1 for a in assignments)
        counts.append(len(assignments))
        print(
            "最小底表集，列出各自缺项",
            sorted(sorted(universe - z) for z in sol),
            "归属数",
            len(assignments),
        )
        assert all(a[1] != a[2 + u - min(universe)] for a in assignments)
    assert sorted(counts) == [1, 4]
    assert common_loop == 3
    # 取两条无共同端点的边作下界，另取两个端点作上界
    assert any(e.isdisjoint(f) for e, f in combinations(edges, 2))
    # 新边不能和已选底表相容，却可换一张底表吸收
    assert small - {u} not in fitsets(rows[:1]) and universe not in fitsets(rows[1:2])
    assert fitsets(rows[:2])
    # 同一循环共用一份底表是附加条件。此时两条 17 的发生只余第一次未决。
    assert fitsets(rows[2:]) == {universe}
    print("若按循环统一，循环只容许全集，图 3 单独仍有两解", len(fitsets(rows[1:2])))


def extreme(groups):
    return {s for s in groups if not any(t < s for t in groups)}


def supports(x, rows, f):
    diffs = {
        frozenset(i for i, v in enumerate(y) if v != x[i]) for y in rows if f(y) != f(x)
    }
    bad = extreme(diffs)
    opts = {frozenset()}
    for b in bad:
        opts = extreme({s | {i} for i in b for s in opts})
    return bad, opts


def words(lines, tok):
    if not tok:
        return
    from tokenizers import Tokenizer

    tk = Tokenizer.from_file(str(tok))
    template = lines[158]
    prefix, tail = template.split("c(")
    assert tail == "2:9,11:16,18),"

    def encode(a, b, c, d, e):
        s = prefix + f"c({a}:{b},{c}:{d},{e}),"
        return tuple(tk.encode(s, add_special_tokens=False).ids)

    current = encode(2, 9, 11, 16, 18)
    assert len(current) == 18
    domain = {}
    for (a, b), (c, d, e) in product(
        combinations(range(2, 10), 2), combinations(range(11, 19), 3)
    ):
        members = frozenset(range(a, b + 1)) | frozenset(range(c, d + 1)) | {e}
        key = encode(a, b, c, d, e)
        assert len(key) == len(current) and key not in domain
        domain[key] = members
    full = frozenset(range(2, 19)) - {10}
    assert len(domain) == 1568 and domain[current] == full - {17}
    for keep in [False, True]:
        rows = [
            y for y, p in domain.items() if not keep or len(p) == len(domain[current])
        ]
        print("固定总数", keep, "合法列表", len(rows))
        for label, f in [
            ("缺17", lambda y: 17 not in domain[y]),
            ("仅缺17", lambda y: domain[y] == full - {17}),
            ("不同", lambda y: domain[y] != full),
        ]:
            miss, good = supports(current, rows, f)
            print(
                label,
                "极小改动",
                sorted(map(sorted, miss)),
                "极小保留",
                sorted(map(sorted, good)),
            )
            if not keep:
                target = {"缺17": {13, 16}, "仅缺17": {5, 7, 10, 13, 16}, "不同": {13}}[
                    label
                ]
                assert good == {frozenset(target)}
            elif label == "不同":
                assert good == {frozenset()}
            else:
                assert good == {frozenset({13, 16}), frozenset({5, 7, 10, 16})}


def run(pdf, r, tok=None):
    assert sha256(r.read_bytes()).hexdigest() == R
    pages = audit(pdf, tok)
    lines = [""] + [s.strip() for s in r.read_text(encoding="utf-8").splitlines()]
    blocks = calls(lines)
    loop = scope(pages, lines, blocks, parse_years(blocks[0]["time.optimize.ssr"]))
    rows = [
        (int(b["treatment.identifier"]), frozenset(vector(b["controls.identifier"])))
        for b in blocks[:2]
    ]
    rows += [(t, frozenset(v)) for t, v in loop.items()]
    tables(frozenset(loop), rows)
    words(lines, tok)


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) not in (3, 4):
        raise SystemExit(__doc__)
    run(*map(Path, sys.argv[1:]))
