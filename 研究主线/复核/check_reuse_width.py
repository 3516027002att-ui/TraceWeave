"""静态核对同版 Rmd 三项差之差的八种引用和不共用宽度的取证条件。

python -B -X utf8 check_reuse_width.py manuscript.rmd
只读源文件。不运行 R，不估计原论文的方向数，不对数据作判断。
"""

from collections import Counter
from itertools import combinations, permutations, product
from pathlib import Path
from sys import argv

from check_hu import checked, contrasts


def subsets(items):
    items = tuple(items)
    for size in range(len(items) + 1):
        yield from map(frozenset, combinations(items, size))


def disjoint(sets):
    used = set()
    for s in sets:
        if used.intersection(s):
            return False
        used.update(s)
    return True


def matchings(edges):
    return [s for s in subsets(edges) if disjoint(s)]


def nu(edges):
    return max(map(len, matchings(edges)))


def width(edges, shared):
    return len(edges) - len(shared) + nu(shared)


def constant_by_witness(lower, upper):
    rest = upper - lower
    return disjoint(rest) and any(
        len(m) == nu(lower) and disjoint(m | rest) for m in matchings(lower)
    )


def minimal_readings(edges, truth, table):
    value = table[truth]
    certs = []
    for read in subsets(edges):
        possible = [k for k in table if k & read == truth & read]
        low, high = truth & read, truth | (edges - read)
        assert min(table[k] for k in possible) == width(edges, high)
        assert max(table[k] for k in possible) == width(edges, low)
        fixed = all(table[k] == value for k in possible)
        assert fixed == constant_by_witness(low, high)
        if fixed and not any(c <= read for c in certs):
            certs.append(read)
    return certs


def get_alternatives(path):
    src = [""] + checked(path, 0).read_text(encoding="utf-8").splitlines()
    ops, selected = contrasts(src, 1519, 1530, 1613)
    raw = sorted({a for pair in ops.values() for a in pair} - ops.keys())
    coeff = {x: tuple(int(x == y) for y in raw) for x in raw}

    def sub(a, b):
        return tuple(i - j for i, j in zip(coeff[a], coeff[b], strict=True))

    targets = []
    for name, (left, right) in ops.items():
        coeff[name] = sub(left, right)
        if left in ops or right in ops:
            assert left in ops and right in ops
            targets.append(name)
    assert len(raw) == 6 and len(targets) == 3
    assert selected == [*ops[targets[0]], targets[0]]
    base = set(ops) - set(targets)
    variants = {}
    for name in targets:
        pairs = {p for p in permutations(base, 2) if sub(*p) == coeff[name]}
        private = ops[name]
        assert private in pairs and len(pairs) == 2
        other = (pairs - {private}).pop()
        variants[name] = (private, other)
    private_cols = [j for left, _ in variants.values() for j in left]
    alternate_cols = [j for _, right in variants.values() for j in right]
    assert len(set(private_cols)) == 6 and not set(private_cols) & set(alternate_cols)
    assert sorted(Counter(alternate_cols).values()) == [2] * 3
    return variants


def manuscript(path):
    pairs = get_alternatives(path)
    edges = frozenset(frozenset(x[1]) for x in pairs.values())
    assert len(edges) == 3
    # 直接比较三份完整输入是否相撞，独立于匹配公式。
    table = {}
    for choices in product((0, 1), repeat=len(edges)):
        use = {i: pairs[i][b] for i, b in zip(pairs, choices, strict=True)}
        shared = frozenset(frozenset(t) for t in use.values() if frozenset(t) in edges)
        packed = max(len(s) for s in subsets(use) if disjoint(use[i] for i in s))
        assert packed == width(edges, shared)
        table[shared] = packed
    assert len(table) == 8
    out = Counter()
    for truth, value in table.items():
        certs = minimal_readings(edges, truth, table)
        out[len(truth), value, min(map(len, certs)), len(certs)] += 1
    assert out == {(0, 3, 2, 3): 1, (1, 3, 2, 1): 3, (2, 2, 3, 1): 3, (3, 1, 3, 1): 1}
    print(
        "纵向数、同时可取数、最少查几个目标、最小证据组数 → 接法数", sorted(out.items())
    )
    costs = {frozenset(p[1]): c for p, c in zip(pairs.values(), (1, 3, 7), strict=True)}
    empty = frozenset()

    def total(s):
        return sum(costs[e] for e in s)

    cheapest = min(total(s) for s in minimal_readings(edges, empty, table))
    assert cheapest == total(edges) - max(map(total, matchings(edges))) == 4
    assert all(table[s] == 3 for s in table if len(s) == 1)
    assert all(table[s] == 2 for s in table if len(s) == 2)
    # 同一边集若还有“至多一项纵向”的共同约束，逐项外包给不出紧界。
    assert {v for s, v in table.items() if len(s) <= 1} == {3}
    two = next(s for s in table if len(s) == 2)
    assert [width(two, s) for s in subsets(two)] == [2, 2, 2, 1]
    print(
        "全横向的示意代价",
        cheapest,
        "两目标四接法",
        [width(two, s) for s in subsets(two)],
    )


def three_links():
    # 链两端各自必在最大匹配中，同时去掉二者仍可取中间，不能叠加单删。
    a, b, c = [frozenset(p) for p in ("ab", "bc", "cd")]
    edges = frozenset((a, b, c))
    empty = frozenset()
    assert nu(edges) == 2 and nu(edges - {a}) == nu(edges - {c}) == 1
    assert nu(edges - {a, c}) == 1
    assert (
        width(edges, edges)
        == width(edges, edges - {a})
        == width(edges, edges - {c})
        == 2
    )
    assert width(edges, edges - {a, c}) == 3
    assert constant_by_witness(empty, {a, c})
    assert not constant_by_witness({b}, edges)
    assert constant_by_witness({a}, {a, c})
    assert not constant_by_witness({a, c}, edges)
    print("相邻三项的单删、双删与固定区间检查通过")


def four_routes():
    names = frozenset("abcd")
    worlds = [s for s in subsets(names) if len(s) == 2]

    def proofs(s):
        return {
            frozenset((x, x in s) for x in selection)
            for selection in subsets(names)
            if len(selection & s) <= 1
        }

    def scores(known, actual=frozenset("ab")):
        choices = [proofs(s) for s in worlds if s & known == actual & known]
        families = [{frozenset(x for x, _ in p) for p in ps} for ps in choices]
        common = max(map(len, set.intersection(*choices)))
        named = max(map(len, set.intersection(*families)))
        lower = min(max(map(len, ps)) for ps in choices)
        return common, named, lower

    assert scores(frozenset()) == (0, 1, 3)
    assert scores(frozenset("a")) == (1, 3, 3)
    assert scores(frozenset("c")) == (1, 2, 3)
    for actual, observed in product(worlds, subsets(names)):
        a, b = len(observed & actual), len(observed - actual)
        h, k, lower = scores(observed, actual)
        assert lower == 3 and h <= k <= lower
        assert (k == 3) == (a >= 1 or b == 2)
        assert (h == 3) == (a == 2 or b == 2)
        if a < 2 and b < 2:
            assert h == b + int(a > 0)
            assert k == (b + 1 if a == 0 else 3)
    print(
        "四项中恰有两项共用，未查、知一处共用、知一处独用",
        [scores(frozenset(s)) for s in ("", "a", "c")],
    )


if __name__ == "__main__":
    if not __debug__ or len(argv) != 2:
        raise SystemExit("保留断言，给同版 Rmd 路径。")
    manuscript(Path(argv[1]))
    three_links()
    four_routes()
