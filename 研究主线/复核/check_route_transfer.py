"""统一用途、分工与相容读法。复用同一论文的三列减式，不运行 R。
python -B -X utf8 check_route_transfer.py manuscript.rmd
"""
from itertools import combinations, permutations, product
from pathlib import Path
from sys import argv

from check_reuse_width import disjoint, get_alternatives


def plans(attributes, inputs, k, named_roles):
    """同一份证明不可重复使用。不同槽分别给角色号，统一用途全用角色 0。"""
    result = set()
    for ids in permutations(range(len(attributes)), k):
        if disjoint(inputs[i] for i in ids):
            result.add(frozenset(
                (j if named_roles else 0, attributes[i]) for j, i in enumerate(ids)
            ))
    return result


def covers(choices):
    """求所有极小阻断组。只用于三项小例。"""
    pool = set().union(*choices)
    hits = set()
    for k in range(len(pool)+1):
        for selected in combinations(pool, k):
            candidate = frozenset(selected)
            if any(q <= candidate for q in hits):
                continue
            if all(candidate & row for row in choices):
                hits.add(candidate)
    return hits


def metric(a, b):
    key, x = a
    other, y = b
    # 各用途均在 [0,1]，不同角色可设成两个端点。
    if key != other:
        return 1
    return max(0, *(u-v for u, v in zip(x, y, strict=True)))


def gap(left, right):
    """按可交组与阻断组算。"""
    return max(min(metric(a, b) for a in p for b in n)
               for p in left for n in covers(right))


def direct(left, right):
    """按两边的交付组算，含同一读法内联合占用。"""
    return max(min(max(min(metric(a, b) for a in p) for b in r)
                   for r in right) for p in left)


def value(choices, score):
    return max(min(map(score, row)) for row in choices)


def brute_binary(left, right):
    # 这里属性只用不可比的独热向量，故其上任意二值赋分都可单调延拓。
    support = sorted(set().union(*left, *right))
    assert all(sum(a[1]) == 1 for a in support)
    diffs = []
    for bits in product((0, 1), repeat=len(support)):
        q = dict(zip(support, bits, strict=True)).__getitem__
        diffs.append(value(left, q) - value(right, q))
    return max(diffs)


def both(conditions):
    return {frozenset().union(*selection) for selection in product(*conditions)}


def compare(left, right, expected):
    assert left and right
    assert brute_binary(left, right) == direct(left, right) == gap(left, right) == expected


def check_roles():
    attr = [(1, 0), (1, 0), (0, 1)]
    x, y = ["u", "v", "uw"], ["u", "v", "uv"]
    for k in (1, 2):
        for separate in (False, True):
            p, q = (plans(attr, z, k, separate) for z in (x, y))
            compare(p, q, int(k == 2 and separate))
            compare(q, p, 0)
    print("甲到乙，两份统一要求无损，分派解释与核验损失 1。")


def check_source(path):
    options = get_alternatives(path)
    assert list(options) == ["diff_diff_GN_SO", "diff_diff_GB_SO", "diff_diff_BN_SO"]
    neutral = [(1, 0), (0, 1), (1, 0)]
    identity = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    reads = [tuple(pair[bit] for bit, pair in zip(config, options.values(), strict=True))
             for config in product((0, 1), repeat=3) if sum(config) == 2]
    assert len(reads) == 3
    for attr in (neutral, identity):
        choices = [plans(attr, t, 2, True) for t in reads]
        possible = set().union(*choices)
        robust = both(choices)
        fixed = set.intersection(*choices)
        if attr == neutral:
            assert len(fixed) == 2
            compare(possible, robust, 1)
            compare(robust, fixed, 0)
        else:
            assert not fixed
            compare(possible, robust, 1)
        print("含中性条件" if attr == neutral else "具体名字",
              "可能的有序对", len(possible), "固定对", len(fixed))
    # 每份选一个可同时交的无序对，共同的要求必须在三种读法中都过关。
    cols = [(0, row) for row in identity]
    options_by_position = [{frozenset(x) for x in combinations(cols, 2)
                             if disjoint(t[cols.index(y)] for y in x)} for t in reads]
    assert all(len(s) == 2 for s in options_by_position)
    robust_two = both(options_by_position)
    assert robust_two == {frozenset(cols)}
    assert len(covers(robust_two)) == 3
    assert len(covers(set.union(*options_by_position))) == 3
    print("三份候选均能交两项，但没有固定的两项。")


def check_fractional():
    # 同角色的保证与可能同时出现，用半单位网格直接重算。
    from fractions import Fraction as F
    half = F(1, 2)
    x, y, z = ((0, u) for u in [(1, half), (half, 1), (0, 0)])
    a = {frozenset([x, y])}
    b = {frozenset([x, z]), frozenset([y, z])}
    w = [x, y, z]
    for left, right in [(a, b), (b, a)]:
        scores = []
        for v in product((0, half, 1), repeat=3):
            q = dict(zip(w, v, strict=True)).__getitem__
            if all(q(i)-q(j) <= metric(i, j) for i, j in permutations(w, 2)):
                scores.append(value(left, q)-value(right, q))
        assert gap(left, right) == direct(left, right) == max(scores)
    assert direct(a, b) == 1
    c = {frozenset([x])}
    assert gap(c, a) == half


if __name__ == "__main__":
    if not __debug__ or len(argv) != 2:
        raise SystemExit("请启用断言并提供同版 Rmd")
    check_roles()
    check_source(Path(argv[1]))
    check_fractional()
