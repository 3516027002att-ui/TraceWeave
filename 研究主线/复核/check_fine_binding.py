"""六行原表上的两列配对。只做精确复算，不调用模型。
python -B -X utf8 check_fine_binding.py fine.pdf
"""
from fractions import Fraction
from itertools import combinations, permutations, product
from pathlib import Path
from sys import argv

from check_fine import records


def d(x, y):
    """坐标单位均为 1/4 人次。"""
    return max(0, x[0] - y[0], x[1] - y[1])


def upper(f, g):
    return max(min(d(x, y) for y in g) for x in f)


def lower(f, g):
    return max(min(d(x, y) for x in f) for y in g)


def gaps(f, g):
    return upper(f, g), upper(g, f), lower(f, g), lower(g, f)


def paired(f, pi):
    return tuple((x[0], f[j][1]) for x, j in zip(f, pi, strict=True))


def extreme(f, fixed, reverse):
    left = [i for i in range(len(f)) if i not in fixed]
    idx = list(range(len(f)))
    a = sorted(left, key=lambda i: f[i][0])
    b = sorted(left, key=lambda i: f[i][1], reverse=reverse)
    for i, j in zip(a, b, strict=True):
        idx[i] = j
    return paired(f, idx)


def by_two(f, fixed):
    aligned = extreme(f, fixed, False)
    opposed = extreme(f, fixed, True)
    return (upper(f, opposed), upper(aligned, f),
            lower(f, aligned), lower(opposed, f))


def mark(indices):
    return "".join(str(i+1) for i in indices)


def verify(f):
    # 小表独立对照，不是两次排序那一侧的输入。
    n = len(f)
    items = {}
    for pi in permutations(range(n)):
        g = paired(f, pi)
        items[pi] = gaps(f, g), sorted(g) == sorted(f)
    all_max = {}
    all_ranks = []
    for k in range(n + 1):
        for fixed in combinations(range(n), k):
            ok = [row for pi, row in items.items() if all(pi[i] == i for i in fixed)]
            direct = tuple(map(max, zip(*(m for m, _ in ok), strict=True)))
            assert direct == by_two(f, fixed)
            all_max[mark(fixed)] = direct
            left = [f[i] for i in range(n) if i not in fixed]
            single = not left or any(len(set(c)) <= 1 for c in zip(*left, strict=True))
            assert single == all(same for _, same in ok)
            if single:
                all_ranks.append(mark(fixed))
    return items, all_max, all_ranks


def shortest(selections):
    n = min(map(len, selections))
    return [s for s in selections if len(s) == n]


def display(vs):
    return tuple(str(Fraction(x, 4)) for x in vs)


def run(path):
    data, _ = records(path)
    diffs = [(a[1] - a[0], a[4] - a[0]) for a in data[:6]]
    assert all((v*4).denominator == 1 for row in diffs for v in row)
    f = tuple((int(4*x), int(4*y)) for x, y in diffs)
    assert f == ((9, 32), (15, 32), (7, 54), (24, 45), (33, 71), (15, 23))
    print("逐园", [display(row) for row in f])
    items, all_max, ranks = verify(f)
    assert len(items) == 720
    assert len({paired(f, pi) for pi in items}) == 360
    assert sum(max(m) == 0 for m, _ in items.values()) == 8
    assert sum(same for _, same in items.values()) == 4
    assert gaps(f, list(product(*zip(*f, strict=True)))) == (0, 0, 8, 0)
    assert all_max[""] == (24, 0, 8, 9)
    assert shortest([s for s, m in all_max.items() if not max(m[:2])]) == ["5"]
    assert shortest([s for s, m in all_max.items() if not max(m[2:])]) == ["136"]
    assert shortest([s for s, m in all_max.items() if not max(m)]) == ["1345", "1356", "3456"]
    assert shortest(ranks) == ["1345", "3456"]
    for k, expect in enumerate((24, 9, 6, 2, 0, 0, 0)):
        at_k = {s: max(m) for s, m in all_max.items() if len(s) == k}
        assert min(at_k.values()) == expect
        print(k, "最坏偏差", Fraction(expect, 4), "保留", [s for s, v in at_k.items() if v == expect])
    # 直接用单调函数核对取到四个方向上界的见证。
    same = extreme(f, (), False)
    opp = extreme(f, (), True)
    for a, b in [(f, same), (same, f), (f, opp), (opp, f)]:
        for u in (max, min):
            functions = ([lambda z, x=x: -d(x, z) for x in a] if u == max
                         else [lambda z, y=y: d(z, y) for y in b])
            assert max(u(map(q, a)) - u(map(q, b)) for q in functions) == (
                upper(a, b) if u == max else lower(a, b))
    g = paired(f, (0, 3, 2, 1, 4, 5))
    assert max(gaps(f, g)) == 0

    def margins(h):
        return sorted((min(x - 24, y - 45) for x, y in h), reverse=True)

    assert margins(f)[1] == 0 and margins(g)[1] == -9
    print("同一门槛下由高到低的余量", display(margins(f)), display(margins(g)))
    # 两次错接才同时移走重复的极端行。
    ties = ((1, 1), (1, 1), (0, 0), (0, 0))
    for i, j in combinations(range(4), 2):
        pi = list(range(4))
        pi[i], pi[j] = pi[j], pi[i]
        assert not max(gaps(ties, paired(ties, pi)))
    assert by_two(ties, ()) == (1, 0, 0, 1)
    print("六园 64 种固定范围，双排序与全部合法配对一致。")


if __name__ == "__main__":
    if not __debug__ or len(argv) != 2:
        raise SystemExit("请启用断言，传入原版 PDF 的路径")
    run(Path(argv[1]))
