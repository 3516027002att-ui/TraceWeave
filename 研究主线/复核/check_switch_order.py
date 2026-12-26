"""局部接法上多项式读数的精确重建。只用整数。
python -B -X utf8 check_switch_order.py [小取.html tokenizer.json]
"""

from collections import Counter
from functools import cache
from itertools import combinations
from math import comb
from pathlib import Path
import sys

from check_quote_switches import all_sets, indices, joints, read_bits, walks


def signed(g):
    def pair(i, j):
        a, c = g[i][:2]
        b, d = g[j][:2]
        return int(a < b < c < d) - int(b < a < d < c)

    n = len(g)
    return [[pair(i, j) for j in range(n)] for i in range(n)]


def pfaffian(a):
    @cache
    def pf(s):
        if s == 0:
            return 1
        i, *rest = indices(s, len(a))
        return sum(
            (-1) ** p * a[i][j] * pf(s ^ (1 << i) ^ (1 << j))
            for p, j in enumerate(rest)
        )

    return pf


def connected(group, selected):
    """在原序列上切后继，独立检查闭环个数。"""
    n = 2 * len(group)
    if n == 0:
        return True
    order = sorted(end for a, b, *_ in group for end in (a, b))
    nxt = list(range(1, n)) + [0]
    for i in indices(selected, len(group)):
        a, b = map(order.index, group[i][:2])
        nxt[a], nxt[b] = nxt[b], nxt[a]
    j = 0
    for k in range(n):
        j = nxt[j]
        if j == 0:
            return k == n - 1
    raise AssertionError


def weights(s, t, pf):
    """由翻转至多 2t 处的真版本复原大组合，系数可正可负。"""
    m = s.bit_count() // 2
    assert pf(s) in (-1, 1) and t < m
    r = {}
    sub = s
    while True:
        if sub.bit_count() <= 2 * t and pf(sub) and pf(s ^ sub):
            j = sub.bit_count() // 2
            crossings = sum(
                (sub >> (i + 1)).bit_count() for i in indices(s ^ sub, s.bit_length())
            )
            r[sub] = (
                (-1) ** (crossings + t - j)
                * comb(m - j - 1, t - j)
                * pf(sub)
                * pf(s ^ sub)
                * pf(s)
            )
        if sub == 0:
            break
        sub = (sub - 1) & s
    return r


def check(group, versions=None):
    n = len(group)
    pf = pfaffian(signed(group))
    cases = Counter()
    for s in all_sets(n):
        assert abs(pf(s)) == connected(group, s)
        if versions is not None:
            assert bool(pf(s)) == (s in versions)
        if pf(s) == 0:
            continue
        for t in range(s.bit_count() // 2):
            r = weights(s, t, pf)
            assert all(v & s == v and pf(v) and pf(s ^ v) for v in r)
            for h in range(t + 1):
                for items in combinations(indices(s, n), h):
                    u = sum(1 << i for i in items)
                    assert sum(c for v, c in r.items() if u & v == u) == 1
            cases[t] += 1
    return dict(cases)


def examples():
    # 完全交错和同一组的多种配法相消。6 个点时二次读数已需带符号。
    for n in (4, 6, 8):
        group = [(i, n + i) for i in range(n)]
        print("完全交错", n, check(group))
    group = [(0, 3), (1, 6), (2, 5), (4, 7)]
    pf = pfaffian(signed(group))
    assert pf(15) == 0
    print("两种配法相消", check(group))
    group = [(0, 4), (1, 9), (2, 6), (3, 7), (5, 8)]
    print("交叉与嵌套", check(group))
    # 互不相连的三对。每项结合一对中的一个。
    group = [(4 * i + j, 4 * i + 2 + j) for i in range(3) for j in range(2)]
    pf = pfaffian(signed(group))
    assert {s for s in all_sets(6) if pf(s) and s & 21 == 21} == {63}
    assert weights(63, 2, pf) == {0: 1, 3: -1, 12: -1, 48: -1, 15: 1, 51: 1, 60: 1}
    print("三对联合", check(group))


def mo(path, tokenizer):
    from tokenizers import Tokenizer
    from check_xiao import read
    from hashlib import sha256

    assert (
        sha256(tokenizer.read_bytes()).hexdigest()
        == "fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927"
    )
    tk = Tokenizer.from_file(str(tokenizer))
    ps = read(path)
    x = tuple(tk.encode(ps[13], add_special_tokens=False).ids)
    group = joints(x)
    sets = {read_bits(x, group, s): tk.decode(s) for s in walks(x, 4)}
    print("小取第 13 段", check(group, sets))

    def outcomes(par):
        animals = "白馬，馬也；乘白馬，乘馬也。" in par
        people = "獲，人也；愛獲，愛人也。" in par
        return int(animals), int(people)

    assert len(sets) == 12
    for s, par in sets.items():
        a, b = outcomes(par)
        assert a == 1 - ((s >> 1) & 1) and b == 1 - ((s >> 4) & 1)
    edits = {s for s, par in sets.items() if not any(outcomes(par))}
    assert len(edits) == 6 and {s.bit_count() for s in edits} == {4}
    assert all(sum(outcomes(par)) == 2 - s.bit_count() // 2 for s, par in sets.items())
    print("两例都丢的全部极小变化", [indices(s, 7) for s in sorted(edits)])


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) not in (1, 3):
        raise SystemExit(__doc__)
    examples()
    if len(sys.argv) == 3:
        mo(*map(Path, sys.argv[1:]))
    print("OK")
