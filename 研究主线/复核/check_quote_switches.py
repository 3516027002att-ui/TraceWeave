"""从局部计数提议接法。先扫全文，后查定版引文。无模型前向。
python -B -X utf8 check_quote_switches.py 梁文.html 小取.html 阳货.html 卫灵公.html tokenizer.json
不带参数只核小图。四个原件的版本和分词器摘要见正文。
"""

from collections import Counter, defaultdict
from functools import cache
from hashlib import sha256
from itertools import combinations, product
from operator import xor
from functools import reduce
from pathlib import Path
import re
import sys


def grams(x, k):
    return Counter(x[i : i + k] for i in range(len(x) - k + 1))


def walks(x, k):
    """只读段的 k 元计数、两端。相同的边不编号。微型段全枚举作旁证。"""
    u = (-1,) * (k - 1) + x + (-2,) * (k - 1)
    adj = defaultdict(Counter)
    for i in range(len(u) - k + 1):
        adj[u[i : i + k - 1]][u[i + k - 1]] += 1

    def visit(v, path, n):
        if not n:
            yield tuple(path[: len(x)])
            return
        for t in adj[v]:
            if adj[v][t]:
                adj[v][t] -= 1
                path.append(t)
                yield from visit(v[1:] + (t,), path, n - 1)
                path.pop()
                adj[v][t] += 1

    yield from visit(u[: k - 1], [], len(u) - k + 1)


def joints(x, k=4):
    g = defaultdict(list)
    for end in range(k - 1, len(x) + 1):
        g[x[end - k + 1 : end]].append(end)
    if any(len(a) > 2 for a in g.values()):
        return None
    pairs = {tuple(a) for a in g.values() if len(a) == 2}
    result = []
    for i, j in sorted(pairs):
        if (i - 1, j - 1) in pairs:
            continue
        h = 0
        while (i + h + 1, j + h + 1) in pairs:
            h += 1
        a, b, width = i + h, j + h, h + k - 1
        assert x[a - width : a] == x[b - width : b]
        assert a == width or x[a - width - 1] != x[b - width - 1]
        assert b == len(x) or x[a] != x[b]
        result.append((a, b, width))
    return tuple(result)


def interlaced(group):
    return frozenset(
        (i, j)
        for i, j in combinations(range(len(group)), 2)
        if group[i][0] < group[j][0] < group[i][1] < group[j][1]
    )


def read_bits(x, group, w):
    """用重复段前后的实词号（含边界）读回每一处的接法。"""
    bits = 0
    for i, (a, b, h) in enumerate(group):
        key = x[a - h : a]

        def around(t):
            s = (-1,) + t + (-2,)
            return {
                s[j - 1]: s[j + h]
                for j in range(1, len(t) - h + 2)
                if s[j : j + h] == key
            }

        orig, after = around(x), around(w)
        assert len(orig) == len(after) == 2 and set(orig) == set(after)
        assert (
            set(orig.values()) == set(after.values()) and len(set(orig.values())) == 2
        )
        if orig != after:
            bits |= 1 << i
    return bits


def all_sets(n):
    return range(1 << n)


def indices(b, n):
    return [i for i in range(n) if b >> i & 1]


def feasible(n, edges):
    adj = [0] * n
    for i, j in edges:
        adj[i] |= 1 << j
        adj[j] |= 1 << i

    def nonsingular(mask):
        pivots = {}
        for i in indices(mask, n):
            v = adj[i] & mask
            while v:
                j = v.bit_length() - 1
                if j not in pivots:
                    pivots[j] = v
                    break
                v ^= pivots[j]
            if not v:
                return False
        return True

    return frozenset(m for m in all_sets(n) if nonsingular(m))


def components(n, edges):
    remaining = set(range(n))
    while remaining:
        c = {remaining.pop()}
        while extra := {u for i, j in edges if {i, j} & c for u in (i, j)} - c:
            c |= extra
        remaining -= c
        yield tuple(sorted(c))


def costs(feas, labels, price):
    """真版本穷举与交替极小极大。每次只许查一处接法。"""
    n = len(price)
    y = {f: reduce(xor, (labels[i] for i in indices(f, n)), 0) for f in feas}

    def charge(a):
        return sum(price[i] for i in indices(a, n))

    def hit(ds):
        return min(charge(a) for a in all_sets(n) if all(d & a for d in ds))

    @cache
    def adaptive(fs):
        if len({y[f] for f in fs}) <= 1:
            return 0
        return min(
            price[i] + max(adaptive(t), adaptive(fs - t))
            for i in range(n)
            if (t := frozenset(f for f in fs if f >> i & 1)) and t != fs
        )

    known = hit([a for a in feas if y[a] != 0])
    uniform = hit({a ^ b for a, b in combinations(feas, 2) if y[a] != y[b]})
    return known, uniform, adaptive(feas)


def check(n, edges, feas, labels, price):
    special = {1 << i | 1 << j for i, j in edges if labels[i] != labels[j]}
    at_zero = min(
        sum(price[i] for i in indices(m, n))
        for m in all_sets(n)
        if all(m & e for e in special)
    )
    keep = 0
    for comp in components(n, edges):
        colors = Counter()
        for i in comp:
            colors[labels[i]] += price[i]
        keep += max(colors.values())
    universal = sum(price) - keep
    direct = costs(feas, labels, price)
    assert direct == (at_zero, universal, universal)
    return direct


def graph_checks():
    for n in (1, 2, 3, 4):
        possible = list(combinations(range(n), 2))
        for e in all_sets(len(possible)):
            edges = frozenset(possible[j] for j in indices(e, len(possible)))
            fs = feasible(n, edges)
            for lab in [tuple(1 << j for j in range(n)), *product((0, 1), repeat=n)]:
                check(n, edges, fs, lab, tuple(range(1, n + 1)))
    # 两个不相交分量。非线性任务会躲过全部双处交换。
    f = feasible(4, [(0, 1), (2, 3)])
    assert (
        f == {0, 3, 12, 15} and max(int(x == 15) for x in f if x.bit_count() <= 2) == 0
    )
    print("1 至 4 点全部简单图，二值列与逐处还原，正费用，核对通过")


def load_sources(first, second):
    from bs4 import BeautifulSoup

    docs = []
    for path, rev, digest in (
        (
            first,
            1075085,
            "5ea1c3088b713ad487f7c397233057cfd6cd867465e15efd38ae4365fd24784f",
        ),
        (
            second,
            12969985,
            "bbc28957977b93102dc9048497973cb7ff54f1bc9e198ee10c316ada408b4943",
        ),
    ):
        soup = BeautifulSoup(path.read_bytes().decode("utf-8"), "html.parser")
        ps = [
            p.get_text().strip()
            for p in soup.select("#mw-content-text .mw-parser-output > p")
            if p.get_text().strip()
        ]
        if sha256("\n".join(ps).encode()).hexdigest() != digest:
            raise ValueError(f"请检查定版 {rev}")
        docs.extend((rev, i, p) for i, p in enumerate(ps))
    return docs


def paragraphs(path, xiao, tokenizer):
    from check_open_questions import paragraphs as liang
    from check_xiao import read
    from tokenizers import Tokenizer

    if (
        sha256(tokenizer.read_bytes()).hexdigest()
        != "fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927"
    ):
        raise ValueError("分词器版本不符")
    tk = Tokenizer.from_file(str(tokenizer))
    return tk, liang(path, "2027137"), read(xiao)


def describe(tk, ps, name):
    def encode(p):
        return tuple(tk.encode(p, add_special_tokens=False).ids)

    table = []
    for index, p in enumerate(ps):
        x = encode(p)
        group = joints(x)
        if group is None:
            table.append(None)
            continue
        edges = interlaced(group)
        n = len(group)
        fs = feasible(n, edges)
        versions = {read_bits(x, group, v): v for v in walks(x, 4)}
        assert set(versions) == fs and len(versions) == sum(1 for _ in walks(x, 4))
        assert all(encode(tk.decode(v)) == v for v in versions.values())
        assert all(
            grams(v, k) == grams(x, k) for v in versions.values() for k in range(1, 5)
        )
        for i, j in edges:
            a, c, _ = group[i]
            b, d, _ = group[j]
            assert x[:a] + x[c:d] + x[b:c] + x[a:b] + x[d:] == versions[1 << i | 1 << j]
        result = check(n, edges, fs, tuple(1 << j for j in range(n)), (1,) * n)
        if edges:
            print(name, index, len(x), n, len(edges), len(fs), result)
        table.append((x, group, edges, versions, result))
    print(name, "多于两次，留给通用方法", [i for i, t in enumerate(table) if t is None])
    return table


def quotes(tk, table, first, second):
    # 提议已经完成。下列引号和两个定版仅用于查证。
    x, g, edges, v, result = table[2]
    assert len(x) == 97 and g == ((4, 21, 3), (9, 26, 3), (17, 39, 5))
    assert set(v) == {0, 3, 5, 6} and result == (2, 2, 2)
    assert [sum(1 for _ in walks(x, k)) for k in (3, 4, 5)] == [8, 4, 1]
    assert check(3, edges, frozenset(v), (0, 1, 0), (1, 1, 1)) == (1, 1, 1)
    docs = load_sources(first, second)
    for mask, w in sorted(v.items()):
        qs = re.findall("「([^「」]+)」", tk.decode(w))
        assert len(qs) == 3 and qs[-1] == "難！難！"
        matches = [[(rev, i) for rev, i, text in docs if q in text] for q in qs[:2]]
        target = [[(1075085, 21)], [(12969985, 15)]]
        assert matches == {0: target, 5: target[::-1], 3: [[], []], 6: [[], []]}[mask]
        print(mask, qs[:2], matches)

    # 固定位置的区别，先取所有不同输出对，再手核全部极小组的结构。
    def diff(a, b):
        return {i for i in range(len(x)) if v[a][i] != v[b][i]}

    a, b, c = diff(0, 3), diff(0, 6), diff(5, 6)
    assert a == {4, 5, 21, 22} and b == set(range(9, 34)) - {12} and c == {4, 5, 26, 27}
    assert diff(5, 3) == b
    assert a & b == {21, 22} and not a & b & c
    # a∩c、b∩a、b∩c 分别 2 位。取 a∩c 再任选 b，或另两类各取一。
    solutions = {frozenset([i, j]) for i in a & c for j in b}
    solutions.update(frozenset([i, j]) for i in a & b for j in c & b)
    assert len(solutions) == 52
    assert solutions == {
        frozenset(z)
        for z in combinations(range(len(x)), 2)
        if all(t.intersection(z) for t in (a, b, c))
    }
    print("单版只查一个固定位置", sorted(a & b), "跨版最短固定位置对", len(solutions))
    print("端点词号", [(i, tk.decode([x[i]])) for i in (5, 9, 21, 22, 26)])
    assert set(grams(v[0], 5) - grams(v[6], 5)) == {x[5:10], x[22:27]}
    assert not any(grams(v[0], k) - grams(v[6], k) for k in range(1, 5))
    return v


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) not in (1, 6):
        raise SystemExit(__doc__)
    graph_checks()
    if len(sys.argv) == 6:
        p, mo, first, second, tok = map(Path, sys.argv[1:])
        tk, liang, xiao = paragraphs(p, mo, tok)
        lt = describe(tk, liang, "梁")
        mt = describe(tk, xiao, "墨")
        assert mt[13][-1] == (2, 5, 5) and len(mt[13][3]) == 12
        quotes(tk, lt, first, second)
    print("OK")
