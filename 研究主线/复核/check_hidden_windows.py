"""不读表头定位数字矩阵，按连续区间反推操作。开发核算，不运行模型。
python -B -X utf8 check_hidden_windows.py fine.pdf [tokenizer.json]
"""

from math import lcm
from fractions import Fraction as Q
from hashlib import sha256
from itertools import combinations, groupby
from pathlib import Path
import re
import sys
from unicodedata import normalize

import fitz
from check_fine import HASH


def numeric_tables(pages):
    """只取连续数串。相邻串允许由非数字文本分隔，每个边界都要落在整行末。"""
    for p, page in enumerate(pages, 1):
        runs = [
            list(g)
            for digit, g in groupby(
                page.split(),
                key=lambda s: bool(re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", s)),
            )
            if digit
        ]
        for a, run in enumerate(runs):
            if run[0] != "1":
                continue
            for w in range(3, len(run) + 1):
                if len(run) % w:
                    continue
                rows = []
                for b in range(a, len(runs)):
                    if len(runs[b]) % w:
                        break
                    rows.extend(
                        tuple(runs[b][j : j + w]) for j in range(0, len(runs[b]), w)
                    )
                    if any(v[0] != str(i) for i, v in enumerate(rows, 1)):
                        break
                    if len(rows) >= 3:
                        yield p, a, b, tuple(rows)


def pair(pages):
    raw = list(numeric_tables(pages))
    print("矩阵候选", [(p, a, b, len(r), len(r[0])) for p, a, b, r in raw])
    pairs = [
        (p, q, a, b)
        for (p, _, _, a), (q, _, _, b) in combinations(raw, 2)
        if p < q and len(a[0]) > len(b[0]) and [r[:2] for r in a] == [r[:2] for r in b]
    ]
    assert len(pairs) == 1
    p, q, a, b = pairs[0]
    print("首两项逐行相同的跨页对", p, q, len(a))
    return p, q, [list(map(Q, r[2:])) for r in a], [list(map(Q, r[2:])) for r in b]


def versions(x):
    yield "原值", x
    yield "截一", Q(int(x * 10), 10)
    yield "近一", Q(int(x * 10 + Q(1, 2)), 10)


def propose(x):
    """候选只有输入矩阵 x，对方的数字不参与生成。列从 1 起，两端计入。"""
    n = len(x[0])
    result = {}
    for a in range(n):
        for b in range(a + 1, n + 1):
            data = [r[a:b] for r in x]
            for name, calc in [
                ("均", lambda t: sum(t) / len(t)),
                ("和", sum),
                ("小", min),
                ("大", max),
            ]:
                vals = [dict(versions(calc(t))) for t in data]
                for rule in vals[0]:
                    result[a + 1, b, name, rule] = tuple(v[rule] for v in vals)
    return result


def unique_subsets(cases, target, rows, projection):
    """每个竞争解释至少有一行与实际不同。相同差异组只保留一份。"""
    bad = {
        frozenset(i for i, (x, y) in enumerate(zip(t, rows, strict=True)) if x != y)
        for k, t in cases.items()
        if projection(k) != target
    }
    if frozenset() in bad:
        return []
    for count in range(len(rows) + 1):
        sol = [
            s
            for s in combinations(range(len(rows)), count)
            if all(b.intersection(s) for b in bad)
        ]
        if sol:
            return [tuple(i + 1 for i in s) for s in sol]
    raise AssertionError("没有区分结果")


def identify(x, y):
    candidates = propose(x)
    assert len(candidates) == 2520 and len(set(candidates.values())) == 852
    print("候选", len(candidates), "不同的整列输出", len(set(candidates.values())))
    resolved = []
    for j, t in enumerate(zip(*y, strict=True), 1):
        ok = [k for k, v in candidates.items() if t == v]
        print("目标列", j, t[:3], ok)
        whole = []
        for u in range(1, len(t) + 1):
            prefixes = {k[:3] for k, v in candidates.items() if t[:u] == v[:u]}
            whole.append(len(prefixes))
        print("固定前若干行后的候选", whole)
        agreement = {k[:3] for k in ok}
        assert len(agreement) == 1
        (picked,) = agreement
        sol = unique_subsets(candidates, picked, t, lambda k: k[:3])
        assert len(ok) == 1 and len(sol) == [36, 2, 34, 1][j - 1]
        assert whole[:2] == [[2, 1], [2, 1], [5, 1], [2, 1]][j - 1]
        assert len(sol[0]) == [2, 1, 2, 1][j - 1]
        if j == 2:
            assert sol == [(3,), (5,)]
        if j == 4:
            assert sol == [(4,)]
        print("事后最少需核行数，解数，首几组", len(sol[0]), len(sol), sol[:5])
        resolved.append(picked)
    return resolved


def dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


def inverse(m):
    """有理数消元。输入按行，奇异时返回 None。"""
    n = len(m)
    assert all(len(v) == n for v in m)
    a = [list(map(Q, r)) + [Q(i == j) for j in range(n)] for i, r in enumerate(m)]
    for i in range(n):
        p = next((j for j in range(i, n) if a[j][i]), None)
        if p is None:
            return None
        a[i], a[p] = a[p], a[i]
        a[i] = [v / a[i][i] for v in a[i]]
        for j in range(n):
            if j != i and a[j][i]:
                a[j] = [v - a[j][i] * w for v, w in zip(a[j], a[i], strict=True)]
    return [r[n:] for r in a]


def maximum(data, target, c, seed):
    """max c·w, data w=target, w≥0。有可行初基，非通用求解器。
    从支持集补齐一个基，最小编号进出基。返回可逐项核验的原始和对偶解。
    """
    m = len(data)
    n = len(c)
    cols = list(zip(*data, strict=True))
    extras = [i for i in range(n) if i not in seed]
    for rest in combinations(extras, m - len(seed)):
        basis = list(seed) + list(rest)
        inv = inverse([[r[i] for i in basis] for r in data])
        if inv:
            break
    else:
        raise ValueError("需要含初始支持的满行秩基")
    while True:
        w = [dot(t, target) for t in inv]
        assert min(w) >= 0
        dual = [dot(t, [c[i] for i in basis]) for t in zip(*inv, strict=True)]
        enter = next((j for j, v in enumerate(cols) if dot(dual, v) < c[j]), None)
        if enter is None:
            break
        direction = [dot(t, cols[enter]) for t in inv]
        leave = min((w[h] / x, basis[h], h) for h, x in enumerate(direction) if x > 0)[
            2
        ]
        basis[leave] = enter
        inv = inverse([[r[i] for i in basis] for r in data])
        assert inv is not None
    weights = [Q(0)] * n
    for j, u in zip(basis, w, strict=True):
        weights[j] = u
    # 最优性用两个独立的逐项不等式及相等的实际值核对，不信任求解标志。
    assert min(weights) >= 0 and [dot(r, weights) for r in data] == target
    assert all(dot(dual, v) >= c[j] for j, v in enumerate(cols))
    val = dot(c, weights)
    assert dot(dual, target) == val
    return val, weights, dual


def slope(x, a, b):
    """局部最坏偏移。以 a 为被消去的基准周。其余窗内方向可有正有负。"""
    n = len(x[0])
    k = len(x)
    d = [([Q(int(j == h) - int(a == h)) for h in range(n)]) for j in range(n) if j != a]
    d += [[Q(int(a == h) - int(j == h)) for h in range(n)] for j in range(a + 1, b + 1)]
    seq = [(j, s) for j in range(k) for s in [-1, 1]]
    data = [
        [sign * dot(x[j], col) for col in d] + [Q(i == t) for t in range(2 * k)]
        for i, (j, sign) in enumerate(seq)
    ]
    cost = [sum(v for i, v in enumerate(col) if not a <= i <= b) for col in d] + [
        Q(0)
    ] * (2 * k)
    val, w, u = maximum(
        data, [Q(1)] * (2 * k), cost, list(range(len(d), len(d) + 2 * k))
    )
    r = [dot(row, w[: len(d)]) for row in zip(*d, strict=True)]
    p = [u[2 * j + 1] - u[2 * j] for j in range(k)]
    t = -sum(p[j] * x[j][a] for j in range(k))
    assert min(u) >= 0 and sum(r) == 0 and max(abs(dot(row, r)) for row in x) == 1
    assert sum(abs(z) for z in p) == val
    assert all(
        (t + dot(p, col) == 0 if a <= i <= b else t + dot(p, col) >= 1 and r[i] >= 0)
        for i, col in enumerate(zip(*x, strict=True))
    )
    assert sum(v for i, v in enumerate(r) if not a <= i <= b) == val
    eps = Q(-1, b - a + 1) / min(r)
    assert all((Q(int(a <= j <= b), b - a + 1) + eps * v) >= 0 for j, v in enumerate(r))
    print(
        "起周",
        a + 1,
        "最小放大系数",
        val,
        float(val),
        "可达范围",
        float(eps),
        "首次触零的周",
        r.index(min(r)) + 1,
        "0.005误差的比例",
        float(val / 200),
    )
    expected = {0: Q(14936, 36639), 4: Q(733987101, 78945101), 16: Q(2891479, 2253445)}
    assert val == expected[a] and eps > Q(1, 200)
    for e in (Q(1, 200), eps):
        other = [Q(int(a <= j <= b), b - a + 1) + e * v for j, v in enumerate(r)]
        assert min(other) >= 0 and sum(other) == 1
        assert max(abs(dot(row, other) - sum(row[a : b + 1]) / 4) for row in x) == e
        assert sum(v for j, v in enumerate(other) if not a <= j <= b) == e * val
    return val, eps, r, p, t


def short_windows(x, y, identified):
    for j, (a, b, op) in enumerate(identified):
        if b - a != 3:
            continue
        assert op == "均"
        keep = list(range(a - 1, b))
        data = [[Q(1)] * len(x[0])] + x
        target = [Q(1)] + [r[j] for r in y]
        out = [Q(i not in keep) for i in range(len(x[0]))]
        val, w, dual = maximum(data, target, out, keep)
        assert val == 0 and all(w[i] == Q(1, 4) for i in keep)
        # 四个增广列线性无关，从而窗内权重唯一。
        sub = [[r[i] for i in keep] for r in data]
        assert any(inverse(C) for C in combinations(sub, 4))
        print(
            "精确列",
            j + 1,
            "区间外最多",
            val,
            "误差放大上界",
            float(sum(map(abs, dual[1:]))),
        )
        assert slope(x, a - 1, b - 1)[0] <= sum(map(abs, dual[1:]))
        if j == 1:
            digits(x, y, keep)
            for order in (list(range(10)), list(reversed(range(10)))):
                ids = list(range(10))

                def leak(rows):
                    return maximum(
                        [data[0]] + [x[t] for t in rows],
                        [Q(1)] + [y[t][j] for t in rows],
                        out,
                        keep,
                    )[0]

                for i in order:
                    if not leak([t for t in ids if i != t]):
                        ids.remove(i)
                assert not leak(ids)
                assert all(leak([t for t in ids if t != i]) for i in ids)
                if order[0] == 0:
                    assert ids == [2, 3, 4, 5, 7, 8, 9]
                else:
                    assert ids == [0, 1, 2, 3, 4, 5, 7, 8]
                print("极小证据，按园编号", [t + 1 for t in ids])


def digits(x, y, keep):
    """其余八行及周表固定，两个均值均按两位整数展示。"""
    for omitted in [(3, 4), (3,), (4,)]:
        data = [[Q(1)] * 20] + [r for i, r in enumerate(x) if i not in omitted]
        target = [Q(1)] + [r[1] for i, r in enumerate(y) if i not in omitted]
        for i in omitted:
            val, w, _ = maximum(data, target, [-t for t in x[i]], keep)
            lower = -val
            upper = maximum(data, target, x[i], keep)[0]
            print(
                "只放开", [t + 1 for t in omitted], "第", i + 1, "园范围", lower, upper
            )
            if len(omitted) == 2:
                if i == 3:
                    assert 11 < lower < 12 and 15 < upper < 16
                else:
                    assert 16 < lower < 17 and 20 < upper < 21
            else:
                assert upper == y[i][1] and lower < upper - 1
                for diff in [1] if i == 3 else [1, 2]:
                    mix = Q(diff) / (upper - lower)
                    assert 0 < mix <= 1
                    alt = [
                        mix * v + (1 - mix) * Q(j in keep, 4) for j, v in enumerate(w)
                    ]
                    assert min(alt) >= 0 and sum(alt) == 1
                    assert all(
                        dot(row, alt) == y[t][1] - diff * (t == i)
                        for t, row in enumerate(x)
                    )
                    print(
                        "仅此格少",
                        diff,
                        "区间外权重",
                        float(sum(t for j, t in enumerate(alt) if j not in keep)),
                    )


def long_window(x):
    a = [[Q(1)] * 12] + [r[4:16] for r in x]
    inv = inverse([r[:-1] for r in a])
    assert inv
    z = [-dot(r, [t[-1] for t in a]) for r in inv] + [Q(1)]
    scale = lcm(*(v.denominator for v in z))
    z = [int(v * scale) for v in z]
    assert all(dot(t, z) == 0 for t in a)
    assert z.index(max(z)) + 5 == 13 and z.index(min(z)) + 5 == 15
    print("十二周的零方向", z)
    for edge in [max(z), min(z)]:
        other = [(1 - Q(t, edge)) / 12 for t in z]
        assert sum(other) == 1 and min(other) == 0 and other.count(0) == 1
        assert all(dot(t, other) == sum(t) / 12 for t in a)
        print("未取周次", other.index(0) + 5, "前四周所占", float(sum(other[:4])))
    assert sum(z[:4]) != 0 and sum(z[4:8]) != 0 and sum(z[8:]) != 0


def tokens(pages, path):
    from tokenizers import Tokenizer

    assert (
        sha256(path.read_bytes()).hexdigest()
        == "fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927"
    )
    tok = Tokenizer.from_file(str(path))

    def ids(s):
        return tok.encode(s, add_special_tokens=False).ids

    s = pages[7]
    base = ids(s)
    assert len(base) == 662
    for full, alt, want in [
        ("4 34 9 15", "4 34 9 14", [136]),
        ("5 33 11.75 20", "5 33 11.75 19", [160, 161]),
        ("5 33 11.75 20", "5 33 11.75 18", [160, 161]),
        ("5–16", "5–12", [49]),
        ("4–17", "5–16", [452, 455]),
    ]:
        comp = ids(s.replace(full, alt, 1))
        assert [
            i for i, (u, v) in enumerate(zip(base, comp, strict=True)) if u != v
        ] == want
        print("原生位置", full, alt, want)
    enc = tok.encode(s, add_special_tokens=False)
    for start, end, st in [
        (42, 45, "5–8"),
        (46, 50, "5–16"),
        (114, 119, "10.25"),
        (135, 137, "15"),
        (160, 162, "20"),
        (330, 332, "entire period"),
        (338, 342, "5–16"),
        (452, 456, "4–17"),
    ]:
        assert s[enc.offsets[start][0] : enc.offsets[end - 1][1]].strip() == st
    assert "17–2)" in s and "five blocks of 4 weeks each" in pages[16]
    print("第 8 页原生词位对齐通过")


def read(path):
    assert sha256(path.read_bytes()).hexdigest() == HASH
    with fitz.open(path) as f:
        return [" ".join(normalize("NFKC", p.get_text()).split()) for p in f]


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) not in (2, 3):
        raise SystemExit(__doc__)
    pages = read(Path(sys.argv[1]))
    p, q, x, y = pair(pages)
    picked = identify(x, y)
    assert picked == [(1, 4, "均"), (5, 8, "均"), (5, 16, "均"), (17, 20, "均")]
    short_windows(x, y, picked)
    long_window(x)
    if len(sys.argv) == 3:
        tokens(pages, Path(sys.argv[2]))
    print("OK")
