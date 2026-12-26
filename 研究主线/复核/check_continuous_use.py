"""一次原文的变化能沿哪些用法到达末端。只做小型精确复核，不执行 R。
python -B -X utf8 check_continuous_use.py [定稿.pdf 定稿.rmd tokenizer.json]
整数步长在这里仅为诊断指定，不由引用次数给论文评分。
"""

from collections import defaultdict
from fractions import Fraction as Q
from functools import cache
from itertools import product
from operator import add, mul, sub
from pathlib import Path
from sys import argv


def short_bound(graph, delta, max_d):
    """graph 已按拓扑序。每个父项给位置、步长、非负系数上界。
    只记录指定源群到 v 的长度 < k 的最大质量。其他底项允许作为全程免费的旁路。
    """
    rows = {}
    for v, (source, edges) in graph.items():
        amount = Q(delta[v])
        assert amount >= 0
        if not edges:
            # 旁路在任意门槛下可用，即使后面再接若干长步。
            rows[v] = [amount * (not source or k > 0) for k in range(max_d + 1)]
            continue
        assert not source
        assert all(
            u in rows and isinstance(w, int) and w >= 0 and L >= 0 for u, w, L in edges
        )
        assert amount <= sum(L * delta[u] for u, w, L in edges)
        rows[v] = [
            min(amount, sum(L * rows[u][max(0, k - w)] for u, w, L in edges))
            for k in range(max_d + 1)
        ]
    return rows


def allocate(graph, delta, reverse=False):
    """显式构造一份逐路线分配。只用来独立核对极小例，不用于长文。
    None 表示非目标来源，无论走多远均不算目标来源的长路线。
    """
    profiles = {}
    for v, (source, edges) in graph.items():
        need = Q(delta[v])
        if not edges:
            profiles[v] = {(v,): (0 if source else None, need)}
            continue
        offers = []
        for j, (u, w, L) in enumerate(edges):
            for p, (length, mass) in profiles[u].items():
                length = None if length is None else length + w
                offers.append((length, p + (j,), L * mass))
        got = {}
        for length, p, cap in sorted(
            offers, key=lambda a: -1 if a[0] is None else a[0], reverse=reverse
        ):
            x = min(cap, need)
            assert p not in got and x >= 0
            got[p] = (length, x)
            need -= x
        assert need == 0
        profiles[v] = got
    return profiles


def mass_check(graph, delta, max_d=6):
    rows = short_bound(graph, delta, max_d)
    for opposite in (False, True):
        routes = allocate(graph, delta, opposite)
        for v, row in rows.items():
            for k, limit in enumerate(row):
                got = sum(x for h, x in routes[v].values() if h is None or h < k)
                assert got <= limit and (opposite or got == limit)
    return rows


def depth_cases():
    # 两个相同来源的不同应用。先得到一短一长，再让末端只取一半。
    g = {
        "s": (True, ()),
        "a": (False, (("s", 0, 1), ("s", 2, 1))),
        "t": (False, (("a", 0, 1),)),
    }
    delta = dict(s=1, a=2, t=1)
    r = mass_check(g, delta)
    assert r["t"][2] == 1  # 取回短的那一份，完全可以不带长的
    assert Q(delta["t"], delta["a"]) * r["a"][2] == Q(1, 2)  # 强制按比例
    print("只读短的一项/强制整项按比例，至少长两步的量", 0, Q(1, 2))
    # 同一上游遇到两个不同的剩余门槛。P 有一半长两步，一半长零步，Q 全长一步。
    g = {
        "s": (True, ()),
        "p": (False, (("s", 0, 1), ("s", 2, 1))),
        "q": (False, (("s", 1, 1),)),
        "m": (False, (("p", 0, 1), ("q", 0, 1))),
        "t": (False, (("m", 0, 1), ("m", 1, 1))),
    }
    delta = dict(s=1, p=2, q=1, m=1, t=2)
    r = mass_check(g, delta)
    assert r["t"][2] == 2

    # m 从 p 按比例取 x，从 q 取 1-x。两处 m 的份额必须相同。
    def short(x):
        return (x / 2 + 1 - x) + x / 2

    for x in (Q(), Q(1, 2), Q(1)):
        assert short(x) == 1
    assert max(Q(), Q(1, 2)) + max(Q(1), Q(1, 2)) == Q(3, 2)
    print("长两步的量，按来源挑选可为 0，分处按比例下界 1/2，共同按比例恰为 1")
    # 另有来源的贡献不得冒认作 s。两份自洽记录中的直接重算始终保留。
    g = {
        "s": (True, ()),
        "raw": (False, ()),
        "m": (False, (("s", 1, 1),)),
        "t": (False, (("m", 1, 1), ("raw", 8, 1))),
    }
    for side in (Q(), Q(1, 4), Q(1)):
        delta = dict(s=1, m=1, t=1, raw=side)
        row = mass_check(g, delta)["t"]
        assert row[:3] == [side] * 3 and row[3:] == [Q(1)] * 4
    # 成对非负输入，零步复制与同一节点两次使用。穷举可行小整数量。
    n = 0
    for x, y, z in product(range(3), range(3), range(5)):
        if z > x + y:
            continue
        g = {
            "s": (True, ()),
            "b": (False, ()),
            "c": (False, (("s", 0, 1),)),
            "t": (False, (("c", 2, 1), ("b", 1, 1))),
        }
        r = mass_check(g, dict(s=x, b=y, c=x, t=z))
        assert z - r["t"][2] == max(0, z - y)
        n += 1
    print("重算通路开放，精确小例通过", n)


def mixed(ops, base, donor, target, threshold):
    """各节点列出函数、输入、步长。给出按剩余门槛重算的值和出现冲突的节点。
    对已给定的运算检查；同一调用的输入在不同副本上是否一致另查。
    """
    assert set(donor) <= set(base) and not (set(ops) & set(base))
    assert all(w >= 0 and isinstance(w, int) for f, args, w in ops.values())
    requests = defaultdict(dict)

    @cache
    def rec(v, k):
        if v in base:
            val = donor.get(v, base[v]) if k == 0 else base[v]
            args = ()
        else:
            f, inputs, w = ops[v]
            args = tuple(rec(u, max(0, k - w)) for u in inputs)
            val = f(*args)
        requests[v][k] = (args, val)
        return val

    val = rec(target, threshold)
    disagreements = {v for v, m in requests.items() if len(set(m.values())) > 1}
    assert rec.cache_info().currsize <= (threshold + 1) * (len(ops) + len(base))
    return val, disagreements


def unlocked(ops, base, donor, target, threshold):
    """按整个调用树展开，不作缓存。只核极小算例。"""

    def expand(v, h):
        if v in base:
            return donor.get(v, base[v]) if h >= threshold else base[v]
        f, parents, w = ops[v]
        return f(*(expand(p, h + w) for p in parents))

    return expand(target, 0)


def cut_cases():
    def ident(a):
        return a

    for f, expected in [(add, [2, 1, 0]), (sub, [0, 1, 0]), (mul, [1, 0, 0])]:
        ops = {"a": (ident, ("s",), 1), "t": (f, ("a", "s"), 0)}
        for d, want in enumerate(expected):
            args = ops, {"s": 0}, {"s": 1}, "t", d
            got, conflicts = mixed(*args)
            assert got == want == unlocked(*args)
            assert conflicts == ({"s"} if d == 1 else set())
    # 逐步有用，第一项却未到末端；最终随原料变化，可能全靠直读。
    ops = {
        "m": (lambda x, y: (x, y), ("s", "b"), 1),
        "t": (lambda pair, x: pair[1] + x, ("m", "s"), 1),
    }
    for d, want in enumerate((1, 1, 0, 0)):
        args = ops, {"s": 0, "b": 0}, {"s": 1}, "t", d
        assert mixed(*args)[0] == want == unlocked(*args)
    # 在原终点 t 上只能从长支追到差异，但冻结全部长支后，短支解开抵消。
    ops = {
        "long": (ident, ("s",), 1),
        "cancel": (sub, ("s", "long"), 0),
        "t": (add, ("cancel", "long"), 0),
    }
    arg = ops, {"s": 0}, {"s": 1}, "t"
    all_on = mixed(*arg, 0)[0]
    long_only = mixed(*arg, 1)[0]
    short_only = mixed(ops, {"s": 1}, {"s": 0}, "t", 1)[0]
    assert (all_on, long_only, short_only) == (1, 0, 1)
    g = {v: (False, tuple((u, w, 1) for u in ins)) for v, (_, ins, w) in ops.items()}
    rows = mass_check({"s": (True, ()), **g}, dict(s=1, long=1, cancel=0, t=1))
    assert rows["t"][1] == 0
    print("全程可见的长路至少承接 1，干预时长路单开为 0，短路单开为 1")
    print("有直读、有抵消、须合用、有副本冲突的门槛复核通过。")


def paper(pdf, rmd, token):
    from tokenizers import Tokenizer
    from check_revision_uses import checked, parse_pdf, parse_rmd, A, B, token_span

    tk = Tokenizer.from_file(str(checked(token, 2)))
    pages, claims = parse_pdf(checked(pdf, 1), tk)
    src = [""] + checked(rmd, 0).read_text(encoding="utf8").splitlines()
    first, second = claims[1:]
    assert (first.scope, first.page, first.sites, first.tail_site) == (
        A,
        16,
        ((137, 142), (147, 152)),
        (156, 161),
    )
    assert (second.scope, second.tail_site) == (B, (259, 263))
    ids = tk.encode(pages[16], add_special_tokens=False).ids
    print("整页16后语", [(j, tk.decode([ids[j]])) for j in range(156, 161)])
    for row, phrase, expected in [
        (1528, "diff_GN_S_RT_M", (7, 13)),
        (1528, " -", (13, 14)),
        (1528, "diff_GN_O_RT_M", (14, 20)),
        (1613, "4, 7, 13", (28, 36)),
    ]:
        p = src[row].index(phrase)
        assert token_span(tk, src[row], p, p + len(phrase)) == expected
    calls = parse_rmd(src)
    for call in calls:
        if call.scope == A:
            assert call.inspect(first.keys)[0] in ((1258,), (1528,))
            assert call.selected == (4, 7, 13)
        if call.scope == B:
            assert call.selected == (10, 11, 12)
            assert all(
                a not in call.ops and b not in call.ops
                for a, b in map(call.ops.get, call.names)
            )
    alt = src.copy()
    alt[1528] = alt[1528].replace(
        "diff_GN_S_RT_M - diff_GN_O_RT_M", "diff_SO_G_RT_M - diff_SO_N_RT_M"
    )
    a, b = [next(c for c in cs if c.line == 1613) for cs in (calls, parse_rmd(alt))]
    x, y, t = a.names
    assert a.names == b.names and a.ops[t] == (x, y) and a.coeff(t) == b.coeff(t)
    assert tuple(a.rows[i] for i in a.ops[t]) == (1519, 1522)
    assert tuple(b.rows[i] for i in b.ops[t]) == (1525, 1526)
    # 身份差和另从原料展开均可不读 x,y。以原量全零为基准，单独给成品注入偏差。
    raw = tuple(p for name in (x, y) for p in a.ops[name])
    assert len(set(raw)) == 4
    zeros = dict.fromkeys(raw, 0)

    def evaluate(call, change, expand=False):
        inputs = {**zeros, **change}
        ops = {
            name: (sub, pair, 1)
            for name, pair in call.ops.items()
            if name not in inputs
        }
        if expand:
            ops[t] = (lambda i, j, k, m: i - j - k + m, raw, 1)
        ops["last"] = (lambda val: val, (t,), 0)
        return tuple(mixed(ops, inputs, {}, q, 0)[0] for q in (x, y, "last"))

    for src_change, exp in [
        ({x: 1}, (1, 0, 0)),
        ({y: 1}, (-1, 0, 0)),
        ({x: 1, y: 1}, (0, 0, 0)),
        ({raw[0]: 1}, (1, 1, 1)),
        ({raw[0]: 1, raw[2]: 1}, (0, 0, 0)),
    ]:
        triples = [
            evaluate(a, src_change),
            evaluate(b, src_change),
            evaluate(a, src_change, True),
        ]
        assert tuple(v[2] for v in triples) == exp
        assert len({v[:2] for v in triples}) == 1
        print("改变", src_change, "三份程序送入的末列", exp, "前两列", triples[0][:2])
    # 同时检查改动一处原量、三种取得方式、传抄不加深度。
    for call, flat, series in [
        (a, False, [1, 1, 1, 0]),
        (b, False, [1, 1, 1, 0]),
        (a, True, [1, 1, 0, 0]),
    ]:
        ops = {name: (sub, pair, 1) for name, pair in call.ops.items()}
        if flat:
            ops[t] = (lambda i, j, k, m: i - j - k + m, raw, 1)
        ops["last"] = (lambda val: val, (t,), 0)
        for k, value in enumerate(series):
            args = ops, zeros, {raw[0]: 1}, "last", k
            assert mixed(*args) == (value, set()) and unlocked(*args) == value
    print("公式与选列已核，步长为读者在这次诊断中指定。未执行 R。")


if __name__ == "__main__":
    if not __debug__ or len(argv) not in (1, 4):
        raise SystemExit(__doc__)
    depth_cases()
    cut_cases()
    if len(argv) == 4:
        paper(*map(Path, argv[1:]))
