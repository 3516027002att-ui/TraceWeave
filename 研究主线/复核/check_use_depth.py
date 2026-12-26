"""由完整可用名单计算两类深度保证。断言限于指定例子与小图。
python -B -X utf8 check_use_depth.py manuscript.rmd
只看同版写作源文件的减式，不运行 R，不加载模型。
"""

from itertools import combinations, product
from pathlib import Path
import re
from sys import argv

from check_hu import checked, contrasts


def subsets(seq):
    ordered = sorted(seq)
    return [
        frozenset(c) for n in range(len(ordered) + 1) for c in combinations(ordered, n)
    ]


def read_depth(rows, return_graph=False):
    """仅读 (允许的名字, 仍可使用的名字)，给出文中两个最紧下界及见证。"""
    e = rows[0][0]
    assert rows[0][1] == e and all(x <= s <= e for s, x in rows)
    failures = {v: [s for s, x in rows if v in s - x] for v in e}

    def solve(targets, success):
        todo = {
            v: [x - s for x in success if v in x for s in failures[v]] for v in targets
        }
        levels = {}
        for t in range(1, len(todo) + 1):
            ready = {
                v
                for v, groups in todo.items()
                if v not in levels and all(any(u in levels for u in d) for d in groups)
            }
            if not ready:
                break
            levels.update(dict.fromkeys(ready, t))
        return levels if levels.keys() == targets else None

    def pick(v, x, levels):
        return frozenset(min(x - s, key=lambda u: (levels[u], u)) for s in failures[v])

    def make(merged):
        levs = []
        if merged:
            shared = solve(e, [x for _, x in rows])
            if shared is None:
                return None
            levs = [shared] * len(rows)
        else:
            for _, x in rows:
                lev = solve(x, [x])
                if lev is None:
                    return None
                levs.append(lev)

        # 键是具体记录，首项是共同开关的名字。重构所有观察用于验证紧性。
        witness = {}
        for i, (_, x) in enumerate(rows):
            group = 0 if merged else i
            for v in x:
                parents = pick(v, x, levs[i])
                witness.setdefault((v, group), set()).add(
                    frozenset((u, group) for u in parents)
                )
        full = {}
        for s, x in rows:
            got = evaluate(witness, s)
            assert got.keys() == x
            if s == e:
                full = got
        assert full == {v: max(level[v] for level in levs if v in level) for v in e}
        return (full, witness) if return_graph else full

    return make(False), make(True)


def evaluate(graph, allowed):
    """直接在具体记录上追踪依赖，与名单反演分开。"""
    from functools import lru_cache

    @lru_cache(None)
    def height(v):
        if v[0] not in allowed:
            return 0
        best = 0
        for prereq in graph[v]:
            h = [height(u) for u in prereq]
            if all(h):
                best = max(best, 1 + max(h, default=0))
        return best

    out = {}
    for v in graph:
        d = height(v)
        if d:
            out[v[0]] = max(out.get(v[0], 0), d)
    return out


def named_graph(plain):
    return {(v, 0): [[(u, 0) for u in p] for p in alts] for v, alts in plain.items()}


def lists(graph, caps):
    return [(s, frozenset(evaluate(graph, s))) for s in caps]


def rounds(rows):
    """只在提供全表时复算式 (3)。"""
    answers = dict(rows)
    e = rows[0][0]
    got = {}
    for t in range(1, len(e) + 1):
        start = frozenset(got)
        ready = {v for v in e - start if v in answers[start | {v}]}
        if not ready:
            break
        got.update(dict.fromkeys(ready, t))
    return got


def check_ambiguity():
    e = frozenset("abcuv")
    one = named_graph(dict(a=[""], b=["a"], c=[""], u=["c"], v=["u"]))
    one["u", 1] = [[("b", 0)]]
    two = named_graph(dict(a=[""], b=["a"], c=[""], u=["b", "c"], v=["cu"]))
    caps = subsets(e)[::-1]
    rows = lists(one, caps)
    assert len(rows) == 32 and rows == lists(two, caps)
    low, merged = read_depth(rows)
    assert low == evaluate(one, e) == dict(a=1, b=2, c=1, u=3, v=3)
    assert merged == evaluate(two, e) == dict(a=1, b=2, c=1, u=3, v=4)
    assert rounds(rows) == dict(a=1, b=2, c=1, u=2, v=3)
    print("32 份相同名单，v 的三数", rounds(rows)["v"], low["v"], merged["v"])
    # 两项都须互为前件，且没有任何一项能先得到，分开同名也失败。
    conflict = [
        (frozenset(s), frozenset(x))
        for s, x in [
            ("xyab", "xyab"),
            ("xya", "xya"),
            ("yb", ""),
            ("xa", ""),
            ("xyb", "xyb"),
        ]
    ]
    # 分开来源可以使用 a→y→x 和 b→x→y。直接合并同名项会有环。
    diff = [
        (frozenset(s), frozenset(x))
        for s, x in [
            ("xyab", "xyab"),
            ("xya", "xya"),
            ("xa", "a"),
            ("xyb", "xyb"),
            ("yb", "b"),
        ]
    ]
    a, b = read_depth(diff)
    assert a == dict(a=1, b=1, x=3, y=3) and b is None
    assert read_depth(conflict) == (None, None)
    print("含同名相反使用的五行，分开可行，合并无环解释不存在")


def check_small():
    # 三项非空有向无环记录，拓扑次序固定。至多两项局部前提。
    # 用全部前件的非空子族，保留可被浅路遮住的冗余证明。
    names = "abc"
    all_sets = subsets(names)[::-1]
    options = [
        subsets(subsets_of_parents)[1:]
        for subsets_of_parents in [subsets(names[:i]) for i in range(len(names))]
    ]
    grouped = {}
    for rules in product(*options):
        g = named_graph(dict(zip(names, rules, strict=True)))
        rows = lists(g, all_sets)
        actual = evaluate(g, all_sets[0])
        low, merged = read_depth(rows)
        assert all(1 <= low[v] <= merged[v] <= actual[v] for v in names)
        short = {}
        for v, edges in zip(names, rules, strict=True):
            short[v] = 1 + min(max((short[u] for u in p), default=0) for p in edges)
        assert rounds(rows) == short
        grouped.setdefault(tuple(rows), []).append(actual)
        if all(len(ed) == 1 for ed in rules):
            singles = [(s, x) for s, x in rows if len(s) >= 2]
            assert read_depth(singles) == (actual, actual)
    for row, heights in grouped.items():
        (_, split), (m, joint) = read_depth(list(row), return_graph=True)
        assert m == {v: min(d[v] for d in heights) for v in names}
        # §7.1 同一份构造须在每个更小许可上都达到各自的最紧下界。
        for s, x in row:
            restricted = [(t & x, y) for t, y in row if t <= s]
            a, b = read_depth(restricted)
            assert evaluate(split, s) == a and evaluate(joint, s) == b
    print(
        "三项固定顺序，有效图、完整名单种数",
        sum(map(len, grouped.values())),
        len(grouped),
    )


def check_simultaneous():
    names = frozenset("xyz")
    observed = [(s, s) for s in subsets(names)[::-1] if len(s) >= 2]
    # 全部三个可能的最坏安排。具体解允许变更，但固定分配须同时适用于三种。
    family = []
    for out in sorted(names):
        roots = names - {out}
        g = named_graph({out: sorted(roots), **{v: [""] for v in roots}})
        assert lists(g, [s for s, _ in observed]) == observed
        family.append(g)
    options = [
        tuple(
            frozenset(v for v, y in zip(sorted(names), a, strict=True) if y == target)
            for target in sorted(names)
        )
        for a in product(sorted(names), repeat=3)
    ]

    def score(plans, caps):
        return sum(
            all(v in evaluate(g, s) for g in plans)
            for v, s in zip(sorted(names), caps, strict=True)
        )

    fixed = max(score(family, c) for c in options)
    varying = min(max(score([g], c) for c in options) for g in family)
    assert (fixed, varying) == (1, 2)
    # §7.3 每一行的首批至少含一个名字。后续批的目标使用首批及自己。
    # 对 d=1，后续目标只能占用更多名字，可用首批中的一个代替。
    starts = [subsets(s)[1:] for s, _ in observed]
    least = min(len(frozenset().union(*choices)) for choices in product(*starts))
    assert least == varying
    print("三项均有成对使用记录，固定分配、按记录重新分配", fixed, varying)


def check_manuscript(path):
    src = [""] + checked(path, 0).read_text(encoding="utf8").splitlines()
    ops, selected = contrasts(src, 1519, 1530, 1613)
    m = {}
    for i in (559, 560, 561):
        r = re.fullmatch(r"\s*(\w+)\s*=\s*(\w+)\s*-\s*(\w+),.*", src[i])
        assert r and r[1] not in m
        m[r[1]] = r[2], r[3]
    goal, p, q = m
    assert [goal, p, q] == ["diff_GB_M", "diff_GN_M", "diff_BN_M"]
    g, b = m[goal]
    n = m[p][1]
    assert m[p] == (g, n) and m[q] == (b, n)
    assert selected == ["diff_GN_S_RT_M", "diff_GN_O_RT_M", "diff_diff_GN_SO"]
    assert [*ops[selected[2]]] == selected[:2]
    assert set(ops[selected[0]] + ops[selected[1]]).isdisjoint(ops)

    # 原式直接调用检查的结果只有可用名单，恢复高度时不给表达式。
    def replay(columns, chosen):
        local = frozenset(chosen)
        rows = []
        for allowed in subsets(local)[::-1]:
            live = set()
            for v, pair in columns.items():
                if v in allowed and all(u not in columns or u in live for u in pair):
                    live.add(v)
            rows.append((allowed, frozenset(live)))
        return rows

    on17 = replay(m, [p, q])
    on22 = replay(ops, selected)
    assert read_depth(on17) == ({p: 1, q: 1},) * 2
    assert read_depth(on22) == (dict(zip(selected, [1, 1, 2], strict=True)),) * 2
    # 全开和只开目标。由两份名单保证第二层，但任选一个父项都仍相容。
    e = frozenset(selected)
    two = [r for r in on22 if r[0] in (e, frozenset({selected[2]}))]
    assert len(two) == 2 and read_depth(two) == read_depth(on22)
    for parent in selected[:2]:
        alternate = named_graph(
            {selected[0]: [()], selected[1]: [()], selected[2]: [(parent,)]}
        )
        assert lists(alternate, [s for s, _ in two]) == two
        assert lists(alternate, [s for s, _ in on22]) != on22
    print("源文件 560、561 和 1519、1522、1528，两段操作高度 1、2")
    # 以三条真实减式为起点。另造一条可任选的长证明，不写回文件。
    raw = {g, b, n}
    names = set(m) | raw

    def run(allow, saved, long):
        live = set(allow & raw) | set(saved)
        for v in (p, q, goal):
            if v in allow and (
                set(m[v]) <= live or (long and v == goal and {p, q} <= live)
            ):
                live.add(v)
        return live

    def margins(caps):
        out = {}
        for s in caps:
            if goal not in s:
                continue
            for k in subsets({p, q} & s):
                left = run(s, k, False)
                right = run(s, k, True)
                if left != right:
                    assert right - left == {goal} and not (left - right)
                    out.setdefault(len(k), []).append((s, k))
        return out

    caps = subsets(names)
    assert len(caps) == 64 and all(
        run(s, set(), False) == run(s, set(), True) for s in caps
    )
    r = margins(caps)
    assert min(r) == 1 and {k for _, k in r[1]} == {frozenset({p}), frozenset({q})}
    grouped = margins([s for s in caps if not (raw & s) or raw <= s])
    assert min(grouped) == 2
    # 用式 (4) 只看可用集合。没有原量的生成规则，原量获准即能取得。
    for together, observed in [(False, r), (True, grouped)]:
        witnesses = []
        for live in subsets(names - {goal}):
            if together and raw & live and not raw <= live:
                continue
            if {g, b} <= live or not {p, q} <= live:
                continue
            need = frozenset(v for v in (p, q) if not set(m[v]) <= live)
            witnesses.append((live, need))
            assert run(live, need, False) == live
            assert run(live | {goal}, need, True) - live == {goal}
        assert min(len(k) for _, k in witnesses) == min(observed)
    # 比较两条分开的结果，而不是给整表的缓存。
    assert run({b, n, p, q, goal}, {p}, True) - run({b, n, p, q, goal}, {p}, False) == {
        goal
    }
    print("三列直接式与构造的追加路线，64 种许可都相同，分列、整表最少补入 1、2")


if __name__ == "__main__":
    if not __debug__ or len(argv) != 2:
        raise SystemExit(__doc__)
    check_ambiguity()
    check_small()
    check_simultaneous()
    check_manuscript(Path(argv[1]))
