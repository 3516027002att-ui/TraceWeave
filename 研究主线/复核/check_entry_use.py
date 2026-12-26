"""方向入口与停用证据的必要小检查。只核三、四项逻辑，全表不作实验规模。
python -B -X utf8 check_entry_use.py manuscript.rmd
"""

from functools import lru_cache
from itertools import permutations, product
from pathlib import Path
from sys import argv

from check_hu import checked, contrasts
from check_use_depth import lists, named_graph, subsets


def available(rows, ban=frozenset(), omit=frozenset()):
    """完整观察行，同名可替换。无须拓扑序。"""
    ground = rows[0][0]
    assert rows[0][1] == ground and all(x <= s <= ground for s, x in rows)
    enabled = set()
    while True:
        ready = {
            v
            for v in ground - omit - enabled
            if all(
                any((u, v) not in ban for u in (x - y) & enabled)
                for _, x in rows
                if v in x
                for s, y in rows
                if v in s - y
            )
        }
        if not ready:
            return enabled
        enabled.update(ready)


def direct(rows):
    e = rows[0][0]
    assert available(rows) == e
    possible, forced = set(), set()
    for v in e:
        before = available(rows, omit={v})
        possible.update((u, v) for u in before)
        for _, x in rows:
            if v not in x:
                continue
            for s, y in rows:
                if v not in s - y:
                    continue
                candidates = (x - y) & before
                assert candidates
                if len(candidates) == 1:
                    forced.add((next(iter(candidates)), v))
    assert forced == {(u, v) for u, v in possible if available(rows, {(u, v)}) != e}
    return possible, forced


def group_claims(rows, v):
    """式 (4)–(5)，对同一目标计算可能组、保证曾整组用过、保证曾恰好用过。"""
    before = available(rows, omit={v})
    possible, together, exact = set(), set(), set()
    for _, x in rows:
        if v not in x:
            continue
        c = before & x
        obligations = [c - y for s, y in rows if v in s - y]
        assert all(obligations)
        must = set().union(*(p for p in obligations if len(p) == 1))
        possible.update(p for p in subsets(c) if all(p & f for f in obligations))
        together.update(subsets(must)[1:])
        if must == c:
            exact.add(frozenset(must))
    return possible, together, exact


def check_groups(rows, collection):
    for v in rows[0][0]:
        choices = [{frozenset(u[0] for u in p) for p in g[v, 0]} for g in collection]
        jointly = [{z for p in alts for z in subsets(p)[1:]} for alts in choices]
        assert group_claims(rows, v) == (
            set.union(*choices),
            set.intersection(*jointly),
            set.intersection(*choices),
        )


def constraints(names, caps, model):
    """(获准，确定可交，确定失败)。可保留个别未查。"""
    rows = lists(model, caps)
    assert rows[0][0] == names
    return [(s, x, s - x) for s, x in rows]


def compatible(rows, entries, stop, d, blocked):
    """同名仅共用开关。判定是否能让 blocked 中各方向全都未达 d。"""
    check = tuple(sorted(blocked))
    assert d >= 1
    e = rows[0][0]
    assert rows[0][1] == e and all(s <= e for s, _, _ in rows)
    for allowed, yes, no in rows:
        assert yes <= allowed and no <= allowed and yes.isdisjoint(no)
        ok = set()
        # d 代表无穷。0 表示从这些入口连一项都不可经由。
        states = list(product(range(d + 1), repeat=len(check)))
        while True:
            more = set()
            for v in allowed - no:
                for q in states:
                    cap = tuple(
                        min(c, d - 1) if v in stop[r] else c
                        for r, c in zip(check, q, strict=True)
                    )
                    if any(
                        not c and v in entries[r]
                        for r, c in zip(check, cap, strict=True)
                    ):
                        continue
                    child = tuple(max(0, c - 1) if c < d else d for c in cap)
                    if all(
                        any((u, child) in ok for u in allowed - no - other)
                        for other, _, failed in rows
                        if v in failed
                    ):
                        more.add((v, q))
            if more <= ok:
                break
            ok.update(more)
        if not all((v, (d,) * len(check)) in ok for v in yes):
            return False
    return True


def fits_whole_rows(rows, entries, stop, d, forbidden):
    """独立地从叶向上建树。禁项是 (方向, 只在该范围内达标的证明)。"""
    directions = sorted(entries)
    assert rows[0][0] == rows[0][1] and d >= 1
    zero = (0,) * len(directions)
    for allowed, yes, no in rows:
        built = set()
        for n in range(1, len(allowed - no) + 1):
            # 所有孩子的占用取并，入口高度逐项取最大。同一姓名可在兄弟中复用。
            groups = {(frozenset(), zero)}
            for used, heights in tuple(built):
                groups |= {(s | used, tuple(map(max, h, heights))) for s, h in groups}
            for used, heights in groups:
                if len(used) != n - 1:
                    continue
                for v in allowed - no - used:
                    work = used | {v}
                    if any(work <= s and v in failed for s, _, failed in rows):
                        continue
                    height = tuple(
                        min(d, h + int(h > 0 or v in entries[r]))
                        for h, r in zip(heights, directions, strict=True)
                    )
                    if any(
                        h == d
                        and v in stop[r]
                        and any(work <= s for key, s in forbidden if key == r)
                        for r, h in zip(directions, height, strict=True)
                    ):
                        continue
                    built.add((work, height))
                    # 根名只在验证成功与子树最终禁项时有用。
                    yes = yes - {v}
        if yes:
            return False
    return True


def check_separation():
    e = frozenset("abxy")
    entries = {"A": {"a"}, "B": {"b"}}
    stop = {"A": {"x"}, "B": {"y"}}
    # 所有姓名都在这行成功。x 只有 a,x 可用时已能交，y 同理。
    base = [(e, e, frozenset())] + [
        (frozenset(t), frozenset(last), frozenset())
        for t, last in (("ax", "x"), ("by", "y"))
    ]
    # 只开 x 或只开 y 时分别失败。
    rows = base + [(frozenset(v), frozenset(), frozenset(v)) for v in "xy"]
    # 要把两方向分开，只需试最小的可能占用集。
    deny_a = {("A", frozenset("ax"))}
    deny_b = {("B", frozenset("by"))}
    for test in (deny_a, deny_b):
        assert not fits_whole_rows(rows, entries, stop, 2, test)
        assert fits_whole_rows(base, entries, stop, 2, test)
    assert fits_whole_rows(rows, entries, stop, 2, set())
    # 把两份窄许可放宽为均可使用 a,b，两个方向仍各达标，可能共享。
    shared = [(e, e, frozenset())] + [
        (e - {r}, frozenset(), frozenset(v)) for r, v in zip("ab", "xy", strict=True)
    ]
    assert fits_whole_rows(shared, entries, stop, 2, deny_a | deny_b)
    for r in entries:
        assert not fits_whole_rows(shared, entries, stop, 2, {(r, e)})
    print("两个不同终点都到第二步。限定各自许可可保证分开，放宽后允许共用。")


def families():
    """列举四项例子的两类许可均相同的生成记录。"""
    for label in ("a", "b"):
        g = named_graph(dict(a=[""], b=[""], m=["a"], v=["abm"]))
        g["m", 1] = [[("b", 0)]]
        g["v", 0] = [[("a", 0), ("b", 0), ("m", int(label == "b"))]]
        yield g
    yield named_graph(dict(a=[""], b=[""], m=["a", "b"], v=["abm"]))


def depths(graph, entries, target="v"):
    @lru_cache(None)
    def solve(v, direction):
        path = 1 if v[0] in entries[direction] else 0
        for option in graph[v]:
            for u in option:
                d = solve(u, direction)
                if d:
                    path = max(path, 1 + d)
        return path

    return tuple(
        max(solve(v, r) for v in graph if v[0] == target) for r in sorted(entries)
    )


def check_use():
    e = frozenset("abmv")
    caps = subsets(e)[::-1]
    gs = list(families())
    observed = lists(gs[0], caps)
    assert all(lists(g, caps) == observed for g in gs[1:])
    entries = {"A": {"a"}, "B": {"b"}}
    stop = {r: {"v"} for r in entries}
    assert [depths(g, entries) for g in gs] == [(3, 2), (2, 3), (3, 3)]
    forced = direct(observed)[1]
    assert frozenset("ab") not in group_claims(observed, "m")[1]
    assert group_claims(observed, "m")[2] == {frozenset("a"), frozenset("b")}
    assert group_claims(observed, "v")[2] == {frozenset("abm")}
    split = next(families())
    split["v", 0] = [[("m", 0)]]
    assert ("a", "v") not in edges(split) and ("a", "v") in direct(lists(split, caps))[
        1
    ]
    assert forced == {("a", "m"), ("b", "m"), ("m", "v"), ("a", "v"), ("b", "v")}
    full = constraints(e, caps, gs[0])
    sparse = [
        (e, e, frozenset()),
        (e - {"m"}, frozenset(), frozenset("v")),
        (frozenset("mv"), frozenset(), frozenset("m")),
    ]
    # 只须迫使 v 经过 m，且 m 经过 a、b 之一。另两项单删迫使两个方向都能走到第二层。
    partial = sparse + [(e - {u}, frozenset(), frozenset("v")) for u in "ab"]
    for rows in (full, sparse, partial):
        for d in (1, 2, 3, 4):
            for blocked in subsets(entries):
                assert compatible(rows, entries, stop, d, blocked) == fits_whole_rows(
                    rows, entries, stop, d, {(r, e) for r in blocked}
                )
        assert compatible(rows, entries, stop, 3, {"A"})
        assert compatible(rows, entries, stop, 3, {"B"})
        assert not compatible(rows, entries, stop, 3, {"A", "B"})
        assert compatible(rows, entries, stop, 4, {"A", "B"})
    for direction in entries:
        assert not compatible(full, entries, stop, 2, {direction})
        assert compatible(sparse, entries, stop, 2, {direction})
        assert not compatible(partial, entries, stop, 2, {direction})
    print(
        "四项工作，16 份许可相同。给定入口后的实际长度",
        [depths(g, entries) for g in gs],
    )
    print(
        "全部行/仅三行都保证至少一条三步，不能指定哪条。可换用全表强制边",
        sorted(forced),
    )


def edges(graph):
    return {(u[0], v[0]) for v, alts in graph.items() for p in alts for u in p}


def check_three():
    """固定三项，允许所有先后、允许浅路遮住深路。只测八次全开关和两种小观察。"""
    seen = {}
    caps = subsets("abc")[::-1]
    for order in permutations("abc"):
        pools = [subsets(subsets(order[:i]))[1:] for i in range(3)]
        for rules in product(*pools):
            g = named_graph(dict(zip(order, rules, strict=True)))
            seen[tuple(sorted(zip(order, rules, strict=True)))] = g
    for sel in (caps, [s for s in caps if len(s) >= 2], [caps[0], frozenset("c")]):
        groups = {}
        for g in seen.values():
            key = tuple(lists(g, sel))
            groups.setdefault(key, []).append(g)
        for rows, graphs in groups.items():
            check_groups(rows, graphs)
            collection = [edges(g) for g in graphs]
            assert direct(rows) == (
                set.union(*collection),
                set.intersection(*collection),
            )
        print(
            "三项有向无环记录、所查许可行、不同观察数", len(seen), len(sel), len(groups)
        )

    # a→b→c。删 a 后 c 消失，但没有直接 a→c 的保证。
    g = named_graph(dict(a=[""], b=["a"], c=["b"]))
    possible, forced = direct(lists(g, caps))
    assert forced == {("a", "b"), ("b", "c")}
    assert possible == forced | {("a", "c")}


def check_manuscript(path):
    src = [""] + checked(path, 0).read_text(encoding="utf8").splitlines()
    ops, chosen = contrasts(src, 1519, 1530, 1613)
    a, b, v = chosen
    assert [src[k].split("=")[0].strip() for k in (1519, 1522, 1528)] == chosen
    domain = frozenset(chosen)
    assert ops[v] == (a, b) and all(set(ops[u]).isdisjoint(ops) for u in (a, b))
    rows = []
    for s in subsets(domain)[::-1]:
        got = set()
        for col, pair in ops.items():
            if col in s and all(x not in ops or x in got for x in pair):
                got.add(col)
        rows.append((s, frozenset(got)))
    # 拿到名单以后再算直接边，推断过程不看原式和给定次序。
    assert direct(rows) == ({(a, b), (b, a), (a, v), (b, v)}, {(a, v), (b, v)})
    limited = [p for p in rows if p[0] in (domain, frozenset({v}))]
    assert group_claims(rows, v)[2] == {frozenset({a, b})}
    assert group_claims(limited, v)[1:] == (set(), set())
    assert not direct(limited)[1]
    assert all(
        compatible([(s, x, s - x) for s, x in limited], {r: {r}}, {r: {v}}, 2, {r})
        for r in (a, b)
    )
    assert not compatible(
        [(s, x, s - x) for s, x in limited],
        {r: {r} for r in (a, b)},
        {r: {v} for r in (a, b)},
        2,
        {a, b},
    )
    print("同版减式。两行不强制具名直接边，八行强制", sorted(direct(rows)[1]))


if __name__ == "__main__":
    check_use()
    check_separation()
    check_three()
    check_manuscript(Path(argv[1]))
