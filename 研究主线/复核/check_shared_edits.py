"""对两处原文变动和三处同值歧义做小型精确核算。
python -B -X utf8 check_shared_edits.py [Attention论文集.pdf]
只读已有材料。不把合成的配对或替换算成原作者的陈述。
"""

from itertools import combinations, permutations, product
from fractions import Fraction
from pathlib import Path
import re
from sys import argv


def output(h, c):
    return tuple(c[i] for i in h)


def observe(H, edits, fixed):
    """固定接法时同一 h 交完整表。否则每回只报告该次有哪些完整答复。"""
    if fixed:
        return frozenset(tuple(output(h, c) for c in edits) for h in H)
    return tuple(frozenset(output(h, c) for h in H) for c in edits)


def sign(h):
    return (-1) ** sum(a > b for a, b in combinations(h, 2))


def trials(hypotheses):
    for r in range(1, len(hypotheses) + 1):
        yield from map(frozenset, combinations(hypotheses, r))


def matrix_rank(rows):
    """只处理至多六列的小整数表。"""
    basis = {}
    for row in rows:
        v = list(map(Fraction, row))
        for i, u in sorted(basis.items()):
            v = [x - v[i] * t for x, t in zip(v, u, strict=True)]
        j = next((k for k, x in enumerate(v) if x), None)
        if j is not None:
            basis[j] = [x / v[j] for x in v]
    return len(basis)


def rank(H, edits):
    return matrix_rank(
        [int(output(h, c) == answer) for h in H]
        for c in edits
        for answer in {output(h, c) for h in H}
    )


def separates(H, edits):
    """按投影中某一项有且只有该配对可给出。"""
    return all(
        any(all(h == g or output(h, c) != output(g, c) for g in H) for c in edits)
        for h in H
    )


def whole_family(H, edits):
    return len({observe(h, edits, False) for h in trials(H)}) == 2 ** len(H) - 1


def two():
    # 每项可以从前两个位置中选一个。允许两次同取一处。
    a, b = "拿來", "送來"
    H = list(product((0, 1), repeat=2))
    diagonal = [(a, a), (b, b)]
    diff = [(a, b), (b, a)]
    assert len({observe([h], diagonal, True) for h in H}) == 1
    for c in diff:
        assert len({output(h, c) for h in H}) == len(H) == 4
    # 一次单改，4 种接法的变化恰为四个互不相同的字段集合。
    assert [
        {
            j
            for j, (u, v) in enumerate(
                zip(output(h, diagonal[0]), output(h, diff[0]), strict=True)
            )
            if u != v
        }
        for h in H
    ] == [set(), {1}, {0}, {0, 1}]
    print("两处同写或合写，只见一类。分开一处后四类均可区分。")


def three():
    H = tuple(permutations(range(3)))
    a, b = [frozenset(h for h in H if sign(h) == s) for s in (1, -1)]
    edits = list(product((0, 1), repeat=3))
    assert observe(a, edits, False) == observe(b, edits, False)
    for c in edits:
        assert sorted(output(h, c) for h in a) == sorted(output(h, c) for h in b)
    assert all(observe(a, [c], True) == observe(b, [c], True) for c in edits)
    assert observe(a, [(0, 0, 1), (0, 1, 0)], True).isdisjoint(
        observe(b, [(0, 0, 1), (0, 1, 0)], True)
    )
    assert observe(a, [(0, 1, 2)], False) != observe(b, [(0, 1, 2)], False)
    assert rank(H, edits) == 5
    parts = list(trials(H))
    outcomes = {h: observe(h, edits, False) for h in parts}
    conflicts = [
        (u, v)
        for u, v in combinations(parts, 2)
        if not (u & v) and outcomes[u] == outcomes[v]
    ]
    assert len(conflicts) == 1 and set(conflicts[0]) == {a, b}
    print(
        "三处二值：非空候选族、不同观测表、歧义且不交的族对、概率矩阵秩",
        len(parts),
        len(set(outcomes.values())),
        len(conflicts),
        rank(H, edits),
    )
    # 检查每份可容配对拦住的范围，不引入独立文章。
    for allowed in parts:
        assert separates(allowed, edits) == whole_family(tuple(allowed), edits)
        assert (rank(tuple(allowed), edits) == len(allowed)) == (len(allowed) < 6)
    restricted = [h for h in H if h[0] != 0]
    assert len(restricted) == 4 and separates(restricted, edits)
    short = [h for h in H if h != (0, 1, 2)]
    assert rank(short, edits) == 5 and not separates(short, edits)
    assert observe(short, edits, False) == observe(
        [h for h in short if h != (1, 2, 0)], edits, False
    )
    print(
        "禁止一份完整排列，概率可辨而可能集合仍有反例。禁止一条指定连接，四份均可单独辨认。"
    )


def on_cycle(h, c, allowed):
    """只适用于全部匹配由各边及一一性约束的情形，返回能沿同色环移走的来源。"""
    n = len(h)
    x = [[False] * n for _ in h]
    for j, u in enumerate(h):
        for v in range(n):
            x[u][v] = (j, v) in allowed and u != v and c[u] == c[v]
    for w, i, j in product(range(n), repeat=3):
        if x[i][w] and x[w][j]:
            x[i][j] = True
    return {i for i in range(n) if x[i][i]}


def edge_tests():
    """独立比较一般用途题能否由每次的答复集合判定和定向证据条件。"""
    H = tuple(permutations(range(3)))
    edits = list(product((0, 1), repeat=3))
    known = []
    for assignment in (
        H,
        tuple(h for h in H if h[0] != 0),
        tuple(h for h in H if h[2] == 2),
    ):
        allowed = {(j, v) for h in assignment for j, v in enumerate(h)}
        assert set(assignment) == {h for h in H if set(enumerate(h)) <= allowed}
        for h in assignment:
            for c in edits:
                friends = [g for g in assignment if output(g, c) == output(h, c)]
                move = {v for j, v in enumerate(h) if any(g[j] != v for g in friends)}
                assert move == on_cycle(h, c, allowed)
        for menu in (edits, [(0, 0, 1)], [(1, 0, 0), (0, 0, 1)]):
            classes = {}
            for S in trials(assignment):
                classes.setdefault(observe(S, menu, False), []).append(S)
            for goal in trials(assignment):
                decidable = all(
                    len({bool(S & goal) for S in equiv}) == 1
                    for equiv in classes.values()
                )
                direct = all(
                    any(
                        all(
                            output(h, c) != output(g, c) for g in set(assignment) - goal
                        )
                        for c in menu
                    )
                    for h in goal
                )
                assert direct == decidable
            known.append(len(classes))
    print("三种允许边和三种可用编辑的不同答复数", known)
    c = (1, 0, 0)
    ident = tuple(range(3))
    assert on_cycle(ident, c, set(product(range(3), repeat=2))) == {1, 2}
    # 一次编辑若只要知道来源 0 交到哪里，这件事在每次完整回答中都已确定。
    assert len({observe(S, [c], False) for S in trials(H)}) == 7
    # 允许持久的接法，但每次擅自重新挑一次合法读法，等同于丢了它的身份。
    # 若对非空族只报“可能存在一条深路”，无需区分两条都达标的接法。
    g0 = {h for h in H if h[0] == 0}
    assert len(g0) == 2 and not separates(H, [c])
    assert all((output(h, c)[0] == 1) == (h in g0) for h in H)


def min_colors(n, k):
    H = tuple(permutations(range(n)))
    good = {h for h in H if h[:k] == tuple(range(k))}
    for q in range(1, n + 1):
        covered = set()
        for c in product(range(q), repeat=n):
            bad = {output(g, c) for g in H if g not in good}
            covered.update(h for h in good if output(h, c) not in bad)
        if covered == good:
            return q
    raise ValueError()


def linked():
    for n in range(2, 5):
        vals = [min_colors(n, k) for k in range(1, n + 1)]
        assert vals == [min(k + 1, n) for k in range(1, n + 1)]
        print("需同时保住前 k 条连接，最少可区分填词数", n, vals)
    # 错开地给出三条传入线索。未绑定的检查各有假见证，却没有一份能把三项交齐。
    identity = (0, 1, 2)
    H = tuple(permutations(range(3)))
    good = frozenset(H)
    bad = good - {identity}
    edits = list(product((0, 1), repeat=3))
    assert observe(good, edits, False) == observe(bad, edits, False)
    assert observe(good, edits, True) != observe(bad, edits, True)
    # 让每份替换仍换 1 字。只用两个相互绑定的替换就能区分。
    linked_edits = [(1, 0, 0), (0, 1, 0)]
    assert len(observe(good, linked_edits, True)) == 6
    assert len(observe(bad, linked_edits, True)) == 5
    assert all(len(observe(good, [c], True)) < 6 for c in edits)


def natural(path):
    from check_table3 import extract, recover
    from check_role_transport import read_pages

    pages = read_pages(path)
    fields = [
        (k, m.groups())
        for k, s in pages.items()
        for m in re.finditer(
            r"\b([a-z]+), ([a-z]+) and ([a-z]+)\b(?:[^.]{0,100}?) to "
            r"([a-z]+), ([a-z]+) and ([a-z]+) dimensions, respectively\b",
            s,
        )
    ]
    ((page, terms),) = fields
    names, labels = terms[:3], terms[3:]
    assert page == 4 and labels == ("dk", "dk", "dv")
    size = {
        m[1]: m[2]
        for s in pages.values()
        for m in re.finditer(r"W ([A-Z]) i ∈Rdmodel×([a-z]+)", s)
    }
    assert tuple(size[s[0].upper()] for s in names) == labels
    rows = recover(extract(path))[1]
    samples = [tuple(r[2][t] for t in labels) for r in rows]
    assert len(samples) == 18 and sum(c[0] != c[2] for c in samples) == 2
    H = tuple(permutations(range(3)))
    compatible = [h for h in H if all(output(h, c) == c for c in samples + [labels])]
    assert compatible == [(0, 1, 2), (1, 0, 2)]
    print("第 4 页两列、第 5 页与表 3 符合的对应", names, labels, compatible)
    # 输入标签为同一符号的两处不可独立取相异值。并非开放二色的全部八种。
    assert rank(H, samples + [labels]) == 3
    assert len({observe([h], samples + [labels], True) for h in H}) == 3
    print("实际列值与符号只给出 3 种可见配对，秩 3。逐项原序另核。")


if __name__ == "__main__":
    if not __debug__ or len(argv) > 2:
        raise SystemExit(__doc__)
    two()
    three()
    edge_tests()
    linked()
    if len(argv) == 2:
        natural(Path(argv[1]))
