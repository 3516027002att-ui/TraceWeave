"""预先确定的重排和复查机会。名次与标签均从零起，绝不以核验标签给打分器选位置。"""

from collections import defaultdict
from math import fsum, isfinite
from itertools import combinations

from propose_pair_readings import LIMIT, blocks, preference, reorder


def heads(qr, qs, ki, kj):
    """给定已配到实际键头的八行向量。向量已做旋转位置编码。"""
    assert all(len(arr) == 8 for arr in (qr, qs, ki, kj))
    scores = []
    for r, s, i, j in zip(qr, qs, ki, kj, strict=True):
        assert len(r) == len(s) == len(i) == len(j) == 256
        val = (
            fsum(
                (float(a) - float(b)) * (float(c) - float(d))
                for a, b, c, d in zip(r, s, i, j, strict=True)
            )
            / 16
        )
        assert isfinite(val)
        scores.append(val)
    return scores, fsum(scores) / 8


def internal(cs, states):
    values = {}
    by_head = {}
    for group in blocks(cs):
        for k in group:
            r, s, i, j = cs[k]["positions"]
            by_head[k], values[k] = heads(
                states["q"][r], states["q"][s], states["k"][i], states["k"][j]
            )
    return dict(
        order=reorder(cs, values),
        per_head=by_head,
        scores=values,
        orientation={k: preference(d) for k, d in values.items()},
    )


def reachable(cs, limit=LIMIT):
    fixed = set(range(min(limit, len(cs))))
    movable = []
    for group in blocks(cs):
        n = len(fixed & set(group))
        if 0 < n < len(group):
            fixed.difference_update(group)
            movable.append((n, group))
    return sorted(fixed), movable


def ceiling(cs, admissible, limit=LIMIT):
    """最多三条外部登记项。按接收组限交一次，按同一登记项限收一次。允许同级任意重排。
    admissible[k] 为第 k 份封存组若获名额能完整对应的登记项编号。缺项不默认为真。
    """
    fixed, change = reachable(cs, limit)

    def best(bins):
        reachable_masks = {0}
        for cap, items in bins:
            reached = {(m, 0) for m in reachable_masks}
            for index in items:
                for mask, used in list(reached):
                    if used == cap:
                        continue
                    for label in admissible.get(index, ()):
                        assert 0 <= label < LIMIT
                        bit = 1 << label
                        if not (mask & bit):
                            reached.add((mask | bit, used + 1))
            reachable_masks = {m for m, _ in reached}
        return max(int.bit_count(x) for x in reachable_masks)

    old = best([(1, [i]) for i in range(min(limit, len(cs)))])
    new = best([(1, [i]) for i in fixed] + change)
    assert old <= new <= min(limit, LIMIT)
    return old, new


def selftest():
    # 第 1、3、4 名可换，第 2 名固定，第 5、6 名在下一层。排名在程序里从 0 起。
    cs = [
        dict(status=s, key=[score, 0])
        for s, score in (
            ("movable", -3),
            ("late", -3),
            ("movable", -3),
            ("movable", -3),
            ("movable", -2),
            ("movable", -2),
        )
    ]
    assert reachable(cs) == ([1], [(2, [0, 2, 3])])
    assert reorder(cs, {0: 3, 2: 2, 3: -4, 4: 9, 5: 10}) == [3, 1, 0]
    assert ceiling(cs, {0: [0], 1: [1], 3: [0], 4: [2]}) == (2, 2)
    assert ceiling(cs, {0: [0], 1: [1], 3: [2], 4: [2]}) == (2, 3)
    assert ceiling(cs, {0: [0, 1], 2: [0], 3: [2]}) == (2, 2)
    # 不改变覆盖却改变内部审查顺序。等幅和阈值内并列均交还原文字序。
    q = [[1] * 256 for _ in range(8)]
    k = [[2] * 256 for _ in range(8)]
    z = [[0] * 256 for _ in range(8)]
    assert heads(q, z, k, z) == ([32.0] * 8, 32)
    assert heads(q, z, z, k) == ([-32.0] * 8, -32)
    assert reorder(cs, {0: 0, 2: 1e-5, 3: -1e-4, 4: 0, 5: 0}) == [0, 1, 2]
    # 最多三组核验。独立枚举小表，交叉检查上界。
    from itertools import product

    def brute(allowed):
        wins = defaultdict(int)
        for pair in combinations((0, 2, 3), 2):
            for picks in product(*[[None] + allowed[i] for i in [*pair, 1]]):
                wins[pair] = max(wins[pair], len(set(picks) - {None}))
        return wins[(0, 2)], max(wins.values())

    for flags in product(([], [0], [1], [0, 1], [2]), repeat=4):
        yes = dict(enumerate(flags))
        assert ceiling(cs, yes) == brute(yes)
    print("slot and head checks OK")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("keep assertions")
    selftest()
