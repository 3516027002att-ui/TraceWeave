"""表 1 的逐日相容记录，另核费用假设和接收方。均为已见材料的诊断。
python -B -X utf8 check_fine_days.py fine.pdf
"""

from collections import Counter, defaultdict
from fractions import Fraction as Q
from itertools import combinations
from math import comb
from pathlib import Path
from sys import argv

from check_fine_anova import predict, table


def allocations(total, days):
    """按隔板列出日期有标记、事件无标记的分布。"""
    for bars in combinations(range(total + days - 1), days - 1):
        edges = (-1, *bars, total + days - 1)
        yield tuple(y - x - 1 for x, y in zip(edges, edges[1:]))


def quantities(x):
    return (sum(v > 0 for v in x), x.count(1), sum(comb(v, 2) for v in x))


def count(n, d, k, solo):
    if not 0 <= solo <= k <= d:
        return 0
    if k == solo:
        return comb(d, k) if n == k else 0
    if n < 2 * k - solo:
        return 0
    return comb(d, k) * comb(k, solo) * comb(n - k - 1, k - solo - 1)


def nine():
    tally = Counter()
    by_pair = defaultdict(dict)
    for x in allocations(9, 5):
        k, solo, p = quantities(x)
        tally[k, solo] += 1
        by_pair[k, p][tuple(sorted(x, reverse=True))] = solo
    assert sum(tally.values()) == comb(13, 4) == 715
    for k in range(6):
        for solo in range(6):
            assert count(9, 5, k, solo) == tally[k, solo]
    ambiguous = {u: v for u, v in by_pair.items() if len(set(v.values())) > 1}
    assert ambiguous == {(3, 12): {(4, 4, 1, 0, 0): 1, (5, 2, 2, 0, 0): 0}}
    print("9次的有序分布", sum(tally.values()), sorted(tally.items()))
    print("同K和P仍有不同L的全部降序分布", ambiguous)
    x = (1, 1, 1, 1, 2, 2, 2, 2, 3)
    y = (1, 1, 1, 1, 2, 2, 1, 3, 3)

    def profile(days):
        return tuple(days.count(i) for i in range(1, 6))

    assert x[-1] == y[-1] == 3 and sum(i != j for i, j in zip(x, y, strict=True)) == 2
    assert quantities(profile(x)) == (3, 1, 12) and quantities(profile(y)) == (3, 0, 12)
    # 其余日程不变，改两人到达分钟数。教师等到最后一人是附加的物理模型。
    for u, delta in [((25, 23, 12), 2), ((25, 18, 17), 7)]:
        assert len(u) == 3 and min(u) > 10 and sum(u) == 60 and max(u) == 25
        assert max(u) - max(u[1:]) == delta


def together_bounds(total, days):
    low = 0 if total <= days else total - days + 1
    high = total if total >= 2 else 0
    return low, high


def stage_bounds(rows, start):
    assert start in (1, 5, 13, 17)  # 不将第11周折算数倒推为真实次数。
    totals = [s for r in rows for s in r[start - 1 : start + 3]]
    lo, hi = map(sum, zip(*(together_bounds(s, 5) for s in totals), strict=True))
    return sum(totals), lo, hi


def plan(active, spread):
    """前8周每周同一组 active 人各迟一次，每个非空日最少两人。"""
    k = min(5, active // 2) if spread else 1
    assert active >= 2 and k >= 1
    return (active - 2 * (k - 1),) + (2,) * (k - 1) + (0,) * (5 - k)


def build(sizes, weekly, spread_before, spread_after):
    result = [row.copy() for row in weekly]
    outcomes = []
    for start, spread in [(0, spread_before), (4, spread_after)]:
        nk = late = on = all_days = 0
        for i, n in enumerate(sizes[:6]):
            for w in range(start, start + 4):
                total = weekly[i][w]
                assert 2 <= total <= n
                loads = plan(total, spread)
                # 弄清每个家长的周次数和相邻人的身份，按人回数，另用公式核对。
                someone = 0
                days = [day for day, size in enumerate(loads) for _ in range(size)]
                assert len(days) == total
                for day in range(5):
                    for who in range(n):
                        here = who < total and days[who] == day
                        other = loads[day] - int(here) > 0
                        late += int(here and other)
                        on += int(not here and other)
                        someone += int(other)
                k, solo, _ = quantities(loads)
                assert solo == 0 and someone == n * k - solo
                nk += someone
                all_days += n * 5
                result[i][w] = len(days)
        assert nk == late + on
        outcomes.append((late, on, all_days - late, nk))
    assert result == weekly
    assert predict(sizes, result) == predict(sizes, weekly)
    return outcomes


def stages(sizes, weekly):
    assert all(max(row[:8]) <= n for n, row in zip(sizes, weekly, strict=True))
    cases = [stage_bounds(weekly[:6], s) for s in (1, 5, 13, 17)]
    assert cases == [(192, 95, 192), (295, 200, 295), (467, 371, 467), (449, 353, 449)]
    print("处理组周表及同日另有人迟到的人次上下界", cases)
    assert (cases[1][1] - cases[0][2], cases[1][2] - cases[0][1]) == (8, 200)
    # 这条8次的保证依赖可用天数。周表直接核日数假设的影响。
    for d in (5, 6):
        low = sum(together_bounds(v, d)[0] for r in weekly[:6] for v in r[4:8])
        print("假设每周至多", d, "天，前后差下界", low - 192)
    up = build(sizes, weekly, False, True)
    down = build(sizes, weekly, True, False)
    assert up == [(192, 616, 3848, 808), (295, 3000, 3745, 3295)]
    assert down == [(192, 2646, 3848, 2838), (295, 513, 3745, 808)]
    for history, sign in ((up, 1), (down, -1)):
        rates = [Q(b, d) for _, b, d, _ in history]
        assert sign * (rates[1] - rates[0]) > 0
        print(
            "两段(同日另有人迟到的人次,准时且有人迟到,准时人日,所有人日中有别人迟到)",
            history,
            "准时者比例",
            [f"{float(v):.2%}" for v in rates],
        )


def costs():
    # 某一位是否独自迟到，和所有人移除一次的成本变化之和，是不同的问题。
    def contrast(g):
        return sum(u * g[u - 1] for u in (4, 4, 1)) - sum(
            u * g[u - 1] for u in (5, 2, 2)
        )

    for e in map(Q, ("0", "1/10", "1/9", "1/4", "1/3")):
        assert contrast([1, e, 0, 0, e]) == 1 - 9 * e
        assert contrast([1, e, 0, 0, 0]) == 1 - 4 * e
    # 两种时长的单人等候，其他人已到时取最大值。共用成本可由两条次序恢复。
    a, b = 12, 25
    assert a + (max(a, b) - a) == b + (max(a, b) - b)
    assert max(a, b) - a == 13 and Q(13, b) == Q(13, 25)


def check(path):
    pages, sizes, weekly = table(path)
    assert "one of the teachers had to wait" in pages[3]
    assert "multiplied by the total delay" in pages[10]
    assert "not the only one" in pages[12] and "almost zero" in pages[12]
    nine()
    stages(sizes, weekly)
    costs()


if __name__ == "__main__":
    if len(argv) != 2:
        raise SystemExit("用法  python -B -X utf8 check_fine_days.py fine.pdf")
    check(Path(argv[1]))
