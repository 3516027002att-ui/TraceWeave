"""由原表检查哪些后续问题可由汇总恢复。全部替代配法只在内存构造。
python -B check_fine_sources.py 论文.pdf
使用同目录 check_fine.py。只读指定版本。抽样权重与真实个体身份都未设定。
"""
from collections import Counter, defaultdict
from itertools import combinations, product
from pathlib import Path
from sys import argv

from check_fine import mean, records


def fixed_column_sets(table):
    return tuple(tuple(sorted(col)) for col in zip(*table, strict=True))


def admissible(table):
    """每行和固定，每列的多重集固定。按行回溯，同一周相同的数不可区分。"""
    columns = fixed_column_sets(table)
    options = [sorted(set(col)) for col in columns]
    per_sum = defaultdict(list)
    for row in product(*options):
        per_sum[sum(row)].append(row)
    available = [Counter(col) for col in columns]

    def visit(prefix):
        if len(prefix) == len(table):
            yield prefix
            return
        for r in per_sum[sum(table[len(prefix)])]:
            if any(col[v] == 0 for col, v in zip(available, r)):
                continue
            for col, v in zip(available, r):
                col[v] -= 1
            yield from visit(prefix+(r,))
            for col, v in zip(available, r):
                col[v] += 1

    yield from visit(())


def certs(data, target, truth, fields, max_size=3):
    """观察过实际原表后，找出最少哪些格可使目标唯一，位置费用取一。"""
    wrong = [m for m in data if target(m) != target(truth)]
    for k in range(max_size+1):
        sols = [s for s in combinations(fields, k) if not any(
            all(m[i][j] == truth[i][j] for i, j in s) for m in wrong)]
        if sols:
            return sols
    raise RuntimeError("尚未找到见证")


def groups(data, fields):
    d = defaultdict(list)
    for table in data:
        d[tuple(table[i][j] for i, j in fields)].append(table)
    return d


def separates(data, target, fields):
    answers = {}
    for table in data:
        key = tuple(table[i][j] for i, j in fields)
        value = target(table)
        if answers.setdefault(key, value) != value:
            return False
    return True


def check(path):
    _, weeks = records(path)
    earlier = tuple(mean(row[:4]) for row in weeks[:6])
    orig = tuple(tuple(row[4:8]) for row in weeks[:6])
    # 第一类反例只固定每园阶段和。把第 4 园的 11 项从第 6 周放至第 7 周。
    moved = list(orig)
    moved[3] = (6, 13, 19, 22)
    assert orig[3] == (6, 24, 8, 22)
    assert list(map(sum, orig)) == list(map(sum, moved))
    assert [sum(col) for col in zip(*orig)] == [39, 68, 85, 103]
    assert [sum(col) for col in zip(*moved)] == [39, 57, 96, 103]
    # 第二类反例另固定逐周的全部数值，仅让园号未知。
    choices = list(admissible(orig))
    assert len(set(choices)) == len(choices) == 367 and orig in choices
    assert all(fixed_column_sets(t) == fixed_column_sets(orig) and
               list(map(sum, t)) == list(map(sum, orig)) for t in choices)

    def reached(t):
        return tuple(i+1 for i, row in enumerate(t) if row[2] >= 2*earlier[i])

    alt = ((2, 9, 15, 12), (8, 5, 14, 9), (3, 11, 9, 18)) + orig[3:]
    assert alt in choices and reached(orig) == (2, 5) and reached(alt) == (1, 2, 5)
    answers = {t: reached(t) for t in choices}
    print("合规配法数", len(choices), "按园号分组", sorted(Counter(answers.values()).items()))
    fields = list(product(range(6), range(4)))
    fixed = [(i+1,j+5) for i,j in fields if len({t[i][j] for t in choices}) == 1]
    assert fixed == [(5,5), (5,7)]
    print("所有配法都相同的格", fixed)
    targets = [
        ("第七周总数", lambda t: sum(x[2] for x in t), 1, 0, 1),
        ("达到两倍的园数", lambda t: len(answers[t]), 4, 2, 8),
        ("达到两倍的园号", answers.get, 8, 2, 5),
        ("第七周按园还原", lambda t: tuple(x[2] for x in t), 87, 3, 24),
        ("全部24格", lambda t: t, 367, 3, 7)
    ]
    for name, target, nlabels, size, count in targets:
        found = certs(choices, target, orig, fields)
        assert len({target(t) for t in choices}) == nlabels
        assert len(found[0]) == size and len(found) == count
        print(name, "答案数", nlabels, "原表上最少格数", size, "解数", count)
        if name == "达到两倍的园号":
            assert not set.intersection(*map(set,found))
            for s in found:
                print("   ", [(i+1, j+5, orig[i][j]) for i, j in s],
                      "尚有", len(groups(choices, s)[tuple(orig[i][j] for i,j in s)]), "种配法")
    # 任何两次查询（包括第二格随第一格结果而定）不能在每张表上唯一恢复园号。
    for first in fields:
        assert any(not any(separates(branch, answers.get, [second]) for second in fields)
                   for branch in groups(choices, [first]).values())
    triples = [s for s in combinations(fields, 3) if separates(choices, answers.get, s)]
    assert triples == [((0,2),(1,2),(5,2))]
    print("唯一通用三格", [(i+1, j+5) for i,j in triples[0]])


if __name__ == "__main__":
    if len(argv) != 2:
        raise SystemExit("用法  python -B check_fine_sources.py 论文.pdf")
    check(Path(argv[1]))
