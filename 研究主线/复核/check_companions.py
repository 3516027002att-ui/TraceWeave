"""只检查 6 个带编号事件。由块本身预测，与逐份保留事件的应答对照。
python -B -X utf8 check_companions.py
不读取或生成任何真实家长的日记录。无第三方依赖。
"""

from collections import Counter
from itertools import combinations
from math import comb


def partitions(mask):
    """用包含最低位的块分解余集，块为整数掩码。"""
    if not mask:
        yield frozenset()
        return
    first = mask & -mask
    rest = mask ^ first
    part = rest
    while True:
        for p in partitions(rest ^ part):
            yield p | {part | first}
        if not part:
            break
        part = (part - 1) & rest


def members(p, size):
    return sum(g for g in p if g.bit_count() == size)


def theory(p, q):
    h = min(g.bit_count() for g in p ^ q)
    dk = 0 if len(p) != len(q) else h
    if h == 1:
        dl = int(members(p, 1).bit_count() == members(q, 1).bit_count())
    elif h == 2:
        dl = 1 + int(members(p, 2) == members(q, 2))
    else:
        dl = h - 1
    return h, dk, dl, h - 1


def reply(p, removed):
    blocks = [g & ~removed for g in p if g & ~removed]
    ids = sum(g for g in blocks if g.bit_count() == 1)
    return len(blocks), ids.bit_count(), ids


def first_change(out1, out2):
    # 每层有相同删除数，层内所有许可使用同一次删法，记录逐项对齐。
    return tuple(
        next(d for d, (a, b) in enumerate(zip(out1, out2, strict=True)) if a[j] != b[j])
        for j in range(3)
    )


def main():
    n = 6
    groups = list(partitions((1 << n) - 1))
    assert len(set(groups)) == len(groups) == 203
    masks = [[u for u in range(1 << n) if u.bit_count() == d] for d in range(4)]
    assert [len(r) for r in masks] == [1, 6, 15, 20]
    values = {
        p: [list(zip(*(reply(p, u) for u in row), strict=True)) for row in masks]
        for p in groups
    }
    counts = Counter()
    for p, q in combinations(groups, 2):
        h, *wanted = theory(p, q)
        answer = first_change(values[p], values[q])
        assert answer == tuple(wanted), (p, q, answer, wanted)
        counts[h, *answer] += 1
    # OpenCode Go DeepSeek 另用有序元组枚举并保留每一行样例，未提供上面的预测式。
    external = {
        (1, 0, 0, 0): 12398,
        (1, 0, 1, 0): 930,
        (1, 1, 0, 0): 3075,
        (1, 1, 1, 0): 2860,
        (2, 0, 1, 1): 510,
        (2, 2, 1, 1): 525,
        (2, 2, 2, 1): 150,
        (3, 0, 2, 2): 10,
        (3, 3, 2, 2): 45,
    }
    assert counts == external and sum(counts.values()) == comb(203, 2)
    # 四个可换搭档的事件，另两人为单人日。或六个事件全在双人日。
    assert counts[2, 2, 2, 1] == comb(6, 4) * comb(3, 2) + comb(15, 2)
    assert counts[3, 3, 2, 2] == comb(comb(6, 3) // 2, 2)
    for key in sorted(counts):
        print("h, dK, dL, dA", key, counts[key])
    print(
        "分块",
        len(groups),
        "答复",
        len(groups) * sum(map(len, masks)),
        "配对",
        sum(counts.values()),
    )

    # 九枚，行与列分别代表两份安排。按组消去一人或两人。
    row = frozenset((7, 56, 448))
    col = frozenset((73, 146, 292))
    assert theory(row, col) == (3, 3, 2, 2)
    for r in [0, *(1 << i for i in range(9))]:
        assert reply(row, r) == reply(col, r) == (3, 0, 0)
    assert (reply(row, 3), reply(col, 3)) == ((3, 1, 4), (3, 0, 0))
    assert (reply(row, 7), reply(col, 7)) == ((2, 0, 0), (3, 0, 0))


if __name__ == "__main__":
    main()
