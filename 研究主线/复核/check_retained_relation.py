"""只核减式和四个位置各加 0 或 1 的代数对照，无模型、无数据拟合。

python -B -X utf8 check_retained_relation.py manuscript.rmd [fine.pdf tokenizer.json]
另给两项时核对论文原版的页内词号。只传 Rmd 时不做分词。
"""

from collections import defaultdict
from itertools import combinations, product
from pathlib import Path
from sys import argv

from check_hu import checked, contrasts
from check_reuse_width import get_alternatives


def project(x, block):
    return tuple(x[i] for i in block)


def partitions(n):
    if n == 0:
        yield ()
        return
    for blocks in partitions(n - 1):
        for i, a in enumerate(blocks):
            yield blocks[:i] + (a + (n - 1,),) + blocks[i + 1 :]
        yield blocks + ((n - 1,),)


def readable(rows, group, observe, target):
    """以状态同值对连边。返回能逐块读出的最佳键，或一对反例。"""
    equal = defaultdict(list)
    for x in rows:
        equal[observe(x)].append(x)
    codes = []
    for block in group:
        labels = {project(x, block): project(x, block) for x in rows}
        for bucket in equal.values():
            first = labels[project(bucket[0], block)]
            for x in bucket[1:]:
                prev = labels[project(x, block)]
                if prev != first:
                    for item in labels:
                        if labels[item] == prev:
                            labels[item] = first
        codes.append({x: labels[project(x, block)] for x in rows})
    index = {}
    for x in rows:
        key = tuple(c[x] for c in codes)
        if key in index and target(index[key]) != target(x):
            return False, (index[key], x)
        index[key] = x
    return True, len(index)


def check_rows(path):
    src = [""] + checked(path, 0).read_text(encoding="utf-8").splitlines()
    ops, selected = contrasts(src, 1519, 1530, 1613)
    row, col = get_alternatives(path)[selected[-1]]
    assert row == tuple(selected[:2])
    raw = (*ops[row[0]], *ops[row[1]])
    assert len(set(raw)) == 4
    assert (*ops[col[0]], *ops[col[1]]) == (raw[0], raw[2], raw[1], raw[3])
    print("原量、行、列", raw, row, col)
    rows = tuple(product((0, 1), repeat=4))
    data = {}
    for x in rows:
        values = dict(zip(raw, x, strict=True))
        for key, (u, v) in ops.items():
            if u in values and v in values:
                values[key] = values[u] - values[v]
        r = tuple(values[k] for k in row)
        c = tuple(values[k] for k in col)
        result = values[selected[-1]]
        assert result == r[0] - r[1] == c[0] - c[1] == x[0] - x[1] - x[2] + x[3]
        data[x] = (x, r + c, r, c, result)
    groups = (
        ((0,), (1,), (2,), (3,)),
        ((0, 1), (2, 3)),
        ((0, 2), (1, 3)),
        ((0, 1, 2, 3),),
    )
    scores = []
    for j, name in enumerate(("原量", "四差", "行", "列", "最终差")):

        def state(x, j=j):
            return data[x][j]

        checks = [
            readable(rows, group, state, lambda x: data[x][-1]) for group in groups
        ]
        scores.append("".join(str(int(ok)) for ok, _ in checks))
        print(name, scores[-1], "各键数或反例", [val for _, val in checks])
    assert scores == ["1111", "0111", "0101", "0011", "0001"]
    parts = tuple(partitions(4))
    assert len(parts) == len(set(parts)) == 15
    b = (1, -1, -1, 1)
    extra = ((1, -1, 0, 0), (1, 0, -1, 0))

    def all_diffs(x):
        return data[x][1]

    for size, expected in enumerate((3, 2, 1)):
        targets = (b, *extra[:size])

        def later(x, size=size):
            return data[x][-1], data[x][2][: int(size > 0)], data[x][3][: int(size > 1)]

        possible = set()
        for group in parts:
            ok, _ = readable(rows, group, all_diffs, later)
            assert ok == all(
                sum(vec[i] for i in block) == 0 for vec in targets for block in group
            )
            if ok:
                possible.add(group)
        assert len(possible) == expected
        print("增加后用", size, "可行分组", sorted(possible))
    sparse = ((0, 0, 0, 0), (1, 1, 1, 1), (1, 0, 0, 0))
    assert all(
        (all_diffs(x) == all_diffs(y)) == (data[x][-1] == data[y][-1])
        for x, y in combinations(sparse, 2)
    )
    assert [
        readable(sparse, g, all_diffs, lambda x: data[x][-1])[0] for g in groups
    ] == [False, True, True, True]


def check_distances():
    x = ((0, 0), (1, 1), (1, 0), (0, 1))
    y = tuple(a - b for a, b in x)
    assert y == (0, 0, 1, -1)
    assert y[1] - y[2] - y[3] + y[0] == 0
    for n in (3, 4):
        # 乘二后用整数，两个角色各只有一条异值边。
        pairs = list(combinations(range(n), 2))
        observations = [
            (
                tuple(u != v for u, v in zip(x[i], x[j], strict=True)),
                2 * abs(y[i] - y[j]),
            )
            for i, j in pairs
        ]

        def error(d):
            return max(
                abs(val - max(dd * k for dd, k in zip(d, mask, strict=True)))
                for mask, val in observations
            )

        worst = min(error(d) for d in product(range(9), repeat=2))
        # 两条同为变化两轴的对比，或只改一轴与其两轴父项。
        lower = max(y[:n]) - min(y[:n])
        assert worst == error((n - 2, n - 2)) == lower == n - 2
        print("相减表，行数、最低误差", n, worst / 2)


def check_text(fine, tokenizer):
    from tokenizers import Tokenizer
    from trace_address import read

    pages = read(fine)
    enc = Tokenizer.from_file(str(checked(tokenizer, 2)))
    for pg, spans in {
        12: [
            (57, 60, "unless some parent"),
            (70, 77, "or the owner has charged a fine"),
            (78, 81, "In both cases"),
            (84, 86, "maximum delay"),
            (282, 284, "maximum delay"),
            (290, 296, "that the game is not over"),
        ],
        14: [
            (436, 445, "This norm and second clause of the first norm"),
            (445, 452, "explain the behavior in the final period"),
        ],
        16: [
            (18, 22, "simple acquisition of information"),
            (35, 39, "or it may derive"),
            (68, 71, "In both cases"),
            (83, 86, "may produce effects"),
        ],
    }.items():
        s = pages[pg - 1]
        loc = enc.encode(s, add_special_tokens=False).offsets
        for a, b, text in spans:
            assert s[loc[a][0] : loc[b - 1][1]].strip() == text
        print("页内定位通过", pg, len(spans))


if __name__ == "__main__":
    if not __debug__ or len(argv) not in (2, 4):
        raise SystemExit("传同版 Rmd，可加 Fine 原版和固定分词器。保留断言。")
    check_rows(Path(argv[1]))
    check_distances()
    if len(argv) == 4:
        check_text(Path(argv[2]), Path(argv[3]))
