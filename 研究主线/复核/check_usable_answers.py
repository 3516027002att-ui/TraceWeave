"""只读八行表和三条减式，复算多解取证。表中要求与候选改接均为构造。
python -B -X utf8 check_usable_answers.py 论文集版.pdf manuscript.rmd [tokenizer.json]
"""

from fractions import Fraction as F
from itertools import combinations, product
from pathlib import Path
from sys import argv

from check_hu import checked
from check_reuse_width import disjoint, get_alternatives
from check_scope_uses import base_and_group_c

PREFACE = (
    "只看表 3 的基线和 C 组。甲要求 PPL 不高于 4.88，乙要求 BLEU 不低于 25.8，"
    "丙要求参数不超过八千万。只有一项生效。"
)
NAMES = "甲乙丙"


def subsets(items, k):
    items = tuple(items)
    for j in range(min(k, len(items)) + 1):
        for group in combinations(items, j):
            yield frozenset(group)


def answers(bank, withdrawn):
    """一份记录内可交的行动，每项有一套依赖。缺项不能提交。"""
    return {a for a, support in bank.items() if support.isdisjoint(withdrawn)}


def fails(banks, withdrawn):
    valid = [answers(b, withdrawn) for b in banks]
    return bool(set.union(*valid)) and not set.intersection(*valid)


def first_failure(banks, units, cap):
    """两种计算分别按撤回后的可选集、保住一个对手且截断所有共同答案复核。"""
    changes = list(subsets(units, cap))
    actual = next((len(d) for d in changes if fails(banks, d)), cap + 1)
    shared = set.intersection(*(set(b) for b in banks))
    vulnerable = [frozenset().union(*(b[a] for b in banks)) for a in shared]
    supports = {s for b in banks for s in b.values()}
    predicted = min(
        (
            len(d)
            for s in supports
            for d in changes
            if d.isdisjoint(s) and all(d & (v - s) for v in vulnerable)
        ),
        default=cap + 1,
    )
    assert actual == predicted
    return actual


def check_tokens(path):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(checked(path, 2)))
    docs = []
    for x in NAMES:
        txt = PREFACE + "".join(
            j + "：" + ("开" if j == x else "关") + "。" for j in NAMES
        )
        codes = tok.encode(txt, add_special_tokens=False)
        docs.append(codes.ids)
        assert len(codes.ids) == 61
        assert [codes.offsets[i] for i in [51, 55, 59]] == [
            (71, 72),
            (75, 76),
            (79, 80),
        ]
        assert [codes.ids[i] for i in [51, 55, 59]] == [
            95915 if x == j else 95943 for j in NAMES
        ]
    assert [
        i for i, col in enumerate(zip(*docs, strict=True)) if len(set(col)) > 1
    ] == [51, 55, 59]
    print("构造文本长度及变化位置", len(docs[0]), [51, 55, 59])


def check_table(path):
    data = base_and_group_c(path)
    names = dict(zip(data, ["基线"] + [f"C{i}" for i in range(1, 8)], strict=True))
    target = (-F("4.88"), F("25.8"), -80)
    scales = (F("0.04"), F("0.3"), F(10))
    loss = {
        tag: {
            names[i]: max(F(0), (target[j] - row[j]) / scales[j])
            for i, row in data.items()
        }
        for j, tag in enumerate(NAMES)
    }
    banks = {
        n: {i: frozenset([i]) for i, e in costs.items() if not e}
        for n, costs in loss.items()
    }
    rows = tuple(names.values())
    assert [len(b) for b in banks.values()] == [3, 3, 6]
    for n in NAMES:
        print(n, list(banks[n]))
    conflict = {}
    for versions in subsets(NAMES, 3):
        if not versions:
            continue
        group = [banks[i] for i in versions]
        r = first_failure(group, rows, 2)
        conflict[versions] = r
        valid = [set(b) for b in group]
        assert r == (
            3 if all(a == valid[0] for a in valid) else len(set.intersection(*valid))
        )
    assert [conflict[frozenset(v)] for v in ("甲乙", "甲丙", "乙丙", "甲乙丙")] == [
        2,
        1,
        1,
        0,
    ]
    for k, expected in enumerate(
        [["甲", "乙", "丙"], ["丙", "甲乙"], ["甲乙", "甲丙", "乙丙"]]
    ):
        minimal = []
        for s in subsets(NAMES, 3):
            if any(t <= s for t in minimal):
                continue
            blocks = {frozenset([i]) for i in s}
            if s != set(NAMES):
                blocks.add(frozenset(set(NAMES) - s))
            if all(conflict[b] > k for b in blocks):
                minimal.append(s)
        assert minimal == [frozenset(s) for s in expected]
        print("至多撤", k, "行，包含极小的固定读位", expected)
    # 统一放宽一点会改变所需证据。最多撤两行，每个版本仍有零损行。
    worst = {i: max(loss[n][i] for n in NAMES) for i in rows}
    assert {i for i, e in worst.items() if e <= 1} == {"基线", "C3", "C7"}
    for d in subsets(rows, 2):
        assert all(min(c[i] for i in rows if i not in d) == 0 for c in loss.values())
        assert min(worst[i] for i in rows if i not in d) == 1
    print("不读开关，至多撤两行，最坏版本的最小尺度化超额", 1)


def check_source(path):
    pairs = get_alternatives(path)
    units = set(u for two in pairs.values() for p in two for u in p)
    banks, proofs = [], []
    for bits in product((0, 1), repeat=len(pairs)):
        plan = {n: two[i] for (n, two), i in zip(pairs.items(), bits, strict=True)}
        banks.append({n: frozenset(route) for n, route in plan.items()})
        proofs.append({(n, route): frozenset(route) for n, route in plan.items()})
    assert len(units) == 9 and len(banks) == 8
    # 只给出可能跨目标占用的中间量，检验是否仍能精确找回互不重用的最大数。
    shared = {u for u in units if sum(u in s for s in banks[-1].values()) > 1}
    assert len(shared) == 3
    restricted = {}
    for i, bank in enumerate(banks):
        exact = max(len(g) for g in subsets(bank, 3) if disjoint(bank[n] for n in g))
        for c in subsets(shared, 3):
            possible = [g for g in subsets(bank, 3) if disjoint(bank[n] & c for n in g)]
            m = max(map(len, possible))
            for group in possible:
                missed = sum(
                    max(0, sum(u in bank[n] for n in group) - 1) for u in units - c
                )
                assert len(group) - missed <= exact <= m
            restricted[i, c] = m
            if c == shared:
                assert m == exact
    growth = [
        {restricted[7, c] for c in subsets(shared, 3) if len(c) == n} for n in range(4)
    ]
    assert growth == [{3}, {2}, {2}, {1}]
    # 仅以可分配的三个共享量为输入。把每个量分给某一个目标，分别算是否能达标。
    for i, bank in enumerate(banks):
        count = max(
            sum(all(owner[u] == n for u in s & shared) for n, s in bank.items())
            for assignment in product(bank, repeat=len(shared))
            for owner in [dict(zip(sorted(shared), assignment, strict=True))]
        )
        assert count == restricted[i, frozenset(shared)]
    print("三条皆取纵向，两种计算一致，逐步恢复共享后的宽度", growth)
    assert first_failure(banks, units, 2) == 2
    assert first_failure(proofs, units, 2) == 0
    singles = list(subsets(units, 1))[1:]
    doubles = [s for s in subsets(units, 2) if len(s) == 2]
    assert sum(fails(banks, d) for d in singles) == 0
    bad = [d for d in doubles if fails(banks, d)]
    assert len(bad) == 9
    # 只冻结第一项 GN 的实际表达式，其余两项任取。检验口径由“名称”改成“直接证明”。
    gn = next(iter(pairs))
    assert gn == "diff_diff_GN_SO"
    assert first_failure(banks[:4], units, 2) == 2
    assert first_failure(proofs[:4], units, 2) == 1
    print("九个中间量，按名称单撤、双撤失败数", 0, len(bad), "双撤总数", len(doubles))
    print("按名称和带直接依据的首次失败预算，未读 (2,0)，固定 GN 后 (2,1)")


if __name__ == "__main__":
    if not __debug__ or len(argv) not in (3, 4):
        raise SystemExit(__doc__)
    args = list(map(Path, argv[1:]))
    check_table(args[0])
    check_source(args[1])
    if len(args) == 3:
        check_tokens(args[2])
