"""下一项设计的名额检查。只用人造优先次序自检，不读文章，不调用模型。

编号越小越优先，已按永久地址打破并列。fixed 为总会被提议的编号。
choices 的每一行恰选一个。None 表示这一次复核没有产出，不占最终名额。
行之间可独立选择，其他行选了谁不得改变本行的排序与候选。只在计分时合并重复工作。
"""

from heapq import nsmallest
from itertools import combinations, product
from math import inf


class Shortlist:
    def __init__(self, fixed, choices, limit=3):
        fixed = tuple(fixed)
        self.fixed = frozenset(fixed)
        self.rows = tuple(tuple(row) for row in choices)
        self.limit = limit
        if type(limit) is not int or limit < 1 or any(not row for row in self.rows):
            raise ValueError("名额须为正整数，每行至少一个选项")
        self.owner = {
            v: i for i, row in enumerate(self.rows) for v in row if v is not None
        }
        self.all_ids = self.fixed | self.owner.keys()
        if (
            any(type(i) is not int for i in self.all_ids)
            or len(self.fixed) != len(fixed)
            or len(self.owner) != sum(len(r) - int(None in r) for r in self.rows)
            or self.fixed & self.owner.keys()
        ):
            raise ValueError("每份提交须有唯一整数编号，每行至多一个空选项")
        self.worst = tuple(inf if None in row else max(row) for row in self.rows)
        self.bound = nsmallest(self.limit, (*self.fixed, *self.worst))

    def possible(self):
        """哪些编号至少能在一份名单里出现。各行可独立选择时精确。"""
        if len(self.bound) < self.limit:
            return self.all_ids
        return {i for i in self.all_ids if i <= self.bound[-1]}

    def relevant_rows(self):
        """哪几行有机会改变交付编号。不能由此删除某个永远进不了名单的行内选项。"""
        possible = self.possible()
        return {
            i
            for i, row in enumerate(self.rows)
            if len(row) > 1 and possible.intersection(row)
        }

    def can_coexist(self, requested):
        """一份名单能否同时容纳这些编号。不保证论证相容或选项有真实模型可实现。"""
        need = set(requested)
        if not need <= self.all_ids or len(need) > self.limit:
            return False
        picks = list(self.worst)
        changed = set()
        for i in need - self.fixed:
            row = self.owner[i]
            if row in changed:
                return False
            picks[row] = i
            changed.add(row)
        return need <= set(nsmallest(self.limit, (*self.fixed, *picks)))

    def coverage(self, admissible):
        """返回可同时核准的各登记子集。每个编号最多对应一项，每项最多计一次。

        admissible 只在核验时给出。与实际交付相同的身份若要提前去重，此算法不适用。
        """
        if not admissible.keys() <= self.all_ids:
            raise ValueError("登记里出现未知编号")
        labels = {i: frozenset(xs) for i, xs in admissible.items()}
        possible = self.possible()
        rows = [*(self.rows), *((v,) for v in self.fixed)]
        result = {frozenset()}
        # 用所需提交里最靠后的编号作切口。被迫占位的行即使不领分也占一个名额。
        for cut in sorted(i for i in possible if labels.get(i)):
            forced = [None not in r and max(r) <= cut for r in rows]
            spare = self.limit - sum(forced)
            best = {frozenset(): 0}
            for row, mandatory in zip(rows, forced, strict=True):
                available = {
                    tag
                    for v in row
                    if v is not None and v <= cut
                    for tag in labels.get(v, ())
                }
                for used, cost in list(best.items()):
                    extra = cost + int(not mandatory)
                    if extra <= spare:
                        for tag in available - used:
                            new = used | {tag}
                            best[new] = min(extra, best.get(new, inf))
            result.update(best)
        return result


def check():
    # 第一个例子只有把两个原来靠前的干扰项都移走，固定的第 5 号才进前三。
    spec = Shortlist([2, 4, 5], [(1, 6), (3, 7)])
    assert spec.bound == [2, 4, 5] and spec.possible() == {1, 2, 3, 4, 5}
    assert spec.can_coexist([5]) and not spec.can_coexist([1, 5])
    assert not spec.can_coexist([3, 5]) and not spec.can_coexist([1, 6])
    assert spec.relevant_rows() == {0, 1}
    assert max(map(len, spec.coverage({1: [0], 3: [1], 5: [2]}))) == 2
    assert [5 in sorted([2, 4, 5, x, y])[:3] for x in (1, 6) for y in (3, 7)] == [
        False,
        False,
        False,
        True,
    ]
    # 原计划有三个名额。再查名额不满、某行固定、空行集以及单个名额。
    for case in (
        spec,
        Shortlist([2], [(1, 4), (3, 7)]),
        Shortlist([], [(1, 2)]),
        Shortlist([2, 4], [(1,), (3, 5, 7)]),
        Shortlist([5, 6], [], 1),
        Shortlist([], [(1, 3), (2, 4)], 1),
        Shortlist([2, 4, 5], [(1, None), (3, None), (6, 7), (None,)]),
        Shortlist([], [(None,), (1, 5, None), (2, 3, None)], 2),
        Shortlist([], []),
    ):
        outputs = {
            p: set(sorted(set(p).union(case.fixed) - {None})[: case.limit])
            for p in product(*case.rows)
        }
        assert case.possible() == set.union(*outputs.values())
        assert case.relevant_rows() == {
            i
            for i in range(len(case.rows))
            if any(
                x != y and a[:i] + a[i + 1 :] == b[:i] + b[i + 1 :]
                for (a, x), (b, y) in combinations(outputs.items(), 2)
            )
        }
        for size in range(0, case.limit + 2):
            for goal in combinations(case.all_ids, size):
                assert case.can_coexist(goal) == any(
                    set(goal) <= s for s in outputs.values()
                )
        for tags in (
            {},
            {1: [0, 1], 2: [0], 4: [1], 5: [2]},
            {1: [1], 3: [1], 5: [0, 2]},
        ):
            labels = {i: v for i, v in tags.items() if i in case.all_ids}
            brute = {
                frozenset(p) - {None}
                for s in outputs.values()
                for p in product(*([None] + labels.get(i, []) for i in s))
            }
            assert case.coverage(labels) == brute
    print("名额检查通过。含空选项、合用名额、能改变名单的行和不重复计分的工作。")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("keep assertions")
    check()
