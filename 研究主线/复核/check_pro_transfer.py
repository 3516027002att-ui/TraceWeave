"""固定验收任务的最小逻辑检查。直接用 python -B -X utf8 运行。
只依赖标准库。未调用 OpenO1、执行 Rust、访问任何模型或提供模型效果数据。
"""
from collections import deque
from fractions import Fraction as F
from itertools import combinations, product
from math import comb


def recovery():
    # 按仓库的局部资格检查之后开始。以下为教学用状态，非产品检查点。
    # 一个当前可复用的父项、一个有问题的父项、汇合及其后继、独立取消项。
    parents = {"good": (), "bad": (), "join": ("good", "bad"),
               "leaf": ("join",), "other": ()}
    has_child = {p for ps in parents.values() for p in ps}
    local = {"good", "join", "leaf"}
    for reason in ("stale", "cancelled", "valid"):
        reports = local | ({"bad"} if reason == "valid" else set())
        cancelled = {"other"} | ({"bad"} if reason == "cancelled" else set())
        accepted, omitted, ready, waiting = set(), set(), set(), set()
        for u, ps in parents.items():  # 已按拓扑序排好
            if not set(ps) <= accepted:
                waiting.add(u)
            elif u in reports:
                accepted.add(u)
            elif u in cancelled and u not in has_child:
                omitted.add(u)
            else:
                ready.add(u)
        assert omitted == {"other"}
        if reason == "valid":
            assert not ready and not waiting and accepted == set(parents) - omitted
        else:
            assert ready == {"bad"} and waiting == {"join", "leaf"} and accepted == {"good"}
            assert "leaf" in reports - accepted  # 只查本地会误用
            assert "other" in omitted            # 一律重跑会误派
        print("恢复", reason, "接纳", sorted(accepted), "略过", sorted(omitted),
              "就绪", sorted(ready), "等待", sorted(waiting))
    # 固定已取消且没有可用报告。其余只问就绪和有无后继。
    actions = {(ready, has_child): ("等" if not ready else "重试" if has_child else "省略")
               for ready, has_child in product((0, 1), repeat=2)}
    assert len(set(actions.values())) == 3
    assert actions[1, 1] != actions[0, 1] and actions[1, 1] != actions[1, 0]
    assert actions[0, 1] == actions[0, 0]


def hidden_failure():
    # 两份候选同样只查节点和父节点的本地资格，一份取 all，一份找首个失败。
    def outcomes(local, depth=1):
        return (all(local[-2:]), not any(not ok for ok in local[-2:]),
                all(local[-(depth+1):]), all(local))
    assert all(outcomes(s)[0] == outcomes(s)[1] == outcomes(s)[3]
               for length in (1, 2) for s in product((0, 1), repeat=length))
    witness = (0, 1, 1)
    assert outcomes(witness) == (True, True, True, False)
    assert outcomes(witness, 2) == (True, True, False, False)
    print("三点链", witness, "两种写法和一层截断同错，完整祖先复核拒绝")


def triangles():
    vertices = range(7)
    red = {(i, i + 1) for i in range(6)} | {(0, 6), (0, 2), (0, 5), (1, 4), (3, 6)}
    degrees = [sum(i in edge for edge in red) for i in vertices]
    winners = [t for t in combinations(vertices, 3)
               if len({e in red for e in combinations(t, 2)}) == 1]
    assert degrees == [4, 3, 3, 3, 3, 3, 3]
    assert winners == [(0, 1, 2), (0, 5, 6), (1, 3, 5), (2, 4, 6)]
    assert 2 * len(winners) == 7 + sum((d - 3) ** 2 for d in degrees)
    print("染色构造", degrees, winners)
    # 固定高点及其四个邻居，按两名非邻居的 3 个邻点直接核算。
    # 没有遍历 K7 染色。左右顺序不同代表两个带标签顶点。
    group = range(4)
    counts = [0, 0, 0]
    for linked in (0, 1):
        nbs = list(combinations(group, 3-linked))
        for left, right in product(nbs, repeat=2):
            required = [2 - (i in left) - (i in right) for i in group]
            for es in combinations(combinations(group, 2), 1+linked):
                if required == [sum(i in e for e in es) for i in group]:
                    counts[0 if not linked else max(required)] += 1
    assert counts == [12, 18, 24] and 2*7*comb(6, 4)*sum(counts) == 11340
    print("固定高点和邻居后的三类完成数", counts, "带标号的全部最优染色 11340")


def reference(a, k):
    return min((j-i for i in range(len(a)) for j in range(i+1, len(a)+1)
                if sum(a[i:j]) >= k), default=-1)


def window(a, k):
    left, total, best = 0, 0, len(a)+1
    for right, value in enumerate(a):
        total += value
        while left <= right and total >= k:
            best = min(best, right+1-left)
            total -= a[left]
            left += 1
    return best if best <= len(a) else -1


def shortest(a, k, *, reverse=False, only_one=False, no_back=False):
    q = deque()
    sums = [0]
    for value in a:
        sums.append(sums[-1] + value)
    best = len(a)+1
    for r, value in enumerate(sums):
        for step in ("back", "front") if reverse else ("front", "back"):
            if step == "back":
                while not no_back and q and sums[q[-1]] >= value:
                    q.pop()
            else:
                while q and value - sums[q[0]] >= k:
                    best = min(best, r-q.popleft())
                    if only_one:
                        break
        q.append(r)
    return best if best <= len(a) else -1


def queues():
    # 第三个对照明确扩大了常见的 K>0 题面。第四个仍要求非空。
    for a, k, expected in [([1, -1, 3], 3, (1, 3, 1, 3, 1, 1)),
                            ([1, 3], 3, (1, 1, 2, 1, 1, 1)),
                            ([0], 0, (1, 1, 1, 1, -1, 1)),
                            ([-2], 0, (-1, -1, -1, -1, -1, -1))]:
        row = (reference(a, k), window(a, k), shortest(a, k, only_one=True),
               shortest(a, k, no_back=True), shortest(a, k, reverse=True), shortest(a, k))
        assert row == expected, (a, k, row)
        print("子数组", a, k, "枚举、滑窗、只弹一次、不去尾、反序、综合", row)


def decision():
    # 假定两种互斥验收情形等概率，动作成功率为表中有理数。
    def value(rows):
        n = len(rows)
        informed = sum(map(max, rows), F(0))/n
        blind = max(sum(col, F(0))/n for col in zip(*rows))
        assert informed-blind == min(sum(max(row)-a for row, a in zip(rows, col))/n
                                     for col in zip(*rows))
        return informed-blind
    assert value([(1, 0), (0, 1)]) == F(1, 2)
    assert value([(1, 1), (0, 1)]) == 0
    # 下面是 3 份各有 3 个局部成果的独立公平构造。没有采样。
    full = possible = 0
    for bits in product((0, 1), repeat=9):
        rows = (bits[:3], bits[3:6], bits[6:])
        full += any(map(all, rows))
        possible += all(map(any, zip(*rows)))
    p3, q3 = F(full, 512), F(possible, 512)
    p4 = 1-F(7, 8)**4
    assert (p3, q3, p4) == (F(169, 512), F(343, 512), F(1695, 4096))
    assert (p4-p3)/(q3-p3) == F(343, 1392)
    print("假设算例", "三份中已有整解", p3, "局部集齐", q3,
          "四份中已有整解", p4, "综合成功率平衡点", (p4-p3)/(q3-p3))
    # 即使已有整解概率、各格边际和每份成果数都一样，互补性仍可不同。
    same = [(1, 1, 0)]*3
    mixed = [(1, 1, 0), (1, 0, 1), (0, 1, 1)]
    for pattern, expected in [(same, False), (mixed, True)]:
        for shift in range(3):
            x = [row[shift:]+row[:shift] for row in pattern]
            assert not any(map(all, x)) and all(map(any, zip(*x))) == expected
        assert all(sum((row*2)[j:j+3]) == 2 for row in pattern for j in range(3))
    print("同一缺口与互补缺口的对照通过")


def routing():
    # 同一旧观察下，新增关系只改变“分路或继续”这一次选择。
    def gain(x, y):
        a, b = F(x, 100), F(y, 100)
        simple = max(0, (a+b)/2)
        informed = (max(0, a) + max(0, b))/2
        loss = (abs(a) + abs(b) - abs(a+b))/4
        assert informed-simple == loss
        assert loss == min(informed, (max(0, -a)+max(0, -b))/2)
        return loss
    assert gain(20, -10) == F(1, 20) and gain(20, 10) == 0
    assert gain(20, -10)/(F(1, 10)+F(1, 20)) == F(1, 3)
    b, harm, target = F(85, 100), F(2, 100), F(5, 100)
    needed = (target + b*harm)/(1-b)
    assert needed == F(67, 150)
    print("假设算例，调度差值", gain(20, -10), "两类都该分路", gain(20, 10),
          "对称误选平衡点", F(1, 3), "给定假设的救回率门槛", needed)


def costs():
    # 假想成本，含最终核验。在两个计划中，消息只节省第二个计划的两项。
    initial = (9, 14)
    rows = []
    for a, b in product((0, 1), repeat=2):
        fee = a+b
        saved = (0, 4*a+4*b)
        direct = fee+min(c-s for c, s in zip(initial, saved))
        net = max(s-(c-min(initial)) for c, s in zip(initial, saved))-fee
        assert min(initial)-direct == net
        rows.append((direct, net, direct <= 8))
    assert rows == [(9, 0, False), (10, -1, False), (10, -1, False), (8, 1, True)]
    assert 3 + min(initial[0], initial[1] - 8) == 9
    print("假设的四种消息成本、净节省、能否按预算交付", rows)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("需启用断言。")
    recovery()
    hidden_failure()
    triangles()
    queues()
    decision()
    routing()
    costs()
