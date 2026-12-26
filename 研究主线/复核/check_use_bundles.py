"""在论文集版 Transformer 表 3 和小反例上分别核对用途合用与固定上下文。
python -B -X utf8 check_use_bundles.py [论文集版.pdf]
不带 PDF 时只核小反例。没有模型调用。材料与行号约定见 check_table3。
"""

from itertools import combinations
from pathlib import Path
from sys import argv
from typing import NamedTuple


class Edit(NamedTuple):
    diff: frozenset
    changed: frozenset
    label: str


def subsets(items):
    items = tuple(sorted(items))
    for size in range(len(items) + 1):
        for group in combinations(items, size):
            yield frozenset(group)


def minimal_supports(items, tasks, edits):
    """独立基线。直接判断给定观察会不会留下坏版本，然后按包含取极小。"""
    done = []
    for chosen in subsets(items):
        if any(x.changed & tasks and not chosen & x.diff for x in edits):
            continue
        if not any(s <= chosen for s in done):
            done.append(chosen)
    return frozenset(done)


def rules(token, enabling, blocking):
    """含所查位置的见证可以触发哪些用途，没改该位置的小反例会挡住哪些用途。"""
    results = []
    for x in enabling:
        if token in x.diff and x.changed:
            blocked = frozenset().union(
                *(e.changed for e in blocking if e.diff <= x.diff - {token})
            )
            results.append((blocked, x.changed, x.label))
    return results


def peel(tasks, triggers):
    left = frozenset(tasks)
    layers = []
    while left:
        layer = {}
        for blocked, changed, label in triggers:
            if not blocked & left:
                for q in sorted(changed & left):
                    layer.setdefault(q, label)
        if not layer:
            break
        left = left - layer.keys()
        layers.append(layer)
    return tuple(layers), frozenset(left)


def coverage(token, chosen, edits):
    if token not in chosen:
        return frozenset()
    return frozenset().union(*(x.changed for x in edits if x.diff & chosen == {token}))


def check(items, tasks, edits, token):
    """仅用于小例。用直接枚举所有保留集和用途组复核，不作为求解算法。"""
    items, tasks = frozenset(items), frozenset(tasks)
    assert token in items and tasks
    assert all(x.diff <= items and x.changed <= tasks for x in edits)
    assert not any(x.changed and not x.diff for x in edits)
    tr = rules(token, edits, edits)
    layers, fail = peel(tasks, tr)
    failures = []
    for js in subsets(tasks):
        ok = any(token in s for s in minimal_supports(items, js, edits))
        assert ok == any(not b & js and c & js for b, c, _ in tr)
        if not ok:
            failures.append(js)
    assert fail in failures and fail == frozenset().union(*failures)
    maps = {
        s: coverage(token, s, edits)
        for s in minimal_supports(items, tasks, edits)
        if token in s
    }
    first = frozenset(layers[0]) if layers else frozenset()
    assert first == frozenset().union(*maps.values())
    # 不要求同一整组逐题极小。只要求充分，并检查所查位置是否逐题不可删。
    common = []
    for u in subsets(items - {token}):
        if any(x.diff <= u and x.changed for x in edits):
            continue
        if coverage(token, items - u, edits) == tasks:
            common.append(u)
    assert bool(common) == (tasks in maps.values())
    each_minimal = set(minimal_supports(items, tasks, edits))
    for q in tasks:
        each_minimal.intersection_update(minimal_supports(items, {q}, edits))
    assert each_minimal == {
        s
        for s in minimal_supports(items, tasks, edits)
        if all(coverage(i, s, edits) == tasks for i in s)
    }
    return layers, fail, maps


def example(fields, who, data):
    edits = [Edit(frozenset(d), frozenset(c), str(k)) for k, (d, c) in enumerate(data)]
    tasks = frozenset().union(*(x.changed for x in edits))
    return check(fields, tasks, edits, who)


def examples():
    # 3 项各自能找到兼容同一处的上下文，任意两项也行，三项合起来不行。
    abc = [("ia", "A"), ("ib", "B"), ("ic", "C"), ("abc", "ABC")]
    stages, left, groups = example("iabc", "i", abc)
    assert not left and len(stages) == 1
    assert set(groups.values()) == {frozenset(k) for k in ("AB", "BC", "AC")}
    # 每个真子族都能入选，全体互相遮住。三条检查形成一圈。
    cycle = [("ia", "A"), ("ib", "B"), ("ic", "C"), ("a", "B"), ("b", "C"), ("c", "A")]
    stages, left, groups = example("iabc", "i", cycle)
    assert not stages and left == set("ABC") and not groups
    # 补一项用途反而恢复参与，故只量单项和全组会漏掉失败。
    stages, left, groups = example(
        "iab", "i", [("ia", "A"), ("a", "B"), ("ib", "B"), ("b", "A"), ("i", "C")]
    )
    assert left == set("AB") and list(groups.values()) == [set("C")]
    # 反例不全。对本次 3 个额外版本的所有自由补全，核对两端。
    additions = [
        Edit(frozenset(d), frozenset(c), d)
        for d, c in (("b", "A"), ("ic", "C"), ("c", "B"))
    ]
    lower = [
        Edit(frozenset(d), frozenset(c), d)
        for d, c in (("ia", "A"), ("a", "C"), ("ib", "B"))
    ]
    upper = lower + additions
    tasks = frozenset("ABC")
    all_fail = [
        check("iabc", tasks, lower + [additions[j] for j in order], "i")[1]
        for order in subsets(range(len(additions)))
    ]
    worst = peel(tasks, rules("i", lower, upper))[1]
    best = peel(tasks, rules("i", upper, lower))[1]
    assert best == frozenset.intersection(*all_fail) == frozenset()
    assert worst == frozenset.union(*all_fail) == tasks
    print("多重遮蔽、共同上下文、补全两端均通过")


def table(pdf):
    from check_table3 import extract, recover

    rows = []
    for g, _, cfg, _, (ppl, bleu) in recover(extract(pdf))[1]:
        rows.append(
            dict(
                g=g,
                p=ppl,
                b=bleu,
                h=int(cfg["h"]),
                k=int(cfg["dk"]),
                v=int(cfg["dv"]),
                t=int(cfg["h"]) * int(cfg["dk"]),
            )
        )
    assert len(rows) == 18 and rows[6] == dict(
        g="(B)", p="5.01", b="25.4", h=8, k=32, v=64, t=256
    )

    def analyze(j, fields, outputs, token, partition=False):
        x = rows[j]
        changes = []
        for n, y in enumerate(rows):
            if partition:
                assert outputs == "t"
                altered = frozenset([y["t"]]) if x["t"] != y["t"] else frozenset()
            else:
                altered = frozenset(k for k in outputs if x[k] != y[k])
            changes.append(
                Edit(frozenset(k for k in fields if x[k] != y[k]), altered, str(n))
            )
        tasks = frozenset().union(*(v.changed for v in changes))
        layers, left, maps = check(fields, tasks, changes, token)
        print(
            "起点",
            j,
            "字段",
            fields,
            "所查位置",
            token,
            "每轮见证",
            layers,
            "未排除的最大失败组",
            sorted(left),
        )
        families = {
            js: {"".join(sorted(s)) for s in minimal_supports(fields, js, changes)}
            for js in subsets(tasks)
            if js
        }
        print("各用途组", {tuple(sorted(js)): sorted(f) for js, f in families.items()})
        return (layers, left, maps, families)

    layers, left, _, families = analyze(6, "hkb", "vt", "h")
    assert left == set("vt") and not layers
    assert families[frozenset("v")] == {"bh", "bk"}
    assert families[frozenset("t")] == {"hk", "bk"}
    assert families[frozenset("vt")] == {"bk"}
    layers, left, maps, _ = analyze(4, "gkp", "bt", "k")
    assert not left and len(layers) == 1
    assert maps == {frozenset("gk"): {"b"}, frozenset("kp"): {"t"}}
    layers, left, maps, _ = analyze(6, "gkp", "t", "k", partition=True)
    assert list(map(set, layers)) == [{128, 512}, {1024}] and not left
    assert not any(1024 in z for z in maps.values())
    print("表 3 的 3 个限定问题均通过")


if __name__ == "__main__":
    if not __debug__ or len(argv) > 2:
        raise SystemExit(__doc__)
    examples()
    if len(argv) == 2:
        table(Path(argv[1]))
