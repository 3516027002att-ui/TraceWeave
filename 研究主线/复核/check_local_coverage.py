"""固定 k 元计数，先求所有能新出现的 k+1 元，再检验旧的两套文内搭配。
python -B -X utf8 check_local_coverage.py 梁文.html 小取.html tokenizer.json
无参数只检查短串。有参数也只穷举第 16 段和梁第 2 段作对照。无模型前向。
"""

from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
import sys

from check_quote_switches import grams, walks, paragraphs, joints, read_bits


def padded(x, k):
    return (-1,) * (k - 1) + x + (-2,) * (k - 1)


def candidates(x, k):
    # 切口 i 的前面已有 i 个真词。左边、右边不同的边界符只在端点使用。
    assert k >= 2 and not {-1, -2}.intersection(x)
    a = padded(x, k)
    groups = defaultdict(list)
    for i in range(k - 1, len(x) + 1):
        groups[x[i - k + 1 : i]].append(i)
    out = defaultdict(list)
    for u, positions in groups.items():
        if len(positions) < 2:
            continue
        before = {(a[i - 1], a[i + k - 1]) for i in positions}
        for i in positions:
            for j in positions:
                left, right = a[i - 1], a[j + k - 1]
                if (left, right) not in before:
                    out[(left,) + u + (right,)].append((i, j))
    return groups, out


def repair(groups, i, j):
    lo, hi = sorted([i, j])
    for cuts in groups.values():
        inside = next((r for r in cuts if lo < r <= hi and r != i), None)
        outside = next((r for r in cuts if (r <= lo or r > hi) and r != i), None)
        if inside is not None and outside is not None:
            return inside, outside
    return None


def force(groups, required, n):
    """固定有编号的前驱和后继配对，剩下的任意修复。末端 n 指向特殊回边。
    用于独立验证可行性。每步把两个仍可改动的离开切口交换，合并异圈。
    """
    owner = {r: u for u, cuts in groups.items() for r in cuts}
    if len(set(required.values())) != len(required) or any(
        i not in owner or j not in owner or owner[i] != owner[j]
        for i, j in required.items()
    ):
        return None
    slots = list(range(n + 1))
    for cuts in groups.values():
        free = [c for c in cuts if c not in required]
        avail = sorted(set(cuts) - {required[i] for i in cuts if i in required})
        for i in cuts:
            if i in required:
                slots[i] = required[i]
        for i, j in zip(free, avail, strict=True):
            slots[i] = j
    while True:
        colors = {}
        for start in range(n + 1):
            p = start
            while p not in colors:
                colors[p] = start
                p = (slots[p] + 1) % (n + 1)
        if len(set(colors.values())) == 1:
            assert all(slots[i] == j for i, j in required.items())
            return slots
        for cuts in groups.values():
            free = [c for c in cuts if c not in required]
            if not free:
                continue
            i = free[0]
            j = next((c for c in free if colors[c] != colors[i]), None)
            if j is not None:
                slots[i], slots[j] = slots[j], slots[i]
                break
        else:
            return None


def realize(x, slots):
    n = len(x)
    current = 0
    path = []
    for _ in range(n):
        current = slots[current] + 1
        assert 0 < current <= n
        path.append(x[current - 1])
    assert slots[current] == n
    return tuple(path)


def generate(x, k):
    groups, out = candidates(x, k)
    found = {}
    for t, pairs in out.items():
        for i, j in pairs:
            fix = repair(groups, i, j)
            if fix:
                slots = list(range(len(x) + 1))
                for a, b in ((i, j), fix):
                    slots[a], slots[b] = slots[b], slots[a]
                assert slots[i] == j
                v = realize(x, slots)
                assert grams(padded(v, k), k) == grams(padded(x, k), k)
                assert t in grams(padded(v, k), k + 1)
                found[t] = v
                break
    return groups, out, found


def toy():
    from itertools import permutations, combinations
    from math import prod

    tests = 0
    for n in range(1, 7):
        for x in product((0, 1), repeat=n):
            for k in (2, 3, 4):
                g, o, a = generate(x, k)
                truth = set().union(
                    *(set(grams(padded(w, k), k + 1)) for w in walks(x, k))
                )
                assert set(a) == truth - set(grams(padded(x, k), k + 1))
                # 小到可列完所有带编号接法时，再抽空、单、双锁同组与异组。
                if k != 2 or prod(map(len, g.values())) > 9:
                    continue
                possible = set()
                for perm in product(*(permutations(cuts) for cuts in g.values())):
                    slots = list(range(n + 1))
                    for cuts, tos in zip(g.values(), perm, strict=True):
                        for i, j in zip(cuts, tos, strict=True):
                            slots[i] = j
                    cur = 0
                    for j in range(n + 1):
                        cur = (slots[cur] + 1) % (n + 1)
                        if cur == 0:
                            break
                    if j == n:
                        pairs = list(enumerate(slots))[1:]
                        for size in range(3):
                            possible.update(combinations(pairs, size))
                pairs = sorted(
                    (i, j) for cuts in g.values() for i in cuts for j in cuts
                )
                for size in range(3):
                    for q in combinations(pairs, size):
                        if len(dict(q)) != size:
                            continue
                        test = force(g, dict(q), n)
                        assert (test is not None) == (q in possible)
                        tests += 1
    print("二符短串长 1 至 6，带编号限制", tests)


def mo_check(tk, p, x, seen):
    from check_xiao import first, adjacent, HAN, remaining, frames, covers, outer

    (rec,) = first(adjacent([p]))
    *_, left, right = rec
    base = HAN.findall(p)
    order = [u for u, i, j in sorted(left + right, key=lambda a: a[2])]
    heads = {u: base[i] for u, i, j in left + right}
    used = {(0, t) for _, i, j in left + right for t in (i, j)}
    (aux,) = covers(frames(remaining([p], used)))
    assert order == ["愛人", "不愛人", "乘馬", "不乘馬"]
    norm = grams(x, 4)
    for s, num in zip(
        ("人，待周", "人，不待", "馬，待周", "馬，不待", "不待周愛", "，待周乘"),
        (1, 1, 1, 1, 0, 0),
        strict=True,
    ):
        tokens = tuple(tk.encode(s, add_special_tokens=False).ids)
        assert len(tokens) == 4 and norm[tokens] == num

    def key(text):
        seq = HAN.findall(text)
        ans = set()
        for q in first(adjacent([text])):
            rows = q[-2] + q[-1]
            if q[1:5] != rec[1:5] or sorted(u for u, _, _ in rows) != sorted(order):
                continue
            taken = {(0, t) for _, i, j in rows for t in (i, j)}
            if len(taken) != 8:
                continue
            spans = list(HAN.finditer(text))
            assert all(
                text[spans[i].end() : spans[j].start()] == "，" for _, i, j in rows
            )
            flags = tuple(int(any(v[0] == u for v in q[-1])) for u in order)
            actual = {u: seq[i] for u, i, j in rows}
            residual = remaining([text], taken)
            later = any(
                {
                    a[1]: frozenset(v for v, _ in a[5]),
                    a[2]: frozenset(v for v, _ in a[6]),
                }
                == {
                    aux[1]: frozenset(v for v, _ in aux[5]),
                    aux[2]: frozenset(v for v, _ in aux[6]),
                }
                for a in covers(frames(residual))
            )
            # 两个独立的文字位置诊断。只记录同句和在下一题头之前的次数。
            content = {
                aux[s + 1][0] + u + aux[s + 1][1]: u
                for s in (0, 1)
                for u, _ in aux[s + 5]
            }
            ranges = [text.count("。", 0, t.start()) for t in HAN.finditer(text)]
            starts = {u: i for u, i, j in rows}
            same, between = set(), set()
            for t, w in enumerate(seq):
                if w not in content or (0, t) in taken:
                    continue
                u = content[w]
                if ranges[t] == ranges[starts[u]]:
                    same.add(u)
                if starts[u] < t and not any(
                    starts[u] < i <= t for i in starts.values()
                ):
                    between.add(u)
            ans.add((flags, heads == actual, later, len(same), len(between)))
        assert len(ans) <= 1
        return next(iter(ans), None)

    tally = Counter()
    additions = set()
    unique_subjects = set()
    original = key(p)
    for w in walks(x, 4):
        text = tk.decode(w)
        assert tuple(tk.encode(text, add_special_tokens=False).ids) == w
        result = key(text)
        if result and result[1]:
            unique_subjects.add(text)
        tally[result, w in seen] += 1
        additions.update(grams(padded(w, 4), 5))
    print(
        "墨16 题头后缀、题头原块、余文分组、同句数、下个题头前的次数。第二列为首选",
        tally,
    )
    assert sum(tally.values()) == 9504
    assert sum(c for (a, _), c in tally.items() if a) == 24
    assert {a[0] for a, _ in tally if a} == {(0, 1, 1, 0)}
    assert len(unique_subjects) == 5 and p in unique_subjects
    assert sum(c for (a, _), c in tally.items() if a and a[1] and a[2]) == 5
    assert (
        sum(c for (a, _), c in tally.items() if a and a[1] and a[2] and a[4] == 4) == 1
    )
    assert sum(c for (a, inc), c in tally.items() if a and a[1] and inc) == 1
    assert original == ((0, 1, 1, 0), True, True, 3, 4)
    matched = defaultdict(list)
    for f in product((0, 1), repeat=4):
        u = outer([p], rec, f)[0]
        v = tuple(tk.encode(u, add_special_tokens=False).ids)
        for k in range(1, 6):
            if grams(padded(v, k), k) == grams(padded(x, k), k):
                matched[k].append(f)
    assert list(map(len, matched.values())) == [6, 6, 4, 1, 1]
    print(
        "只换四个外层条件，一至五阶各自保住的版本数", list(map(len, matched.values()))
    )
    return additions - set(grams(padded(x, 4), 5))


def real(liang, mo, tok):
    tk, ys, ps = paragraphs(liang, mo, tok)
    for label, coll in [("梁", ys), ("墨", ps)]:
        tally = Counter()
        for n, p in enumerate(coll):
            x = tuple(tk.encode(p, add_special_tokens=False).ids)
            g, o, a = generate(x, 4)
            for target, pairs in o.items():
                f = next(
                    (
                        t
                        for i, j in pairs
                        if (t := force(g, {i: j}, len(x))) is not None
                    ),
                    None,
                )
                assert (target in a) == (f is not None)
                if f:
                    assert target in grams(padded(realize(x, f), 4), 5)
            seen = set(a.values())
            assert all(
                tuple(tk.encode(tk.decode(v), add_special_tokens=False).ids) == v
                for v in seen
            )
            tally.update(dict(raw=len(o), possible=len(a), first=len(seen)))
            if label == "梁" and n == 2:
                group = joints(x)
                one = {read_bits(x, group, v) for v in seen}
                print("梁2 首选翻转位码", one)
                new = {
                    read_bits(x, group, v): set(grams(padded(v, 4), 5))
                    - set(grams(padded(x, 4), 5))
                    for v in walks(x, 4)
                }
                assert set(a) == new[3] == new[5] | new[6] and one == {3}
                assert not new[5] & new[6] and len(new[5]) == len(new[6]) == 2
            if label == "墨" and n == 16:
                assert len(o) == len(a) == 26 and len(seen) == 16
                assert mo_check(tk, p, x, seen) == set(a)
        print(label, tally)
        assert tally == (
            {"raw": 40, "possible": 17, "first": 8}
            if label == "梁"
            else {"raw": 90, "possible": 74, "first": 39}
        )


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) not in (1, 4):
        raise SystemExit(__doc__)
    toy()
    if len(sys.argv) == 4:
        real(*map(Path, sys.argv[1:]))
    print("OK")
