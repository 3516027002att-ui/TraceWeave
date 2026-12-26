"""《万章上》中的逐次出现、原段核对和改接。不给程序“受之”作为检索键。
python -B -X utf8 check_wanzhang_prefix.py 原件目录 [tokenizer.json]
沿用 check_wanzhang.py 的固定修订。只检查字形与构造，不推定说话者。
"""

from collections import Counter, defaultdict
from itertools import combinations, product
from pathlib import Path
import sys

from check_wanzhang import clean, first, original, read_notes


def scan(t, flank=False):
    closed = {}
    alternating = []
    for n in range(1, 5):
        loc = defaultdict(list)
        for i in range(1 if flank else 2, len(t) - n + 1 - int(flank)):
            loc[t[i : i + n]].append(i)
        for w, sites in loc.items():
            if len(sites) < 4:
                continue
            rows = [
                (t[i - 1], t[i + n]) if flank else tuple(t[i - 2 : i]) for i in sites
            ]
            a, b = map(set, zip(*rows, strict=True))
            if min(len(a), len(b)) > 1 and len(set(rows)) == len(a) * len(b):
                closed[w] = sites, rows
            if (
                len(rows) % 2 == 0
                and len(b) == 2
                and all(x[1] != y[1] for x, y in zip(rows, rows[1:]))
            ):
                alternating.append(w)
    return closed, alternating


def propose_next(t, need):
    # 当前 a b w 已读完。此前 u b w 和 u c w 都读过，尚未读过 a _ w。
    # 本次只提议 a c w。对每个 w 按前文计数，既往的匹配可以彼此重叠。
    for n in range(1, 5):
        history = defaultdict(Counter)
        for i in range(2, len(t) - n + 1):
            k = i - n - 2
            if k >= 2:
                history[t[k : k + n]][tuple(t[k - 2 : k])] += 1
            a, b = t[i - 2 : i]
            w = t[i : i + n]
            old = history[w]
            if any(u == a for u, c in old):
                continue
            for (u, c), v in old.items():
                if b != c and v >= need and old[u, b] >= need:
                    yield i, w, u, a, b, c


def verify_next(t, need):
    proposals = list(propose_next(t, need))
    hits = []
    for r in proposals:
        i, w, u, a, b, c = r
        j = t.find(a + c + w, i + len(w))
        if j >= 0:
            hits.append((r, j))
    print("先提议再查", need, len(proposals), hits)
    return proposals, hits


def left_intervals(t, sites, n):
    # 每次命中之前，上次结束之后。两格先留给本轮比较。
    return [t[i + n : j - 2] for i, j in zip(sites, sites[1:])]


def shared_left(x, y):
    words = {
        x[i:j] for i in range(len(x)) for j in range(i + 1, len(x) + 1) if x[i:j] in y
    }
    return sorted((w for w in words if len(w) == max(map(len, words))), key=str)


def missing(rows, active, labels):
    observed = {rows[i] for i in active}
    return {
        (rows[i][0], rows[j][1])
        for i in active
        for j in active
        if labels[i] == labels[j]
    } - observed


def bad_pairs(rows, before):
    # before[i] 包含 i 及它的所有先行项。相同时到达的项相互先行。
    bad = set()
    for i, j in combinations(range(len(rows)), 2):
        seen = {rows[r] for r in before[i] | before[j]}
        if not {(rows[i][0], rows[j][1]), (rows[j][0], rows[i][1])} <= seen:
            bad.add((i, j))
    return bad


def test_labels(rows, before, active, k=2):
    # 只核最多两类的分组。首项取 0，去除整组换名。
    bad = bad_pairs(rows, before)
    ok = []
    for rest in product(range(k), repeat=len(rows) - 1):
        z = (0,) + rest
        direct = all(not missing(rows, a, z) for a in active)
        assert direct == all(z[i] != z[j] for i, j in bad)
        if direct:
            ok.append("".join(map(str, z)))
    return bad, ok


def schedules(rows):
    ids = set(range(len(rows)))
    steps = [set(range(j + 1)) for j in range(len(rows))]
    turns = [steps[i] for i in (1, 3, 5)]
    ending = [ids]
    arbitrary = [
        set(z) for n in range(1, len(ids) + 1) for z in combinations(sorted(ids), n)
    ]
    single = (0,) * len(rows)
    assert [missing(rows, t, single) for t in steps] == [
        set(),
        set(),
        set(),
        set(),
        {("是", "民")},
        set(),
    ]
    for name, aa, count in [
        ("终局", ending, 32),
        ("逐次", steps, 8),
        ("逐段", turns, 32),
        ("任意子集", arbitrary, 2),
    ]:
        before = [
            set.intersection(*(a for a in aa if i in a)) for i in range(len(rows))
        ]
        bad, ok = test_labels(rows, before, aa)
        assert len(ok) == count
        if name == "逐次":
            assert bad == {(1, 4), (3, 4)}
        if name == "任意子集":
            assert set(ok) == {"000011", "010101"}
        print(
            name,
            "冲突对（出现次序从 1 起）",
            sorted((i + 1, j + 1) for i, j in bad),
            "允许二色，含单色且不计换名",
            len(ok),
            ok if len(ok) < 12 else "",
        )
    # 问、答中两项各自可以先后对调，两项不可拆散成另一问答。
    for bits in product((0, 1), repeat=3):
        order = [j for i, b in enumerate(bits) for j in (2 * i + b, 2 * i + 1 - b)]
        rr = [rows[j] for j in order]
        gaps = [
            (i + 1, missing(rr, a, single))
            for i, a in enumerate(steps)
            if missing(rr, a, single)
        ]
        assert gaps == [(5, {rr[5]})]
        assert not any(missing(rr, a, single) for a in turns)
    # 逐次可重编时，两类已足；以下给一例跨时刻无法使用固定两类。
    alt = ["AX", "AY", "BX", "BY", "BZ", "AZ", "CZ"]
    alt = [tuple(x) for x in alt]
    st = [set(range(i + 1)) for i in range(len(alt))]
    bad, fixed = test_labels(alt, st, st)
    assert not fixed and {(1, 2), (1, 6), (2, 6)} <= bad
    for i in range(1, len(alt) + 1):
        assert test_labels(alt[:i], [st[i - 1]] * i, [st[i - 1]])[1]
    # 按第一列 A、B、C 分三类，所有前缀都正确。
    assert all(not missing(alt, a, "AABBBAC") for a in st)
    print("改编与固定", alt, sorted(bad))


def edit(p):
    a, b, c, d, e = (
        p.index("使之主祭"),
        p.index("是天受之"),
        p.index("使之主事"),
        p.index("是民受之"),
        p.index("天與之"),
    )
    assert (a, b, c, d, e) == (3, 13, 18, 31, 37)
    left = (p[a:b], p[c:d])
    right = (p[b:c], p[d:e])
    for i, j in product(range(2), repeat=2):
        pairs = [(left[i], right[j]), (left[1 - i], right[1 - j])]
        yield (i, j), p[:a] + "".join(x + y for x, y in pairs) + p[e:], frozenset(pairs)


def check_versions(ps, rows, tk):
    y = {}
    for (i, j), q, pairs in edit(ps[31]):
        t = clean("".join(ps[:31] + [q] + ps[32:]))
        got = scan(t)[0]
        seq = got["受之"][1]
        a, b = left_intervals(t, got["受之"][0], 2)[-2:]
        assert shared_left(a, b) == ["使之主"]
        picked = frozenset(
            (u.split("使之主")[1], v[1]) for u, v in zip((a, b), seq[-2:], strict=True)
        )
        assert picked == frozenset((clean(x)[3:], y[1]) for x, y in pairs)
        assert seq == rows[:4] + rows[4:][:: 1 - 2 * j]
        y[i, j] = pairs
        print(
            "构造",
            i,
            j,
            q[3:37],
            "顺次",
            ["".join(x) for x in seq],
            "前 2 字的起点",
            [r - 2 for r in got["受之"][0]],
        )
    assert y[0, 0] == y[1, 1] != y[1, 0] == y[0, 1]
    p = ps[31]
    src = clean("".join(ps))
    for x, y, changed in [("主祭", "主事", [5, 18]), ("神享", "姓安", [9, 24])]:
        a = p.index(x) + 1
        b = p.index(y) + 1
        q = p[:a] + p[b] + p[a + 1 : b] + p[a] + p[b + 1 :]
        dst = clean("".join(ps[:31] + [q] + ps[32:]))
        assert scan(src) == scan(dst)
        assert list(propose_next(src, 2)) == list(propose_next(dst, 2))
        if tk:
            u, v = [tk.encode(s, add_special_tokens=False) for s in (p, q)]
            assert (
                u.offsets == v.offsets
                and len(u.ids) == 201
                and Counter(u.ids) == Counter(v.ids)
            )
            ids = [
                i for i, (r, s) in enumerate(zip(u.ids, v.ids, strict=True)) if r != s
            ]
            assert ids == changed
            print("只改两枚", ids, q[:37])
    if tk:
        seen = []
        for i, p in enumerate(ps):
            for match in first.HAN.finditer(p):
                for h in range(match.start() + 2, match.end() - 1):
                    if p[h : h + 2] == "受之":
                        seen.append((i, *first.positions(tk, p, h - 2, h + 2)))
        print("完整四字的原生词区间", seen)
        assert seen == [
            (29, 57, 61),
            (29, 66, 70),
            (30, 9, 13),
            (30, 18, 22),
            (31, 12, 15),
            (31, 27, 31),
        ]


def run(folder, tok=None):
    ps = first.text(original(folder, "万章"))
    texts = [clean("".join(ps))] + [read_notes(folder, k)[0] for k in ("点校", "四库")]
    rows = [tuple(x) for x in ("而天", "而民", "而天", "而民", "是天", "是民")]
    for i, t in enumerate(texts):
        got, alt = scan(t)
        assert set(got) == {"受", "受之"}
        assert set(alt) == {"受", "受之", "得其", "得其所", "得其所哉"}
        assert not scan(t, True)[0]
        assert (
            got["受"]
            == got["受之"]
            == ([x - int(i == 2) for x in (1356, 1364, 1389, 1397, 1413, 1428)], rows)
        )
        print(len(t), got, alt)
        for threshold in (1, 2):
            candidates, hits = verify_next(t, threshold)
            assert len(candidates) == ([208, 213, 214][i] if threshold == 1 else 11)
            off = int(i == 2)
            assert hits == [
                ((1413 - off, w, "而", "是", "天", "民"), 1426 - off)
                for w in ("受", "受之")
            ]
            assert len([r for r in candidates if len(r[1]) >= 2]) == (
                [11, 12, 12][i] if threshold == 1 else 1
            )
        a, b = left_intervals(t, got["受之"][0], 2)[-2:]
        assert shared_left(a, b) == ["使之主"]
        print("间隙里共同的最长连续字", a, b, shared_left(a, b))
    schedules(rows)
    check_versions(ps, rows, first.tokenizer(tok) if tok else None)


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) not in (2, 3):
        raise SystemExit(__doc__)
    run(*map(Path, sys.argv[1:]))
