"""从被授权不改变目标的编辑和可见词组找共同可读的区别。核对梁文 8 版。
python -B -X utf8 check_style_components.py [梁文.html 阳货.html 卫灵公.html tokenizer.json]
不载入权重。只对这 8 版计数，固定地址和相对寻址分开。
"""

from collections import Counter
from fractions import Fraction as Q
from itertools import combinations, product
from math import gcd, lcm
from pathlib import Path
import sys
from check_cut_gap import (
    layouts,
    quotes,
    cut_profile,
    common,
    ind,
    null,
    audit,
    load_sources,
)


def extra(blocks, vs):
    return any(
        sum(x * y for x, y in zip(b, v, strict=True)) for v in vs for b in blocks
    )


def components(style, rows, indices):
    return common(style, [tuple(w[i] for i in indices) for w in rows])


def mul(b, v):
    return sum(x * y for x, y in zip(b, v, strict=True))


def width(blocks, v):
    return Q(sum(abs(mul(b, v)) for b in blocks), sum(map(abs, v)))


def ray(v):
    if not any(v):
        return None
    d = lcm(*(a.denominator for a in v))
    nums = [int(a * d) for a in v]
    return tuple(a // gcd(*nums) for a in nums)


def complete(style, seen, vs):
    # 求和后的每个非零向量必须在同一条正射线上。零向量可起到桥接作用。
    rays = [(b, ray([mul(b, v) for v in vs])) for b in ind(style)]
    return all(
        len({sig for b, sig in rays if sig is not None and mul(c, b)}) <= 1
        for c in common(style, seen)
    )


def minimal_intervals(n, check):
    # 布尔量随观察范围增大而单调。右界只前移。
    j = 0
    for i in range(n):
        j = max(j, i)
        while j <= n and not check(tuple(range(i, j))):
            j += 1
        if j > n:
            return
        if not check(tuple(range(i + 1, j))):
            yield i, j


def distinctions(rows, style, vs):
    n = len(rows[0])

    def ok(s):
        return extra(components(style, rows, s), vs)

    loc = [j for j in range(n) if len({r[j] for r in rows}) > 1]
    assert not any(ok((i,)) for i in loc)
    pairs = {p for p in combinations(loc, 2) if ok(p)}
    segments = list(minimal_intervals(n, ok))
    # 以下仅在 8 个版本上复核最短连续区间，没有枚举长文的地址子集。
    for i, j in segments:
        assert ok(range(i, j)) and not ok(range(i + 1, j)) and not ok(range(i, j - 1))
    print("固定位置对、按包含极小的连续段", len(pairs), segments)
    return pairs, segments


def relative(tk, rows):
    # 按相同中段的出现次序在原生词号上取前一枚和后一枚。
    key = tuple(tk.encode("終日，", add_special_tokens=False).ids)
    assert len(key) == 3
    addresses = []
    for r in rows:
        p = [
            (i - 1, i + len(key))
            for i in range(1, len(r) - len(key))
            if r[i : i + len(key)] == key
        ]
        assert len(p) == 2
        addresses.append(p)
    return addresses


def two_cases():
    # 新写法把旧组挤到同一个词值；三种表达形成间接冲突。
    # 只准同一观察使用一份解码，样本的写法标志不可见。
    e = [0, 0, 1, 1, 2, 2]
    seen = [0, 1, 1, 2, 2, 3]
    assert len(common(e, seen)) == 1
    assert set(seen[:2]).isdisjoint(seen[4:])
    # 同时允许全部写法，每份新增观察地址的共同函数不会减少。
    rows = [(a, b) for a, b in product(range(2), repeat=2)]
    x = [a ^ b for a, b in rows]
    assert (
        len(common(x, [a for a, b in rows]))
        == len(common(x, [b for a, b in rows]))
        == 1
    )
    assert len(common(x, rows)) == 2
    # 同一个配平差，一版和一组相反版本都会触发。
    assert extra({(1, 0, 0, 0)}, [(1, -1, -1, 1)])
    assert extra({(1, 0, 0, 1)}, [(1, -1, -1, 1)])
    vs = [(1, 0, -1, 0), (0, 1, 0, -1)]
    style = list(range(4))
    seen = [0, 0, 1, 2]
    for v in vs:
        assert width(common(style, seen), v) == width(ind(style), v) == 1
    u = [a - b for a, b in zip(*vs, strict=True)]
    assert width(common(style, seen), u) == Q(1, 2)
    assert not complete(style, seen, vs)
    # 末项先独有，后由零质量的中间项把两端连通。
    assert not complete(e, [0, 1, 1, 2, 2, 3], [(1, 0, 0, 0, -1, 0)])
    assert complete([0, 1, 2, 3], [0, 0, 1, 2], [(1, 2, -3, 0)])


def run(path, first, second, tok):
    tk, raw, rows = layouts(path, tok)
    assert len(raw) == 4 and len(rows) == 8
    h, _, _, _ = cut_profile(rows, 4)
    vs = list(null(h, len(rows)))
    assert len(vs) == 1
    spelling = [quotes(tk.decode(w))[0] for w in rows]
    swapping = [tuple(sorted(x)) for x in spelling]
    assert [len(ind(z)) for z in (spelling, swapping)] == [4, 2]
    a, _ = distinctions(rows, list(range(8)), vs)
    b, j = distinctions(rows, spelling, vs)
    c, k = distinctions(rows, swapping, vs)
    assert (len(a), len(b), len(c)) == (96, 36, 30) and c < b < a
    assert j == [(5, 10), (21, 27), (27, 32)]
    assert k == [(5, 10), (22, 32)]
    assert b - c == {(21, 26), (21, 27), (26, 31), (26, 32), (27, 31), (27, 32)}
    assert {(i, j) for i, j in c if j - i == 4} == {(5, 9)}
    assert (5, 21) in c and tk.decode([rows[0][21]]) == "　"
    assert len(components(spelling, rows, [27, 31])) == 3
    assert len(components(swapping, rows, [27, 31])) == 1
    counts = Counter(width(components(spelling, rows, p), vs[0]) for p in b)
    assert counts == {Q(1): 30, Q(1, 2): 6}
    assert all(
        complete(spelling, [(r[i], r[j]) for r in rows], vs) == ((i, j) in c)
        for i, j in b
    )
    print("只给排版等价时，稳定区别达到的比例", counts)
    # 无原典标记时，两个不同原词组，哪一个能表示共同区别？
    addr = relative(tk, rows)
    for t in range(2):
        pairs = [tuple(r[i] for i in ij[t]) for r, ij in zip(rows, addr, strict=True)]
        assert len(common(swapping, pairs)) == 2
        assert all(len(common(swapping, [ab[i] for ab in pairs])) == 1 for i in [0, 1])
        print("按内容找一处的原生地址", t, sorted(set(ij[t] for ij in addr)))
    # 把 8 版中的地址对全部冻住，把同一份空白移到第一句引文之前。
    variants = []
    for r in raw:
        t = tk.decode(r)
        a = t.index("「")
        more = t[:a] + "\n　　\n　　" + t[a:]
        q = tuple(tk.encode(more, add_special_tokens=False).ids)
        assert (
            tk.decode(q) == more
            and len(q) == len(rows[0])
            and quotes(more)[0] == quotes(t)[0]
        )
        variants.append(q)
    allrows = rows + variants
    kinds = [tuple(sorted(quotes(tk.decode(w))[0])) for w in allrows]
    remain = {p for p in c if len(components(kinds, allrows, p)) == 2}
    assert not remain
    assert all(len({w[i] for w in variants}) == 1 for i in [4, 5])
    print("增加第三种排版后，原地址对仍可用", len(remain))
    other, _, _, _ = cut_profile(allrows, 4)
    vs2 = list(null(other, len(allrows)))
    assert len(vs2) == 2
    full = [quotes(tk.decode(w))[0] for w in allrows]
    projected = [[mul(b, v) for v in vs2] for b in ind(full)]
    assert len({ray(t) for t in projected}) == 2
    assert all(any(t) for t in projected)
    assert ind(
        [
            ray(next(t for b, t in zip(ind(full), projected, strict=True) if b[i]))
            for i in range(12)
        ]
    ) == ind(kinds)
    # 对所有合法版本，核最少同时查多少处、连续最窄和两次自适应读取。
    ds = {
        frozenset(
            j for j, pair in enumerate(zip(u, v, strict=True)) if pair[0] != pair[1]
        )
        for i, u in enumerate(allrows)
        for j, v in enumerate(allrows[:i])
        if kinds[i] != kinds[j]
    }
    ds = {d for d in ds if not any(e < d for e in ds)}
    assert len(ds) == 6
    opt = []
    addr_set = sorted(set().union(*ds))
    for n in (1, 2, 3):
        opt = [
            p for p in combinations(addr_set, n) if all(d.intersection(p) for d in ds)
        ]
        assert len(opt) == (112 if n == 3 else 0)
    assert all(
        complete(full, [tuple(r[i] for i in p) for r in allrows], vs2) for p in opt
    )
    ints = list(
        minimal_intervals(len(rows[0]), lambda t: all(d.intersection(t) for d in ds))
    )
    assert sorted((j - i, i, j) for i, j in ints if j - i <= 10) == [
        (10, 5, 15),
        (10, 22, 32),
    ]
    print("12 版最短词位组、最小连续段", len(opt), ints)
    ans = []
    for r in allrows:
        t = tk.decode([r[9]])
        assert t in {"群", "飽", "無", "言"}
        if t in {"群", "飽"}:
            ans.append((t, tk.decode([r[14]])))
        else:
            ans.append((tk.decode([r[4]]), t))
    assert ind(ans) == ind(full) and len(common(kinds, ans)) == 2
    addr = relative(tk, allrows)
    for t in range(2):
        pairs = [
            tuple(r[i] for i in ij[t]) for r, ij in zip(allrows, addr, strict=True)
        ]
        assert len(common(kinds, pairs)) == 2
        assert all(len(common(kinds, [ab[i] for ab in pairs])) == 1 for i in [0, 1])
        print("12 版按内容找一处", t, sorted(set(ij[t] for ij in addr)))
    # 最后打开原典。与最初提议的两类核对，验证哪些词位对真的能解码。
    docs = load_sources(first, second)
    y = tuple(audit(tk, rows, docs))
    assert ind(y) == ind(swapping)
    assert ind(audit(tk, allrows, docs)) == ind(kinds)
    observed = [i for i in range(len(rows[0])) if len({w[i] for w in rows}) > 1]
    direct = {
        p
        for p in combinations(observed, 2)
        if all(
            y[i] == y[j] or any(rows[i][t] != rows[j][t] for t in p)
            for i, j in combinations(range(len(rows)), 2)
        )
    }
    assert direct == c
    print("跨版配对与原典同分组。核到完整配对的位置对", len(direct))


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) not in (1, 5):
        raise SystemExit(__doc__)
    two_cases()
    if len(sys.argv) == 5:
        run(*map(Path, sys.argv[1:]))
    print("OK")
