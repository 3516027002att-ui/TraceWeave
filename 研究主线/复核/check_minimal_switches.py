"""仿射递推里的极小合改、最低费用反例和从左到右的极小保留。
python -B -X utf8 check_minimal_switches.py
只用标准库。小取的词面对齐另见 check_parallel_residual.py。
"""

from fractions import Fraction as F
from itertools import product


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def mv(a, v):
    return tuple(dot(r, v) for r in a)


def vm(v, a):
    return mv(zip(*a, strict=True), v)


def basis(rows):
    """每份原前缀带费用和地址。消元后的向量只用于判秩。"""
    pivots = {}
    saved = []
    for cost, word, x in sorted(rows):
        z = tuple(map(F, x))
        for pivot, r in pivots.items():
            z = tuple(t - z[pivot] * y for t, y in zip(z, r, strict=True))
        if any(z):
            i = next(i for i, a in enumerate(z) if a)
            pivots[i] = tuple(t / z[i] for t in z)
            saved.append((cost, word, x))
    return saved


def extend(prefix, layer, choices):
    new = {}
    for src, rows in prefix.items():
        for b, (dst, mat, weight) in layer.get(src, {}).items():
            if b in choices:
                new.setdefault(dst, []).extend(
                    (cost + weight, word + (b,), mv(mat, x)) for cost, word, x in rows
                )
    return {dst: basis(rows) for dst, rows in new.items()}


def scan(layers, init, read, accept):
    """输入以原词为 0，首态编号 0，read 已扣掉原版读数。"""
    n = len(layers)
    fixed = [None] * (n + 1)
    fixed[n] = dict.fromkeys(accept, read)
    for i in reversed(range(n)):
        fixed[i] = {}
        for src, choices in layers[i].items():
            if 0 in choices:
                dst, mat, _ = choices[0]
                if dst in fixed[i + 1]:
                    fixed[i][src] = vm(fixed[i + 1][dst], mat)
    assert dot(fixed[0][0], init) == 0
    all_reps = live = {0: [(0, (), init)]}
    proofs = {}
    for i, layer in enumerate(layers):
        options = set().union(*(set(moves) for moves in layer.values()))
        all_reps = extend(all_reps, layer, options)
        trial = extend(live, layer, options)
        bad = [
            word
            for dst, rows in trial.items()
            if dst in fixed[i + 1]
            for _, word, x in rows
            if dot(fixed[i + 1][dst], x)
        ]
        if bad:
            proofs[i] = min(bad) + (0,) * (n - i - 1)
            live = extend(live, layer, {0})
        else:
            live = trial
    least = min(
        (
            (cost, word)
            for dst, rows in all_reps.items()
            if dst in accept
            for cost, word, x in rows
            if dot(read, x)
        ),
        default=None,
    )
    return least, proofs


def verify(layers, init, read, accept=(0,)):
    """独立穷举微型例，给出全部极小改动、保留和按费用挑出的真版本。"""
    n = len(layers)
    costs = {}

    def walk(i, src, v, path, cost):
        if i == n:
            if src in accept and dot(read, v):
                costs[path] = cost
            return
        for b, (dst, mat, weight) in layers[i].get(src, {}).items():
            walk(i + 1, dst, mv(mat, v), path + (b,), cost + weight)

    walk(0, 0, init, (), 0)

    def support(word):
        return frozenset(i for i, b in enumerate(word) if b)

    def minimal(sets):
        return {x for x in sets if not any(y < x for y in sets)}

    edits = minimal({support(w) for w in costs})
    kept = minimal(
        {
            support(w)
            for w in product((0, 1), repeat=n)
            if all(support(w) & x for x in edits)
        }
    )
    result, proofs = scan(layers, init, read, accept)
    assert result == min(((c, w) for w, c in costs.items()), default=None)
    assert frozenset(proofs) in kept
    for i, w in proofs.items():
        assert w in costs and support(w).intersection(proofs) == {i}
    return edits, kept, result, proofs


def affine(f, d):
    """按 f(x) 的值恢复仿射矩阵并加齐次坐标。"""
    c = f((F(0),) * d)
    rows = [f(tuple(F(j == i) for j in range(d))) for i in range(d)]
    return tuple(tuple(r[i] - t for r in rows) + (t,) for i, t in enumerate(c)) + (
        (F(0),) * d + (F(1),),
    )


def independent(pairs):
    return [{0: {0: (0, a, 0), 1: (0, b, cost)}} for a, b, cost in pairs]


def family(*sets):
    return {frozenset(s) for s in sets}


def grammar():
    idle = affine(lambda x: x, 1)
    inc = affine(lambda x: (x[0] + 1,), 1)
    start = (0, 1)
    # 两条合法读法。不必｜同 及 必｜不同。只在第二位被改变时写入 1。
    coupled = [
        {0: {0: (0, idle, 0), 1: (1, idle, 1)}},
        {0: {0: (0, idle, 0)}, 1: {1: (0, inc, 1)}},
    ]
    a, b, best, proof = verify(coupled, start, (1, 0))
    assert a == family([0, 1]) and b == family([0], [1])
    assert best == (2, (1, 1)) and set(proof) == {1}
    # 公共输出为两个分支的混合情形映射。把两位误当独立，会凭空生出半句。
    loose = independent([(idle, idle, 1), (idle, inc, 1)])
    assert verify(loose, start, (1, 0))[:2] == (family([1]), family([1]))
    # 许可链可以很长，任意真子集都不能构成一个改本。
    middle = {0: {0: (0, idle, 0)}, 1: {1: (1, idle, 1)}}
    long = [coupled[0]] + [middle] * 4 + [coupled[1]]
    assert verify(long, start, (1, 0))[0] == family(range(6))
    print("小取，联动改动 (285,286)，可保留 (285) 或 (286)，顺扫选择 (286)")


def backward(a, v):
    # A = I/2 - kk^T/4 的逆作用。
    k = a
    return tuple(2 * (x + y * dot(k, v) / (2 - dot(k, k))) for x, y in zip(v, k))


def tight(n):
    """d 个有收缩的可逆更新，只有一条从第一处走到最末的无捷径路径。"""
    z = (F(0),) * n
    original = z
    dual = z
    pairs = []
    for i in range(n):
        e = tuple(F(j == i) for j in range(n))
        scale = 2 + sum(map(abs, dual))
        k = tuple((a + b) / scale for a, b in zip(e, dual, strict=True))
        assert 0 < dot(k, k) < 1
        v = F(1) if i == 0 else dot(k, original) / 2

        def on(x, k=k, v=v):
            return tuple(t / 2 + u * (v - dot(k, x) / 2) / 2 for t, u in zip(x, k))

        pairs.append((affine(on, n), affine(lambda x: tuple(t / 2 for t in x), n), 1))
        original = on(original)
        dual = backward(k, e)
    read = dual + (-dot(dual, original),)
    a, b, _, _ = verify(independent(pairs), z + (1,), read)
    assert a == family(range(n)) and b == family(*([i] for i in range(n)))
    print("可逆收缩，维数和极小合改大小", n, len(next(iter(a))))


def examples():
    # 中间坐标让一步贵反例与两步便宜反例并存。
    idle = affine(lambda x: x, 2)
    write = affine(lambda x: (x[0] + 1, x[1]), 2)
    use = affine(lambda x: (x[0], x[1] + x[0]), 2)
    direct = affine(lambda x: (x[0], x[1] - 1), 2)
    ops = independent([(idle, write, 1), (idle, use, 2), (idle, direct, 6)])
    init, read = (0, 0, 1), (0, 1, 0)
    a, b, cheap, proof = verify(ops, init, read)
    assert a == family([0, 1], [2]) and b == family([0, 2], [1, 2])
    assert cheap == (3, (1, 1, 0)) and set(proof) == {1, 2}
    print("最低费用反例", cheap, "顺扫保留及删一处的证据", proof)
    assert verify(ops[:1], init, read)[:3] == (set(), family([]), None)
    # 维数小也能有很长的极小反例，原更新每步都丢 1 秩。
    keep = affine(lambda x: x, 1)
    zero = affine(lambda x: (0,), 1)
    cases = independent([(zero, keep, 1)] * 5)
    assert verify(cases, (1, 1), (1, 0))[0] == family(range(5))
    # 阈值下即使两种更新都可逆，多个次阈值变化也能叠加。
    for n in (2, 5, 9):
        assert all(
            (F(1, 4) ** (n - sum(p)) - F(1, 4) ** n > F(1, 2)) == all(p)
            for p in product((0, 1), repeat=n)
        )
    # 同许可态，存在多个可选后缀、多个入口且有无效前缀。
    q = {0: (0, idle, 0), 1: (1, write, 4), 2: (0, write, 1)}
    r = {0: (1, idle, 0), 1: (0, use, 1), 2: (1, direct, 7)}
    test = [{0: q, 1: r}] * 5
    assert verify(test, init, read)[2][0] == 5


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("需要启用断言")
    grammar()
    for n in (1, 2, 3, 4, 5):
        tight(n)
    examples()
    print("OK")
