"""非对称距离、共用读出和对照调用。小图穷举只用于核对最短路给出的证据。
python -B -X utf8 check_joint_changes.py
"""

from fractions import Fraction as Q
from itertools import product, combinations
from check_required_channels import matrix, metric, mask, raw, exact


def close(a):
    n = len(a)
    assert all(a[i][i] == 0 and min(a[i]) >= 0 for i in range(n))
    for k in range(n):
        a = matrix(n, lambda i, j: min(a[i][j], a[i][k] + a[k][j]))
    assert all(
        a[i][j] == max([Q()] + [x - y for x, y in zip(a[i], a[j], strict=True)])
        for i, j in product(range(n), repeat=2)
    )
    return a


def solve(d, obs, mon, scale):
    # mon 为一组双向、可正可零、独立终端之间的要求。
    n = len(d)
    assert len(obs) == n and d == close(d)
    assert all(i != j and 0 <= min(i, j) <= max(i, j) < n and w >= 0 for i, j, w in mon)
    assert all(p <= q for p, q in obs)
    assert scale >= 0
    cap = [list(row) for row in d]
    for i, j, w in mon:
        cap[i][j] = min(cap[i][j], w * scale)
        cap[j][i] = min(cap[j][i], w * scale)
    dist = close(cap)
    lack, i, j = max(
        (obs[i][0] - obs[j][1] - dist[i][j], i, j)
        for i, j in product(range(n), repeat=2)
    )
    eps = max(Q(), lack / 2)
    z = [min(obs[j][1] + eps + dist[i][j] for j in range(n)) for i in range(n)]
    assert all(a - eps <= u <= b + eps for (a, b), u in zip(obs, z, strict=True))
    assert all(z[i] - z[j] <= d[i][j] for i, j in product(range(n), repeat=2))
    assert all(abs(z[i] - z[j]) <= w * scale for i, j, w in mon)
    return eps, z


def proof(d, obs, mon):
    # 固定的最大距离和一组终端。小图列出全部简单路径，给出正缺口的见证。
    n = len(d)
    assert n <= 6
    if solve(d, obs, (), Q())[0]:
        raise ValueError("未加新要求时已经有冲突")
    adj = [[(j, d[i][j], Q()) for j in range(n) if j != i] for i in range(n)]
    for i, j, w in mon:
        adj[i].append((j, Q(), Q(w)))
        adj[j].append((i, Q(), Q(w)))
    need = Q()
    path = None
    stack = [((i,), Q(), Q()) for i in range(n)]
    while stack:
        p, a, b = stack.pop()
        gap = obs[p[0]][0] - obs[p[-1]][1] - a
        if gap > 0:
            if not b:
                return None, (p, a, b)
            if gap / b > need:
                need, path = gap / b, (p, a, b)
        stack.extend((p + (j,), a + c, b + w) for j, c, w in adj[p[-1]] if j not in p)
    eps, z = solve(d, obs, mon, need)
    assert eps == 0
    if need:
        assert solve(d, obs, mon, need * Q(999, 1000))[0] > 0
        p, a, b = path
        assert z[p[0]] - z[p[-1]] == obs[p[0]][0] - obs[p[-1]][1] == a + b * need
    return need, path


def examples():
    # 左原、右原、左混、右混。两个混合调用输入严格相同。
    d = mask(4, [0, 1, 2, 2])
    obs = exact([0, 1]) + [(Q(), Q(1))] * 2
    for x, y in [(1, 1), (1, 2), (2, 3), (0, 2), (0, 0)]:
        mon = [(0, 2, x), (1, 3, y)]
        assert all(proof(d, obs, [m])[0] == 0 for m in mon)
        lam, p = proof(d, obs, mon)
        assert lam == (Q(1, x + y) if x + y else None)
        if x + y:
            eps, z = solve(d, obs, mon, lam)
            assert z == [0, 1, Q(x, x + y), Q(x, x + y)]
            print(
                "权重",
                x,
                y,
                "最小共同变化",
                lam,
                "迫使这次变化的路径",
                p,
                "共同值",
                z[2],
            )
            for k in (Q(), lam / 2, lam, lam + 1):
                assert solve(d, obs, mon, k)[0] == max(0, (1 - (x + y) * k) / 2)
        else:
            assert solve(d, obs, mon, 100)[0] == Q(1, 2)
    # 单向零保留顺序，不强制同值。上调和下调不对称。
    values = [Q(0), Q(1, 3), Q(1)]
    a = matrix(3, lambda i, j: max(0, values[i] - values[j]))
    assert a == close(a) and a[0][2] == 0 and a[2][0] == 1
    assert solve(a, exact(values), (), 0)[0] == 0
    assert solve(a, exact(values[::-1]), (), 0)[0] == Q(1, 2)
    # 任意两个固定边的合取；证明与闭包分别核对。此处同一读出共 4 个观测点。
    b = matrix(4, lambda i, j: max(0, [0, 1, 1, 2][i] - [0, 1, 1, 2][j]))
    c = metric([0, 0, Q(1, 3), Q(2, 3)])
    h = close(raw([(Q(1, 3), b), (Q(1, 2), c)]))
    obs = [(Q(), Q()), (Q(1, 5), Q(1, 3)), (Q(1, 4), Q(1, 2)), (Q(3, 4), Q(1))]
    n = 0
    for e, f in combinations(combinations(range(4), 2), 2):
        mon = [(*e, Q(1)), (*f, Q(2))]
        lam, _ = proof(h, obs, mon)
        assert lam is not None
        for k in (Q(), Q(1, 8), Q(1, 4), Q(1, 2), Q(1)):
            eps, z = solve(h, obs, mon, k)
            assert (eps == 0) == (k >= lam)
        n += 1
    print("有向距离与两处联合约束，小图核对", n)
    try:
        proof(a, exact(values[::-1]), [])
    except ValueError:
        pass
    else:
        raise AssertionError("完整系统不相容时不应给出路线保证")
    # 允许隐藏的附加坐标时，令终端相等仍可区分中间态。
    d = metric([0, 1])
    assert proof(d, [(0, 1)] * 2, [(0, 1, 1)])[0] == 0
    assert proof(d, exact([0, 1]), [(0, 1, 1)])[0] == 1
    print("同一个中间状态上的两种读出不能混用。")


def commitments():
    # 三份彼此不同的原答，三组混合输入只准共用一个回答。
    # 枚举最小冲突组与最多可以同时保持不变的方向，再直接按共同值核验。
    d = mask(6, [0, 1, 2, 3, 3, 3], 2)
    obs = exact([0, 1, 2]) + [(Q(), Q(2))] * 3
    labels = range(3)
    mon = [(i, i + 3, 1) for i in labels]
    for tau, expected in [(Q(), 2), (Q(1, 2), 1), (Q(1), 0)]:
        feasible = set()
        for r in range(4):
            for part in combinations(labels, r):
                subset = [mon[i] for i in part]
                eps, z = solve(d, obs, subset, tau)
                if eps == 0:
                    feasible.add(frozenset(part))
                    assert len(set(z[3:])) == 1
        loss = 3 - max(map(len, feasible))
        # 最优共同值可在一个区间端点取到。开区间的阈值 0.5 与 1 专门复核等号。
        true_loss = min(
            sum(abs(x - i) > tau for i in labels)
            for x in {
                max(Q(), min(Q(2), Q(i) + s * tau)) for i in labels for s in (-1, 1)
            }
        )
        assert loss == true_loss == expected
        assert all(frozenset({i}) in feasible for i in labels)
        print("允许差", tau, "至少变化超过允许差的组数", loss, "无一组单独被迫")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("需开启断言")
    examples()
    commitments()
