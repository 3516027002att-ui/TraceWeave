"""有限版、最大范数状态、按父项限制变化的可行性。无参数核小构造。
python -B -X utf8 check_required_channels.py [JSS原件.pdf tokenizer.json]
只有传参才读一页论文。交叉的两行仅供计算规则诊断。全程有理数，无模型、无拟合。
"""

from fractions import Fraction as Q
from itertools import combinations, product
from sys import argv


def matrix(n, f):
    return tuple(tuple(Q(f(i, j)) for j in range(n)) for i in range(n))


def metric(values):
    return matrix(len(values), lambda i, j: abs(values[i] - values[j]))


def mask(n, groups, cost=1):
    return matrix(n, lambda i, j: 0 if groups[i] == groups[j] else cost)


def raw(parents):
    n = len(parents[0][1])
    assert all(w >= 0 and len(d) == n for w, d in parents)
    return matrix(n, lambda i, j: sum(w * d[i][j] for w, d in parents))


def close(d):
    n = len(d)
    assert all(
        d[i][j] == d[j][i] >= 0 and d[i][i] == 0 for i, j in product(range(n), repeat=2)
    )
    for k in range(n):
        d = matrix(n, lambda i, j: min(d[i][j], d[i][k] + d[k][j]))
    # 同时实现所有记录对的距离。不只逐对构造。
    assert all(
        d[i][j] == max(abs(a - b) for a, b in zip(d[i], d[j], strict=True))
        for i, j in product(range(n), repeat=2)
    )
    return d


def step(parents, cap=None):
    d = raw(parents)
    if cap is None:
        assert close(d) == d
        return d
    return close(matrix(len(d), lambda i, j: min(d[i][j], cap[i][j])))


def fit(d, obs):
    """最少共同的双侧输出误差，连同达到误差的单一读法。"""
    assert all(a <= b for a, b in obs)
    assert len(obs) == len(d) and d == close(d)
    n = len(d)
    gap, i, j = max(
        (obs[i][0] - obs[j][1] - d[i][j], i, j) for i, j in product(range(n), repeat=2)
    )
    eps = max(Q(), gap / 2)
    z = tuple(min(obs[j][1] + eps + d[i][j] for j in range(n)) for i in range(n))
    assert all(a - eps <= v <= b + eps for v, (a, b) in zip(z, obs, strict=True))
    assert all(abs(z[i] - z[j]) <= d[i][j] for i, j in product(range(n), repeat=2))
    if gap > 0:
        assert z[i] - z[j] == d[i][j] and obs[i][0] - z[i] == eps == z[j] - obs[j][1]
    return eps, (i, j), z


def exact(vals):
    return [(Q(t), Q(t)) for t in vals]


def limits():
    # 一个最短路需要交替使用两份约束，不能简单按记录对取小。
    group1 = mask(3, [0, 0, 1])
    group2 = mask(3, [0, 1, 1])
    d = step([(1, group1)], group2)
    obs = exact([0, 0, 1])
    assert group1[0][2] == group2[0][2] == 1 and d[0][2] == 0
    assert fit(d, obs)[0] == Q(1, 2)
    # 对仅看每一对都不出错的更强例子，把中点观测改成宽区间。
    obs = [(Q(0), Q(0)), (Q(0), Q(1)), (Q(1), Q(1))]
    assert all(
        obs[i][0] - obs[j][1] <= min(group1[i][j], group2[i][j])
        for i, j in product(range(3), repeat=2)
    )
    assert fit(d, obs)[0] == Q(1, 2)
    # 浮动的旁路预算。三份读数若合用，首尾差只能为 .5。
    alt = step([(1, metric([Q(0), Q(1, 4), Q(1)]))], metric([Q(0), Q(3, 4), Q(1)]))
    assert alt[0][2] == Q(1, 2) and fit(alt, obs)[0] == Q(1, 4)
    # 一组等边的三态，二维可取，单一实数轴上不能同时实现。
    d = mask(3, "abc")
    assert d == close(d)
    pts = [(0, 0), (1, 0), (0, 1)]
    assert (
        matrix(
            3, lambda i, j: max(abs(a - b) for a, b in zip(pts[i], pts[j], strict=True))
        )
        == d
    )
    # 单轴若能保持所有距离，将第一个点平移到零，另外两个只可能是正负一。
    assert all(metric([0, b, c]) != d for b, c in product((-1, 1), repeat=2))
    # 三个读出依次分出每一个状态。逐个读出无冲突。
    for j in range(3):
        assert fit(d, exact(d[j]))[0] == 0
    print("连通、正距离与三态瓶颈核对成功。")


def grid(a, b):
    assert a > 0 > b
    return Q(3, 10) + a / (10 * (a - b))


def reports(samples, paired):
    choices = list(product(range(2), repeat=2)) if not paired else [(0, 0), (1, 1)]
    rows = [(samples[2 * i], samples[2 * j + 1]) for i, j in choices]
    # 给表中两个打印量各半个末位的余地，约定固定的插值算式。
    obs = [tuple(grid(a[s], b[s]) for s in (0, 1)) for a, b in rows]
    out = {}
    for size in range(3):
        for cols in combinations(range(2), size):
            labels = [tuple(p[i] for i in cols) for p in choices]
            d = mask(len(choices), labels)
            eps, ij, z = fit(d, obs)
            # 独立核算。每组输出须落在同一个数，均在[0,1]，标签不同无额外限制。
            lower = Q(0)
            for key in set(labels):
                here = [r for u, r in zip(labels, obs, strict=True) if u == key]
                lower = max(
                    lower, (max(a for a, b in here) - min(b for a, b in here)) / 2
                )
            assert eps == lower
            print(
                "两行" if paired else "交叉四行",
                "保留列",
                cols,
                "需放宽",
                eps,
                float(eps),
                "冲突",
                tuple(choices[k] for k in ij) if eps else None,
            )
            out[cols] = eps
    assert out[0, 1] == 0
    if paired:
        assert out[()] == Q(811, 1126080)
        assert out[0,] == out[1,] == 0
    else:
        assert out[()] > out[0,] > out[1,] > 0
        gaps = [obs[0][0] - obs[3][1], obs[2][0] - obs[0][1], obs[0][0] - obs[1][1]]
        assert gaps == [Q(811, 563040), Q(67, 27370), Q(2339, 538560)]
        print("两项同时、本次只换第一项、只换第二项的最小变化", list(map(float, gaps)))
        # 全读两列时要求数值本身的1-Lipschitz放大确实会错。与同值要求分开。
        parts = [metric([(p[k][0] + p[k][1]) / 2 for p in rows]) for k in range(2)]
        need = max(
            (obs[i][0] - obs[j][1]) / sum(d[i][j] for d in parts)
            for i, j in product(range(len(rows)), repeat=2)
            if i != j
        )
        assert need > 1
        assert fit(step([(need, d) for d in parts]), obs)[0] == 0
        print(
            "若只给印刷中心值，按两项绝对差之和限制，最小共同放大倍数",
            need,
            float(need),
        )
    return out


def main():
    limits()
    if len(argv) == 3:
        from pathlib import Path
        from unicodedata import normalize
        from check_mediation_zero import fitz, table, checked, blind, Tokenizer

        with fitz.open(checked(Path(argv[1]), blind.PAPER)) as d:
            pp = {
                i: " ".join(normalize("NFKC", d[i - 1].get_text()).split())
                for i in (14, 15)
            }
        obs, _ = table(
            pp, Tokenizer.from_file(str(checked(Path(argv[2]), blind.TOKEN)))
        )
        for paired in (True, False):
            reports(obs, paired)
    elif len(argv) != 1:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("禁用 -O")
    main()
