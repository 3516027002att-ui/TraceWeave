"""固定头的组合读写。仅用四步有理数，独立枚举开关与多项式对照。
python -B -X utf8 check_head_paths.py
依赖 NumPy。无模型、训练、语料或随机采样。
"""
from fractions import Fraction as F
from itertools import product
from math import prod

import numpy as np


def col(*values):
    return np.array([F(x) for x in values], dtype=object)


def outer(a, b):
    return np.outer(a, b)


def zero(rows, cols):
    return np.full((rows, cols), F(0), dtype=object)


def equal(a, b):
    if not np.array_equal(a, b):
        raise AssertionError((a, b))


def vec_sq(a):
    return a @ a


k = [col(1, 0), col("3/5", "4/5"), col(0, 1), col("-3/5", "4/5")]
q = [col("1/2", 0), col("-2/5", "1/10"), col("2/5", "1/5"), col(0, "1/2")]
v = [col(7, 3), col(2, 9), col(-4, 2), col(1, -1)]
alpha, beta = col("3/4", "9/10", "7/8", "4/5"), col("1/3", "3/4", "2/3", "1/2")
n, d, m = len(k), k[0].size, v[0].size
init = np.stack([col("1/3", "1/5"), col(0, "-1/2")])
eye = np.diag(col(1, 1))
a, b = [x*y for x, y in zip(alpha, k)], [x*y for x, y in zip(beta, k)]
subsets = [tuple(i for i, on in enumerate(z) if on) for z in product((0, 1), repeat=n)]


def direct(z):
    # 先遗忘，再根据真实的前一步状态作一轮修正，不用均值系统。
    state = init.copy()
    outputs = []
    for i, gate in enumerate(z):
        state = alpha[i]*state
        if gate:
            state = state + beta[i]*outer(k[i], v[i]-state.T@k[i])
        outputs.append(state.T@q[i])
    return np.stack(outputs)


def check(p, weight):
    vs = p*(1-p)
    A = [alpha[i]*eye-p[i]*outer(b[i], a[i]) for i in range(n)]
    samples = []
    for bits in product((0, 1), repeat=n):
        prob = prod(p[i] if t else 1-p[i] for i, t in enumerate(bits))
        samples.append((bits, prob, direct(bits)))

    mu, P = init.copy(), zero(d, d)
    innovations, starts, up, mean, per_read = [], [], [], [], []
    for i in range(n):
        r = v[i]-mu.T@a[i]
        innovations.append(r)
        s = vs[i]*vec_sq(r)
        u = s+vs[i]*(a[i]@P@a[i])
        starts.append(s)
        up.append(u)
        mu = A[i]@mu+p[i]*outer(b[i], v[i])
        P = A[i]@P@A[i].T + u*outer(b[i], b[i])
        mean.append(mu.T@q[i])
        per_read.append(weight[i]*(q[i]@P@q[i]))
    mean = np.stack(mean)
    equal(mean, sum(prob*y for _, prob, y in samples))

    H, J = zero(d, d), zero(d, d)
    down, finish = [None]*n, [None]*n
    for i in reversed(range(n)):
        H = H+weight[i]*outer(q[i], q[i])
        J = J+weight[i]*outer(q[i], q[i])
        down[i] = b[i]@H@b[i]
        finish[i] = b[i]@J@b[i]
        H = A[i].T@H@A[i] + vs[i]*down[i]*outer(a[i], a[i])
        J = A[i].T@J@A[i]

    K, W = zero(n, n), zero(n, n)
    for i in range(n):
        x = b[i]
        for h in range(i, n):
            if i < h:
                K[h, i] = a[h]@x
                x = A[h]@x
            W[h, i] = q[h]@x
        equal(down[i], finish[i]+sum(vs[h]*K[h, i]**2*down[h] for h in range(i+1, n)))
        equal(up[i], starts[i]+vs[i]*sum(up[l]*K[i, l]**2 for l in range(i)))

    def centered(z, s):
        return prod(z[i]-p[i] for i in s)

    terms, masses = {}, {}
    for s in sorted(subsets, key=len)[1:]:
        factor = prod(vs[i] for i in s)
        coeff = sum(prob*centered(bits, s)*y for bits, prob, y in samples) / factor
        scale = prod(-K[j, i] for i, j in zip(s, s[1:]))
        rule = np.stack([W[j, s[-1]]*scale*innovations[s[0]] for j in range(n)])
        equal(rule, coeff)
        terms[s] = coeff
        for j in range(n):
            masses[s, j] = weight[j]*factor*vec_sq(coeff[j])

    for bits, _, y in samples:
        equal(y, mean+sum(centered(bits, s)*c for s, c in terms.items()))

    def mass(f):
        return sum(x for (s, j), x in masses.items() if f(s, j))

    equal(sum(masses.values()), sum(per_read))
    for i in range(n):
        equal(per_read[i], sum(pr*weight[i]*vec_sq(y[i]-mean[i]) for _, pr, y in samples))
        equal(per_read[i], mass(lambda s, j: j == i))
        equal(starts[i]*down[i], mass(lambda s, j: s[0] == i))
        equal(up[i]*down[i], mass(lambda s, j: i in s))
        equal(up[i]*finish[i], mass(lambda s, j: s[-1] == i))
        equal(starts[i]*finish[i], mass(lambda s, j: s == (i,)))
        equal((up[i]-starts[i])*(down[i]-finish[i]), mass(lambda s, j: i in s[1:-1]))
        for h in range(i+1, n):
            val = up[i]*vs[h]*K[h, i]**2*down[h]
            equal(val, mass(lambda s, j: (i, h) in zip(s, s[1:])))
        for h in range(i, n):
            equal(up[i]*weight[h]*W[h, i]**2, mass(lambda s, j: j == h and s[-1] == i))
    # 已知若干开关的最小平方误差，独立按观测分组。
    for seen in subsets:
        groups = {}
        for bits, pr, y in samples:
            groups.setdefault(tuple(bits[i] for i in seen), []).append((pr, y))
        mse = F(0)
        for group in groups.values():
            ybar = sum(pr*y for pr, y in group)/sum(pr for pr, _ in group)
            mse += sum(pr*sum(weight[t]*vec_sq(y[t]-ybar[t]) for t in range(n))
                       for pr, y in group)
        equal(mse, mass(lambda s, j: not set(s).issubset(seen)))
    print("variance", float(sum(per_read)), "by order",
          [round(float(mass(lambda s, j: len(s) == h)), 9) for h in range(1, n+1)])
    return A, vs, up, starts, per_read, masses


if __name__ == "__main__":
    check(col("1/2", "1/3", "2/3", "3/4"), col(1, 0, 2, 3))
    check(col("1/2", "1/2", "1/2", "1/2"), col(0, 0, 0, 1))
    check(col("1/2", "1/2", "1/2", "1/2"), col(0, 0, 0, 0))
