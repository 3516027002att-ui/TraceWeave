"""仿射递推的条件读出。用既有四步有理数、非均匀禁配和恒定读取复核。
python -B -X utf8 check_read_channels.py
无模型加载或拟合。依赖 NumPy。
"""

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product
from math import prod
import sys

import numpy as np
import check_head_paths as head
from check_interval_use import check


@dataclass
class Edge:
    u: int
    v: int
    p: F
    a: np.ndarray
    b: np.ndarray
    w: np.ndarray
    c: F


def graph(case):
    stages = []
    for i in range(4):
        edges = []
        for u in [0, 1] if i and case == "limited" else [0]:
            par = (
                F(i + 1, i + 3)
                if case == "limited"
                else head.col("1/2", "1/3", "2/3", "3/4")[i]
            )
            if u:
                par = F(0)
            for bit, p in enumerate([1 - par, par]):
                if not p:
                    continue
                a = head.alpha[i] * head.eye - bit * head.outer(head.b[i], head.a[i])
                b = bit * head.b[i] * head.v[i][0]
                w = a.T @ head.q[i]
                c = head.q[i] @ b
                if case == "steady":
                    a = head.eye
                    b = head.col(bit, 0)
                    w = head.col(1, 0)
                    c = F(0)
                edges.append(Edge(u, bit if case == "limited" else 0, p, a, b, w, c))
        stages.append(edges)
    return stages, head.init[:, 0]


def sq(v):
    return np.outer(v, v)


def tr(a, b):
    return np.trace(a @ b)


def group(stage, field):
    result = defaultdict(list)
    for i, e in enumerate(stage):
        result[getattr(e, field)].append((i, e))
    return dict(result)


def forward(stages, x):
    d = len(x)
    pi = [{0: F(1)}]
    mu = [{0: x}]
    cov = [{0: head.zero(d, d)}]
    eps = []
    for stage in stages:
        incoming = group(stage, "v")
        prob = {}
        means = {}
        noise = {}
        cond = {}
        for v, entries in incoming.items():
            prob[v] = sum(e.p * pi[-1][e.u] for _, e in entries)
            r = {i: e.p * pi[-1][e.u] / prob[v] for i, e in entries}
            means[v] = sum(r[i] * (e.a @ mu[-1][e.u] + e.b) for i, e in entries)
            for i, e in entries:
                noise[i] = e.a @ mu[-1][e.u] + e.b - means[v]
            cond[v] = sum(
                r[i] * (sq(noise[i]) + e.a @ cov[-1][e.u] @ e.a.T) for i, e in entries
            )
        pi.append(prob)
        mu.append(means)
        cov.append(cond)
        eps.append(noise)
    return pi, mu, cov, eps


def reverse(stages, pi, d):
    n = len(stages)
    pair = [{} for _ in range(n + 1)]
    raw = [{} for _ in range(n + 1)]
    local = [{} for _ in range(n)]
    for s in pi[n]:
        raw[n][s] = head.zero(d, d)
        for t in pi[n]:
            pair[n][s, t] = head.zero(d, d)
    for j in reversed(range(n)):
        links = group(stages[j], "u")
        for s in links:
            for t in links:
                pair[j][s, t] = sum(
                    e.p
                    * f.p
                    * (head.outer(e.w, f.w) + e.a.T @ pair[j + 1][e.v, f.v] @ f.a)
                    for _, e in links[s]
                    for _, f in links[t]
                )
            raw[j][s] = sum(
                e.p * (sq(e.w) + e.a.T @ raw[j + 1][e.v] @ e.a) for _, e in links[s]
            )
            local[j][s] = (
                sum(
                    e.p * (sq(e.w) + e.a.T @ pair[j + 1][e.v, e.v] @ e.a)
                    for _, e in links[s]
                )
                - pair[j][s, s]
            )
            recur = local[j][s] + sum(
                e.p * e.a.T @ (raw[j + 1][e.v] - pair[j + 1][e.v, e.v]) @ e.a
                for _, e in links[s]
            )
            head.equal(raw[j][s] - pair[j][s, s], recur)
    return pair, raw, local


def table(stages, x):
    n = len(stages)
    rows = []
    weights = []
    xs = []
    output = []
    for path in product(*(range(len(s)) for s in stages)):
        links = [s[a] for s, a in zip(stages, path)]
        if any(e.v != f.u for e, f in zip(links, links[1:])):
            continue
        state = [x]
        out = []
        for e in links:
            out.append(e.w @ state[-1] + e.c)
            state.append(e.a @ state[-1] + e.b)
        rows.append(path)
        weights.append(prod(e.p for e in links))
        xs.append(state)
        output.append(out)
    assert sum(weights) == 1 and all(len(row) == n for row in rows)
    return rows, weights, xs, output


def verify(case):
    stages, x = graph(case)
    n = len(stages)
    pi, mu, cov, eps = forward(stages, x)
    pair, raw, local = reverse(stages, pi, len(x))
    rows, weights, xs, out = table(stages, x)

    def state(r, t):
        return stages[t - 1][r[t - 1]].v if t else 0

    by_interval = defaultdict(F)
    for h in range(n):
        values = [v[h] for v in out]
        if case == "head":
            for r, y in zip(rows, values):
                assert head.direct(r)[h, 0] == y
        terms, m, _ = check(rows, values, weights, state)
        for k, v in m.items():
            by_interval[k] += v
        # 每个实际读点分别算回去，直接核对每个版本的区间差，包括对角。
        adj = {s: head.col(0, 0) for s in pi[n]}
        off = {s: F(0) for s in pi[n]}
        for j in reversed(range(n)):
            coeff = [e.a.T @ adj[e.v] + int(j == h) * e.w for e in stages[j]]
            const = [off[e.v] + adj[e.v] @ e.b + int(j == h) * e.c for e in stages[j]]
            links = group(stages[j], "u")
            adj = {s: sum(e.p * coeff[k] for k, e in links[s]) for s in links}
            off = {s: sum(e.p * const[k] for k, e in links[s]) for s in links}
            for a, path in enumerate(rows):
                s = state(path, j)
                vec = coeff[path[j]] - adj[s]
                diag = vec @ mu[j][s] + const[path[j]] - off[s]
                assert diag == terms.get((j, j), [F(0)] * len(rows))[a]
                for i in reversed(range(j)):
                    assert (
                        vec @ eps[i][path[i]]
                        == terms.get((i, j), [F(0)] * len(rows))[a]
                    )
                    vec = stages[i][path[i]].a.T @ vec
    for j in range(n):
        assert sum(v for (i, h), v in by_interval.items() if i < h == j) == sum(
            p * tr(cov[j][s], local[j][s]) for s, p in pi[j].items()
        )
        # 顺次向左找每个起点。用逆向条件概率，不采样。
        trail = {s: p * local[j][s] for s, p in pi[j].items()}
        for i in reversed(range(j)):
            dest = {s: head.zero(len(x), len(x)) for s in pi[i]}
            origin = F(0)
            for k, e in enumerate(stages[i]):
                back = pi[i][e.u] * e.p / pi[i + 1][e.v]
                origin += back * (eps[i][k] @ trail[e.v] @ eps[i][k])
                dest[e.u] += back * e.a.T @ trail[e.v] @ e.a
            assert origin == by_interval[i, j]
            trail = dest
    part = []
    for t in range(1, n):
        total = sum(p * tr(cov[t][s], raw[t][s]) for s, p in pi[t].items())
        fixed = sum(p * tr(cov[t][s], pair[t][s, s]) for s, p in pi[t].items())
        cross = sum(v for (i, j), v in by_interval.items() if i < t <= j)
        assert total - fixed == cross
        # 每份后文固定，重新将所有允许前文交叉。按总平方差的一半计算。
        direct = F(0)
        for a, r in enumerate(rows):
            s = state(r, t)
            for b, other in enumerate(rows):
                if state(other, t) != s:
                    continue
                alt = xs[b][t]
                for k in range(t, n):
                    e = stages[k][r[k]]
                    direct += (
                        weights[a]
                        * weights[b]
                        / (2 * pi[t][s])
                        * (e.w @ alt + e.c - out[a][k]) ** 2
                    )
                    alt = e.a @ alt + e.b
        assert direct == total
        part.append((fixed, cross))
    print(
        case,
        "路径",
        len(rows),
        "各切口均值读法与改读",
        [(float(a), float(b)) for a, b in part],
    )
    if case == "steady":
        assert all(a > 0 and not b for a, b in part)
    else:
        assert any(a > 0 and b > 0 for a, b in part)
    print(
        "不同端点合计、逐切口合计",
        float(sum(v for (i, j), v in by_interval.items() if i < j)),
        float(sum(b for _, b in part)),
    )


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 1:
        raise SystemExit(__doc__)
    for name in ("head", "limited", "steady"):
        verify(name)
