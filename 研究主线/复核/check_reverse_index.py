"""四步小例的反查。对所有非空连续前缀，检查区间质量、端点及条件分支。
运行 python -B -X utf8 check_reverse_index.py，不加载模型。
"""
from fractions import Fraction as F
from itertools import accumulate

from check_head_paths import a, b, check, col, d, equal, eye, n, outer, q, zero


class Block:
    """仅为核对恒等式。用极小稠密矩阵，不作速度测试。"""

    def __init__(self, l, r, A, U, width):
        self.l, self.r = l, r
        self.left = self.right = None
        if r-l <= width:
            self.M, self.G = eye.copy(), zero(d, d)
            for i in range(l, r):
                self.G = A[i]@self.G@A[i].T + U[i]*outer(b[i], b[i])
                self.M = A[i]@self.M
        else:
            mid = (l+r)//2
            self.left, self.right = c = Block(l, mid, A, U, width), Block(mid, r, A, U, width)
            self.M = c[1].M@c[0].M
            self.G = c[1].G + c[1].M@c[0].G@c[1].M.T

    def skip_or_find(self, t, x, u, A, U):
        # 在 [l, min(r,t)) 内由后往前找。剩余数为零也必须跳过零质量段。
        if self.l >= t:
            return None, x, u
        if self.r <= t:
            mass = x@self.G@x
            if u >= mass:
                return None, self.M.T@x, u-mass
        if self.right is not None:
            j, x, u = self.right.skip_or_find(t, x, u, A, U)
            return (j, x, u) if j is not None else self.left.skip_or_find(t, x, u, A, U)
        for j in reversed(range(self.l, min(self.r, t))):
            v = U[j]*(x@b[j])**2
            if u < v:
                return j, x, u
            x, u = A[j].T@x, u-v
        return None, x, u


def run(width, A, nu, U, start, totals, masses, w):
    root = Block(0, n, A, U, width)
    P = zero(d, d)
    count = zero(d, d)
    tested = 0
    for h in range(n):
        P = A[h]@P@A[h].T + U[h]*outer(b[h], b[h])
        count = A[h]@count@A[h].T + (U[h]+nu[h]*(a[h]@count@a[h]))*outer(b[h], b[h])
        r = q[h]
        total = r@P@r
        equal(w[h]*total, totals[h])
        equal(w[h]*(r@count@r), sum(len(T)*v for (T, end), v in masses.items() if end == h))
        skipped, x, rem = root.skip_or_find(h+1, r, total, A, U)
        equal(skipped, None)
        equal(rem, 0)
        for i in reversed(range(h+1)):
            r = A[i].T@r
        equal(x, r)
        if w[h] == 0 or total == 0:
            continue

        def path(u):
            j, rest, vec, t = None, u, q[h], h+1
            found = []
            while True:
                j, x, rest = root.skip_or_find(t, vec, rest, A, U)
                if j is None:
                    raise AssertionError("错过正权重组")
                rest /= (x@b[j])**2
                found.append(j)
                if rest < start[j]:
                    return tuple(reversed(found))
                vec, t, rest = a[j], j, (rest-start[j])/nu[j]

        groups = [(T, v/w[h]) for (T, end), v in masses.items() if h == end and v > 0]
        groups.sort(key=lambda z: tuple(-i for i in reversed(z[0])))
        endpoints = list(accumulate((v for _, v in groups), initial=F(0)))
        equal(endpoints[-1], total)
        for (T, _), l, r in zip(groups, endpoints, endpoints[1:]):
            for u in (l, (l+r)/2):
                if path(u) != T:
                    raise AssertionError((T, path(u)))
            tested += 1
        for r in (1, 2, 3, 5, 13):
            returned = {path(total*F(2*i+1, 2*r)) for i in range(r)}
            if any(v*r >= total and T not in returned for T, v in groups):
                raise AssertionError("遗漏超过阈值的组")
    equal(P, root.G)
    return tested


if __name__ == "__main__":
    for weights, probs in [(col(1, 0, 2, 3), col("1/2", "1/3", "2/3", "3/4")),
                           (col(0, 0, 0, 1), col("1/2", "1/2", "1/2", "1/2")),
                           (col(0, 0, 0, 0), col("1/2", "1/2", "1/2", "1/2"))]:
        inputs = check(probs, weights)
        print("检查正权组，叶长依次为 1、2、3、4", [run(width, *inputs, weights) for width in range(1, n+1)])
