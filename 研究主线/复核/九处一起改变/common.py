import os

for _k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_k, "1")

import json
import math
from bisect import bisect_right
from fractions import Fraction
from math import gcd

import numpy as np
import psutil
from scipy.optimize import linprog
from scipy.sparse import csr_matrix

MODELS = ("dec", "qwen", "bloom", "smol")
KINDS = ("raw", "linear")
WMODES = ("0", "1", "both")
EPS = 1e-8
MEM_LIMIT = 480 * 1024 * 1024
MIN_AVAILABLE = 1700 * 1024 * 1024


def lcm(a, b):
    return a // gcd(a, b) * b


def check_memory():
    vm = psutil.virtual_memory()
    if vm.available < MIN_AVAILABLE:
        raise MemoryError(
            "available memory below 1700 MiB: %d bytes" % vm.available
        )
    rss = psutil.Process().memory_info().rss
    if rss > MEM_LIMIT:
        raise MemoryError("process RSS exceeds 480 MiB: %d bytes" % rss)


def error_text(exc):
    return "%s: %s" % (type(exc).__name__, str(exc))


def _lcm_fracs(fr):
    L = 1
    for f in fr:
        L = lcm(L, f.denominator)
    return L


def primitive_ints_from_fracs(fr):
    L = _lcm_fracs(fr)
    ints = [f.numerator * (L // f.denominator) for f in fr]
    g = 0
    for x in ints:
        g = gcd(g, abs(x))
    if g > 1:
        ints = [x // g for x in ints]
    return ints


def fracs_to_int_exact(fr):
    L = _lcm_fracs(fr)
    return [f.numerator * (L // f.denominator) for f in fr]


def min_ordered_gap_int(vals, p):
    n = len(vals)
    pref = []
    cur = None
    ming = None
    for i in range(n):
        pi = p[i]
        if pi >= 0:
            gap = vals[i] - pref[pi]
            if ming is None or gap < ming:
                ming = gap
        if cur is None or vals[i] > cur:
            cur = vals[i]
        pref.append(cur)
    return ming


def scale_feasible_y(y_frac, p):
    vals = [Fraction(v) for v in y_frac]
    ints = fracs_to_int_exact(vals)
    g = 0
    for x in ints:
        g = gcd(g, abs(x))
    if g > 1:
        ming = min_ordered_gap_int(ints, p)
        if ming is None or ming >= g:
            cand = [x // g for x in ints]
            ming2 = min_ordered_gap_int(cand, p)
            if ming2 is None or ming2 >= 1:
                ints = cand
    return ints


def solve_linear_exact(A_rows, b, num_vars):
    m = len(A_rows)
    if num_vars == 0:
        return [] if all(x == 0 for x in b) else None
    M = [
        [Fraction(int(A_rows[r][c])) for c in range(num_vars)] + [Fraction(int(b[r]))]
        for r in range(m)
    ]
    pivots = []
    row = 0
    for col in range(num_vars):
        piv = None
        for r in range(row, m):
            if M[r][col] != 0:
                piv = r
                break
        if piv is None:
            continue
        if piv != row:
            M[row], M[piv] = M[piv], M[row]
        pv = M[row][col]
        if pv != 1:
            inv = Fraction(1, 1) / pv
            for c in range(col, num_vars + 1):
                M[row][c] *= inv
        for r in range(m):
            if r != row and M[r][col] != 0:
                fac = M[r][col]
                for c in range(col, num_vars + 1):
                    M[r][c] -= fac * M[row][c]
        pivots.append(col)
        row += 1
        if row == m:
            break
    for r in range(row, m):
        if all(M[r][c] == 0 for c in range(num_vars)) and M[r][num_vars] != 0:
            return None
    sol = [Fraction(0) for _ in range(num_vars)]
    for i, col in enumerate(pivots):
        sol[col] = M[i][num_vars]
    return sol


def nullspace_fraction(rows, num_vars):
    mat = []
    for row in rows:
        if any(x != 0 for x in row):
            mat.append([Fraction(int(x)) for x in row])
    if not mat:
        return [
            [Fraction(1) if i == j else Fraction(0) for i in range(num_vars)]
            for j in range(num_vars)
        ]
    m = len(mat)
    pivots = []
    row = 0
    for col in range(num_vars):
        piv = None
        for r in range(row, m):
            if mat[r][col] != 0:
                piv = r
                break
        if piv is None:
            continue
        if piv != row:
            mat[row], mat[piv] = mat[piv], mat[row]
        pv = mat[row][col]
        if pv != 1:
            inv = Fraction(1, 1) / pv
            for c in range(col, num_vars):
                mat[row][c] *= inv
        for r in range(m):
            if r != row and mat[r][col] != 0:
                fac = mat[r][col]
                for c in range(col, num_vars):
                    mat[r][c] -= fac * mat[row][c]
        pivots.append(col)
        row += 1
        if row == m:
            break
    pset = set(pivots)
    free = [c for c in range(num_vars) if c not in pset]
    basis = []
    for f in free:
        v = [Fraction(0) for _ in range(num_vars)]
        v[f] = Fraction(1)
        for i, pc in enumerate(pivots):
            v[pc] = -mat[i][f]
        basis.append(v)
    return basis


MAX_DENS = (
    1,
    2,
    5,
    10,
    100,
    1000,
    10000,
    100000,
    1000000,
    10000000,
    100000000,
    1000000000,
    1000000000000,
)


def rational_int_candidates(vals):
    seen = set()
    for md in MAX_DENS:
        fr = []
        bad = False
        for v in vals:
            fv = float(v)
            if not math.isfinite(fv):
                bad = True
                break
            fr.append(Fraction(fv).limit_denominator(md))
        if bad:
            continue
        ints = primitive_ints_from_fracs(fr)
        if not any(ints):
            continue
        tup = tuple(ints)
        if tup not in seen:
            seen.add(tup)
            yield ints
        neg = tuple(-x for x in ints)
        if neg not in seen:
            seen.add(neg)
            yield [-x for x in ints]


def test_nullspace_candidates(rows, num_vars, predicate):
    basis = nullspace_fraction(rows, num_vars)
    if len(basis) != 1:
        return None
    ints = primitive_ints_from_fracs(basis[0])
    if not any(ints):
        return None
    for cand in (ints, [-x for x in ints]):
        res = predicate(cand)
        if res is not None:
            return res
    return None


class WeightedDSU:
    def __init__(self, n):
        self.parent = list(range(n))
        self.diff = [0] * n

    def find(self, x):
        p = self.parent[x]
        if p != x:
            r, d = self.find(p)
            self.diff[x] += d
            self.parent[x] = r
        return self.parent[x], self.diff[x]

    def add(self, a, b, c):
        ra, oa = self.find(a)
        rb, ob = self.find(b)
        if ra == rb:
            return (oa - ob) == c
        self.parent[ra] = rb
        self.diff[ra] = ob + c - oa
        return True


def compute_p(levels_arr, tol):
    n = len(levels_arr)
    p = [-1] * n
    t = np.float64(tol)
    for i in range(1, n):
        lo = 0
        hi = i
        while lo < hi:
            mid = (lo + hi) // 2
            if levels_arr[i] > levels_arr[mid] + t:
                lo = mid + 1
            else:
                hi = mid
        p[i] = lo - 1
    return p


def is_full_order(p):
    for i in range(1, len(p)):
        if p[i] != i - 1:
            return False
    return True


def make_prefix_witness(alpha, S, T, C):
    m = len(alpha)
    n = len(C[0])
    if sum(alpha[r] * S[r] for r in range(m)) != 0:
        return None
    gs = []
    for k in range(n - 1):
        g = 0
        for r in range(m):
            if alpha[r] and T[r][k]:
                g += alpha[r] * T[r][k]
        if g < 0:
            return None
        gs.append(g)
    if not any(g > 0 for g in gs):
        return None
    pairs = [[k + 1, k, int(gs[k])] for k in range(n - 1) if gs[k] > 0]
    W = [0] * n
    for i, j, w in pairs:
        W[i] += w
        W[j] -= w
    for i in range(n):
        ac = sum(alpha[r] * C[r][i] for r in range(m))
        if W[i] != ac:
            return None
    return {"pairs": pairs, "alpha": [int(x) for x in alpha]}


def make_general_witness(C, p, alpha):
    m = len(C)
    n = len(C[0])
    V = [0] * n
    for r in range(m):
        ar = alpha[r]
        if ar:
            row = C[r]
            for i in range(n):
                if row[i]:
                    V[i] += ar * row[i]
    if sum(V) != 0:
        return None
    sources = []
    sinks = []
    for i, v in enumerate(V):
        if v > 0:
            if p[i] < 0:
                return None
            sources.append((p[i], i, v))
        elif v < 0:
            sinks.append([i, -v])
    if not sources or not sinks:
        return None
    if sum(s[2] for s in sources) != sum(sk[1] for sk in sinks):
        return None
    sources.sort(key=lambda t: (t[0], t[1]))
    ptr = 0
    pairs = []
    ns = len(sinks)
    for pi, i, sup in sources:
        rem = sup
        while rem > 0:
            while ptr < ns and sinks[ptr][1] == 0:
                ptr += 1
            if ptr >= ns:
                return None
            j, dem = sinks[ptr]
            if j > pi:
                return None
            amt = rem if rem < dem else dem
            pairs.append([int(i), int(j), int(amt)])
            rem -= amt
            sinks[ptr][1] -= amt
    while ptr < ns and sinks[ptr][1] == 0:
        ptr += 1
    if ptr < ns:
        return None
    W = [0] * n
    for i, j, w in pairs:
        W[i] += w
        W[j] -= w
    if W != V:
        return None
    return {"pairs": pairs, "alpha": [int(x) for x in alpha]}


def recover_prefix_alpha(alpha_float, S, T, C):
    def pred(a):
        return make_prefix_witness(a, S, T, C)

    for cand in rational_int_candidates(alpha_float):
        w = pred(cand)
        if w is not None:
            return w
    m = len(alpha_float)
    n = len(C[0])
    other = []
    for k in range(n - 1):
        val = 0.0
        row = [0] * m
        for r in range(m):
            row[r] = T[r][k]
            val += float(alpha_float[r]) * float(T[r][k])
        other.append((abs(val), k, row))
    other.sort(key=lambda x: (x[0], x[1]))
    equal_rows = [list(S)]
    for tol in (1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2):
        rows = equal_rows + [row for a, k, row in other if a <= tol]
        w = test_nullspace_candidates(rows, m, pred)
        if w is not None:
            return w
    maxq = min(len(other), m + 8)
    for q in range(0, maxq + 1):
        rows = equal_rows + [other[j][2] for j in range(q)]
        w = test_nullspace_candidates(rows, m, pred)
        if w is not None:
            return w
    return None


def recover_general_witness(C, p, alpha_float):
    def pred(a):
        return make_general_witness(C, p, a)

    for cand in rational_int_candidates(alpha_float):
        w = pred(cand)
        if w is not None:
            return w
    m = len(C)
    n = len(C[0])
    Srow = [sum(C[r][i] for i in range(n)) for r in range(m)]
    C_arr = np.array(C, dtype=np.float64)
    af = np.array(alpha_float, dtype=np.float64)
    Vf = np.dot(af, C_arr)
    col_rows = []
    for i in range(n):
        row = [C[r][i] for r in range(m)]
        col_rows.append((abs(float(Vf[i])), i, row))
    col_rows.sort(key=lambda x: (x[0], x[1]))
    scale = max(1.0, max((abs(float(v)) for v in Vf), default=1.0))
    equal_rows = [Srow]
    for tol in (1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3):
        limit = tol * scale
        rows = equal_rows + [row for a, i, row in col_rows if a <= limit]
        w = test_nullspace_candidates(rows, m, pred)
        if w is not None:
            return w
    maxq = min(n, m + 8)
    for q in range(0, maxq + 1):
        rows = equal_rows + [col_rows[j][2] for j in range(q)]
        w = test_nullspace_candidates(rows, m, pred)
        if w is not None:
            return w
    return None


def prefix_float_coef(x, n):
    y = [0.0] * n
    y[0] = float(x[0])
    for k in range(1, n):
        y[k] = y[k - 1] + float(x[k])
    return y


def recover_prefix_exact(C, A_exact, x_float, n):
    m = len(C)
    tol_pairs = (
        (1e-9, 1e-9),
        (1e-11, 1e-11),
        (1e-8, 1e-8),
        (1e-7, 1e-7),
        (1e-6, 1e-6),
        (1e-5, 1e-5),
    )
    pfull = [-1] + [i - 1 for i in range(1, n)]
    for tol_a, tol_d in tol_pairs:
        B = []
        if abs(float(x_float[0])) > tol_a:
            B.append(0)
        for i in range(1, n):
            if float(x_float[i]) > 1.0 + tol_d:
                B.append(i)
        Bset = set(B)
        b = [0] * m
        for i in range(1, n):
            if i not in Bset:
                for r in range(m):
                    b[r] -= A_exact[r][i]
        if B:
            AA = [[A_exact[r][i] for i in B] for r in range(m)]
            sol = solve_linear_exact(AA, b, len(B))
            if sol is None:
                continue
        else:
            if any(x != 0 for x in b):
                continue
            sol = []
        x = [Fraction(0) for _ in range(n)]
        for i in range(1, n):
            x[i] = Fraction(1)
        for idx, var in enumerate(B):
            x[var] = sol[idx]
        ok = True
        for r in range(m):
            val = Fraction(0)
            for i in range(n):
                if A_exact[r][i]:
                    val += Fraction(A_exact[r][i]) * x[i]
            if val != 0:
                ok = False
                break
        if not ok:
            continue
        for i in range(1, n):
            if x[i] < 1:
                ok = False
                break
        if not ok:
            continue
        y = [Fraction(0) for _ in range(n)]
        y[0] = x[0]
        for i in range(1, n):
            y[i] = y[i - 1] + x[i]
        for r in range(m):
            val = Fraction(0)
            for i in range(n):
                if C[r][i]:
                    val += Fraction(C[r][i]) * y[i]
            if val != 0:
                ok = False
                break
        if not ok:
            continue
        return scale_feasible_y(y, pfull)
    return None


def solve_prefix(C):
    m = len(C)
    n = len(C[0])
    if n == 1:
        return {"feasible": True, "coef": [0]}
    S = [sum(row) for row in C]
    T = [[0] * (n - 1) for _ in range(m)]
    for r in range(m):
        acc = 0
        for k in range(n - 1, 0, -1):
            acc += C[r][k]
            T[r][k - 1] = acc
    A_exact = [[S[r]] + T[r] for r in range(m)]
    A_float = np.array(A_exact, dtype=np.float64)
    cvec = np.zeros(n, dtype=np.float64)
    bounds = [(None, None)] + [(1.0, None)] * (n - 1)
    res = linprog(
        cvec,
        A_eq=A_float,
        b_eq=np.zeros(m, dtype=np.float64),
        bounds=bounds,
        method="highs",
    )
    if res.status == 0:
        x = res.x
        ints = recover_prefix_exact(C, A_exact, x, n)
        if ints is not None:
            return {"feasible": True, "coef": ints}
        y = prefix_float_coef(x, n)
        return {"feasible": True, "coef": y}
    if res.status != 2:
        raise RuntimeError("prefix linprog status %s: %s" % (res.status, res.message))
    T_float = np.array(T, dtype=np.float64)
    A_ub = -T_float.T
    b_ub = np.zeros(n - 1, dtype=np.float64)
    eq_rows = []
    eq_b = []
    if any(s != 0 for s in S):
        eq_rows.append(S)
        eq_b.append(0.0)
    sumT = [sum(T[r][k] for k in range(n - 1)) for r in range(m)]
    eq_rows.append(sumT)
    eq_b.append(1.0)
    res_c = linprog(
        np.zeros(m, dtype=np.float64),
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=np.array(eq_rows, dtype=np.float64),
        b_eq=np.array(eq_b, dtype=np.float64),
        bounds=[(None, None)] * m,
        method="highs",
    )
    if res_c.status != 0:
        raise RuntimeError(
            "prefix certificate LP status %s: %s" % (res_c.status, res_c.message)
        )
    wit = recover_prefix_alpha(res_c.x, S, T, C)
    if wit is None:
        raise RuntimeError("failed to integerize prefix infeasibility certificate")
    return {"feasible": False, "witness": wit}


def recover_compact_exact(C, p, x, n, m):
    edges = []
    for k in range(1, n):
        sl = float(x[n + k] - x[n + k - 1])
        edges.append((abs(sl), n + k, n + k - 1, 0))
    for k in range(n):
        sl = float(x[n + k] - x[k])
        edges.append((abs(sl), n + k, k, 0))
    for i in range(n):
        pi = p[i]
        if pi >= 0:
            sl = float(x[i] - x[n + pi] - 1.0)
            edges.append((abs(sl), i, n + pi, 1))
    for tol in (1e-10, 1e-9, 1e-11, 1e-8, 1e-7, 1e-6, 1e-5):
        active = [e for e in edges if e[0] <= tol]
        active.sort(key=lambda e: e[0])
        dsu = WeightedDSU(2 * n)
        for sl, a, b, c in active:
            dsu.add(a, b, c)
        roots = {}
        comp = [0] * (2 * n)
        off = [0] * (2 * n)
        for v in range(2 * n):
            r, d = dsu.find(v)
            if r not in roots:
                roots[r] = len(roots)
            comp[v] = roots[r]
            off[v] = d
        K = len(roots)
        A_rows = [[0] * K for _ in range(m)]
        rhs = [0] * m
        for r in range(m):
            for i in range(n):
                val = C[r][i]
                if val:
                    A_rows[r][comp[i]] += val
                    rhs[r] -= val * off[i]
        t = solve_linear_exact(A_rows, rhs, K)
        if t is None:
            continue
        y = [t[comp[i]] + Fraction(off[i]) for i in range(n)]
        ok = True
        for r in range(m):
            val = Fraction(0)
            for i in range(n):
                if C[r][i]:
                    val += Fraction(C[r][i]) * y[i]
            if val != 0:
                ok = False
                break
        if not ok:
            continue
        pref = []
        cur = None
        for i in range(n):
            pi = p[i]
            if pi >= 0:
                if y[i] - pref[pi] < 1:
                    ok = False
                    break
            if cur is None or y[i] > cur:
                cur = y[i]
            pref.append(cur)
        if not ok:
            continue
        return scale_feasible_y(y, p)
    return None


def build_general_primal_lp(C, p):
    m = len(C)
    n = len(C[0])
    rows = []
    cols = []
    data = []
    b = []
    ridx = 0
    for k in range(1, n):
        rows.extend((ridx, ridx))
        cols.extend((n + k - 1, n + k))
        data.extend((1.0, -1.0))
        b.append(0.0)
        ridx += 1
    for k in range(n):
        rows.extend((ridx, ridx))
        cols.extend((k, n + k))
        data.extend((1.0, -1.0))
        b.append(0.0)
        ridx += 1
    for i in range(n):
        pi = p[i]
        if pi >= 0:
            rows.extend((ridx, ridx))
            cols.extend((n + pi, i))
            data.extend((1.0, -1.0))
            b.append(-1.0)
            ridx += 1
    A_ub = csr_matrix((data, (rows, cols)), shape=(ridx, 2 * n), dtype=np.float64)
    b_ub = np.array(b, dtype=np.float64)
    A_eq = np.zeros((m, 2 * n), dtype=np.float64)
    A_eq[:, :n] = np.array(C, dtype=np.float64)
    b_eq = np.zeros(m, dtype=np.float64)
    return A_ub, b_ub, A_eq, b_eq


def solve_general_dual_cert(C, p):
    m = len(C)
    n = len(C[0])
    base_alpha = 3 * n - 1
    var_count = base_alpha + m
    rr = []
    cc = []
    dd = []

    def add(r, c, v):
        if v:
            rr.append(r)
            cc.append(c)
            dd.append(float(v))

    pg = [[] for _ in range(n)]
    for i in range(n):
        if p[i] >= 0:
            pg[p[i]].append(i)
    for k in range(n):
        add(k, k, 1)
        for i in pg[k]:
            add(k, n + i, -1)
        if k >= 1:
            add(k, 2 * n + (k - 1), 1)
        if k <= n - 2:
            add(k, 2 * n + k, -1)
    for i in range(n):
        add(n + i, n + i, 1)
        add(n + i, i, -1)
        for r in range(m):
            val = C[r][i]
            if val:
                add(n + i, base_alpha + r, -val)
    for i in range(n):
        add(2 * n, n + i, 1)
    A_eq = csr_matrix((dd, (rr, cc)), shape=(2 * n + 1, var_count), dtype=np.float64)
    b_eq = np.zeros(2 * n + 1, dtype=np.float64)
    b_eq[-1] = 1.0
    bounds = [(0.0, None)] * n
    for i in range(n):
        bounds.append((0.0, None) if p[i] >= 0 else (0.0, 0.0))
    bounds.extend([(0.0, None)] * (n - 1))
    bounds.extend([(None, None)] * m)
    res = linprog(
        np.zeros(var_count, dtype=np.float64),
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=bounds,
        method="highs",
    )
    if res.status != 0:
        raise RuntimeError(
            "general certificate LP status %s: %s" % (res.status, res.message)
        )
    alpha_float = res.x[base_alpha : base_alpha + m]
    wit = recover_general_witness(C, p, alpha_float)
    if wit is None:
        raise RuntimeError("failed to integerize general infeasibility certificate")
    return wit


def solve_general(C, p):
    n = len(C[0])
    if all(pi < 0 for pi in p):
        return {"feasible": True, "coef": [0] * n}
    A_ub, b_ub, A_eq, b_eq = build_general_primal_lp(C, p)
    res = linprog(
        np.zeros(2 * n, dtype=np.float64),
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=[(None, None)] * (2 * n),
        method="highs",
    )
    if res.status == 0:
        x = res.x
        ints = recover_compact_exact(C, p, x, n, len(C))
        if ints is not None:
            return {"feasible": True, "coef": ints}
        y = [float(v) for v in x[:n]]
        return {"feasible": True, "coef": y}
    if res.status != 2:
        raise RuntimeError("general linprog status %s: %s" % (res.status, res.message))
    wit = solve_general_dual_cert(C, p)
    return {"feasible": False, "witness": wit}


def count_near_pairs_sorted(arr):
    N = len(arr)
    total = 0
    for i in range(N):
        v = arr[i]
        eq_end = bisect_right(arr, v)
        if eq_end >= N:
            continue
        lo = eq_end
        hi = N
        while lo < hi:
            mid = (lo + hi) // 2
            if arr[mid] - v <= EPS:
                lo = mid + 1
            else:
                hi = mid
        total += lo - eq_end
    return total


def compute_stats(all_vals, levels, sorted_all):
    N = len(all_vals)
    n = len(levels)
    counts = {}
    for v in all_vals:
        counts[v] = counts.get(v, 0) + 1
    tie_pairs = 0
    for cnt in counts.values():
        tie_pairs += cnt * (cnt - 1) // 2
    true_ties = N - n
    near_cell_pairs = count_near_pairs_sorted(levels)
    near_score_pairs = count_near_pairs_sorted(sorted_all)
    return {
        "true_ties": true_ties,
        "tie_pairs": tie_pairs,
        "near_pairs": near_score_pairs,
        "near_cell_pairs": near_cell_pairs,
    }


def parse_marker(marker):
    parts = marker.split(":")
    if len(parts) != 4:
        raise ValueError("invalid marker: %r" % (marker,))
    model = parts[0]
    w = int(parts[1])
    q = int(parts[2])
    kind = parts[3]
    if model not in MODELS or kind not in KINDS or w not in (0, 1) or not (0 <= q <= 8):
        raise ValueError("invalid marker fields: %r" % (marker,))
    return model, w, q, kind


def extract_score_items(obs):
    scores_obj = obs["scores"] if isinstance(obs, dict) and "scores" in obs else obs
    items = []
    if isinstance(scores_obj, dict):
        for name, vals in scores_obj.items():
            items.append((str(name), vals))
    elif isinstance(scores_obj, list):
        for ent in scores_obj:
            if isinstance(ent, dict):
                name = ent.get("name")
                if name is None:
                    name = ent.get("marker")
                if name is None:
                    name = ent.get("label")
                if name is None:
                    name = ent.get("id")
                vals = ent.get("scores")
                if vals is None:
                    vals = ent.get("values")
                if vals is None:
                    vals = ent.get("value")
                if name is None or vals is None:
                    raise ValueError("cannot parse score entry")
                items.append((str(name), vals))
            elif isinstance(ent, (list, tuple)) and len(ent) == 2 and isinstance(ent[0], str):
                items.append((ent[0], ent[1]))
            else:
                raise ValueError("cannot parse score entry")
    else:
        raise ValueError("scores field has unsupported type")
    data = {}
    for marker, vals in items:
        model, w, q, kind = parse_marker(marker)
        if not isinstance(vals, (list, tuple)) or len(vals) != 55:
            raise ValueError("marker %r does not have 55 scores" % (marker,))
        arr = []
        for x in vals:
            if isinstance(x, bool):
                raise ValueError("non-numeric score in %r" % (marker,))
            fx = float(x)
            if not math.isfinite(fx):
                raise ValueError("non-finite score in %r" % (marker,))
            arr.append(fx)
        key = (model, kind, w, q)
        if key in data:
            raise ValueError("duplicate marker key %r" % (key,))
        data[key] = (marker, arr)
    return data


def parse_contrast(obj):
    if not isinstance(obj, list) or len(obj) != 55:
        raise ValueError("contrast must be a list of length 55")
    c = []
    for v in obj:
        if isinstance(v, bool) or not isinstance(v, int):
            raise ValueError("contrast must contain integers")
        c.append(v)
    return c


def make_group(data, c, model, kind, wmode):
    if wmode == "0":
        ws = (0,)
    elif wmode == "1":
        ws = (1,)
    else:
        ws = (0, 1)
    names = []
    arrs = []
    for w in ws:
        for q in range(9):
            key = (model, kind, w, q)
            if key not in data:
                raise KeyError("missing marker %s:%d:%d:%s" % (model, w, q, kind))
            marker, arr = data[key]
            names.append(marker)
            arrs.append(arr)
    all_vals = []
    for arr in arrs:
        all_vals.extend(arr)
    sorted_all = sorted(all_vals)
    levels = []
    for v in sorted_all:
        if not levels or v != levels[-1]:
            levels.append(v)
    n = len(levels)
    level_index = {v: i for i, v in enumerate(levels)}
    C = []
    for arr in arrs:
        row = [0] * n
        for k in range(55):
            ck = c[k]
            if ck:
                idx = level_index[arr[k]]
                row[idx] += ck
        C.append(row)
    stats = compute_stats(all_vals, levels, sorted_all)
    return names, levels, C, stats


def encode_coef(vals):
    if not vals:
        return []
    all_int = True
    for v in vals:
        if isinstance(v, bool) or not isinstance(v, int):
            all_int = False
            break
    if all_int:
        maxabs = max(abs(v) for v in vals)
        if maxabs > (1 << 53) - 1:
            return [str(v) for v in vals]
        return [int(v) for v in vals]
    return [float(v) for v in vals]


def normalize_result(res):
    if res.get("feasible") is True:
        return {"feasible": True, "coef": encode_coef(res["coef"])}
    if res.get("feasible") is False:
        return {"feasible": False, "witness": res["witness"]}
    return {"feasible": None, "error": res.get("error", "unknown error")}


def write_line(fout, model, kind, wmode, rule, names, levels, stats, res):
    obj = {
        "model": model,
        "kind": kind,
        "w": wmode,
        "rule": rule,
        "names": names,
        "levels": levels,
        "true_ties": stats.get("true_ties"),
        "tie_pairs": stats.get("tie_pairs"),
        "near_pairs": stats.get("near_pairs"),
        "near_cell_pairs": stats.get("near_cell_pairs"),
    }
    norm = normalize_result(res)
    obj["feasible"] = norm["feasible"]
    if norm["feasible"] is True:
        obj["coef"] = norm["coef"]
    elif norm["feasible"] is False:
        obj["witness"] = norm["witness"]
    else:
        obj["error"] = norm["error"]
    fout.write(json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")))
    fout.write("\n")
    fout.flush()


def empty_stats():
    return {
        "true_ties": None,
        "tie_pairs": None,
        "near_pairs": None,
        "near_cell_pairs": None,
    }


def main():
    with open("common.jsonl", "x", encoding="utf-8", newline="\n") as fout:
        try:
            with open("obs.json", "r", encoding="utf-8") as f:
                obs = json.load(f)
            with open("contrast.json", "r", encoding="utf-8") as f:
                contrast_raw = json.load(f)
            c = parse_contrast(contrast_raw)
            data = extract_score_items(obs)
        except Exception as exc:
            msg = error_text(exc)
            st = empty_stats()
            for model in MODELS:
                for kind in KINDS:
                    for wmode in WMODES:
                        for rule in ("strict", "tol"):
                            write_line(
                                fout,
                                model,
                                kind,
                                wmode,
                                rule,
                                [],
                                [],
                                st,
                                {"feasible": None, "error": msg},
                            )
            return

        for model in MODELS:
            for kind in KINDS:
                for wmode in WMODES:
                    base_names = []
                    base_levels = []
                    stats = empty_stats()
                    try:
                        check_memory()
                        base_names, base_levels, C, stats = make_group(
                            data, c, model, kind, wmode
                        )
                    except Exception as exc:
                        msg = error_text(exc)
                        for rule in ("strict", "tol"):
                            write_line(
                                fout,
                                model,
                                kind,
                                wmode,
                                rule,
                                base_names,
                                base_levels,
                                stats,
                                {"feasible": None, "error": msg},
                            )
                        continue

                    n = len(base_levels)
                    res_strict = None
                    try:
                        check_memory()
                        res_strict = solve_prefix(C)
                    except Exception as exc:
                        res_strict = {"feasible": None, "error": error_text(exc)}
                    write_line(
                        fout,
                        model,
                        kind,
                        wmode,
                        "strict",
                        base_names,
                        base_levels,
                        stats,
                        res_strict,
                    )

                    levels_arr = np.array(base_levels, dtype=np.float64)
                    p_tol = compute_p(levels_arr, EPS)
                    if is_full_order(p_tol):
                        res_tol = res_strict
                    else:
                        try:
                            check_memory()
                            res_tol = solve_general(C, p_tol)
                        except Exception as exc:
                            res_tol = {"feasible": None, "error": error_text(exc)}
                    write_line(
                        fout,
                        model,
                        kind,
                        wmode,
                        "tol",
                        base_names,
                        base_levels,
                        stats,
                        res_tol,
                    )


if __name__ == "__main__":
    main()
