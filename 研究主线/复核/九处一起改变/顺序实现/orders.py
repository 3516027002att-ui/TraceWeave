import os

# Force single-threaded numerical libraries before importing them.
for _env_name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
    "GOTO_NUM_THREADS",
    "HIGHS_NUM_THREADS",
):
    os.environ[_env_name] = "1"
for _env_name in ("MKL_DYNAMIC", "OMP_DYNAMIC"):
    os.environ[_env_name] = "FALSE"

import sys
import json
import math
import gc
import psutil
import numpy as np
from scipy.optimize import linprog
import sympy

try:
    from sympy.core.cache import clear_cache as _sympy_clear_cache
except Exception:
    def _sympy_clear_cache():
        return None

N_ROWS = 55
N_Z = 9
ORDER_EPS = 1e-8
PREF_EPS = 1e-8
MIB = 1024 * 1024
WORKING_SET_LIMIT = 580 * MIB
AVAILABLE_STOP = 1700 * MIB


class ResourceStop(Exception):
    pass


class ResourceMonitor:
    def __init__(self):
        self.proc = psutil.Process()
        self.max_ws = 0
        self.min_avail = None

    def _working_set(self):
        mi = self.proc.memory_info()
        vals = []
        if hasattr(mi, "wset"):
            vals.append(int(mi.wset))
        if hasattr(mi, "rss"):
            vals.append(int(mi.rss))
        if not vals:
            raise RuntimeError("psutil memory_info has no working-set field")
        return max(vals)

    def check(self):
        avail = int(psutil.virtual_memory().available)
        ws = self._working_set()
        if ws > self.max_ws:
            self.max_ws = ws
        if self.min_avail is None or avail < self.min_avail:
            self.min_avail = avail
        if avail < AVAILABLE_STOP:
            raise ResourceStop(
                f"available physical memory {avail / MIB:.1f} MiB < "
                f"{AVAILABLE_STOP // MIB} MiB"
            )
        if ws > WORKING_SET_LIMIT:
            raise ResourceStop(
                f"working set {ws / MIB:.1f} MiB > {WORKING_SET_LIMIT // MIB} MiB"
            )

    def peak_working_set(self):
        peak = self.max_ws
        try:
            mi = self.proc.memory_info()
            if hasattr(mi, "peak_wset"):
                peak = max(peak, int(mi.peak_wset))
        except Exception:
            pass
        return peak


def build_design_matrices(z):
    n = z.shape[0]
    cols1 = [np.ones(n, dtype=np.int64)]
    for i in range(N_Z):
        cols1.append(z[:, i].copy())
    for i in range(N_Z):
        zi = z[:, i]
        cols1.append(zi * zi)
    D1 = np.column_stack(cols1)

    cols2 = [D1[:, j].copy() for j in range(D1.shape[1])]
    for i in range(N_Z):
        zi = z[:, i]
        zi2 = zi * zi
        for j in range(i + 1, N_Z):
            zj = z[:, j]
            zj2 = zj * zj
            cols2.append(zi * zj)
            cols2.append(zi2 * zj)
            cols2.append(zi * zj2)
            cols2.append(zi2 * zj2)
    D2 = np.column_stack(cols2)

    cols3 = [D2[:, j].copy() for j in range(D2.shape[1])]
    for i in range(N_Z):
        for j in range(i + 1, N_Z):
            for k in range(j + 1, N_Z):
                cols3.append(z[:, i] * z[:, j] * z[:, k])
    D3 = np.column_stack(cols3)
    return D1, D2, D3


def rref_full_rank_matrix(D):
    data = [[int(x) for x in row] for row in D.tolist()]
    mat = sympy.Matrix(data)
    _, pivots = mat.rref()
    pivot_list = [int(p) for p in pivots]
    M = np.array(D[:, pivot_list], dtype=np.int64, copy=True)
    if M.shape[0] != D.shape[0] or M.shape[1] != len(pivot_list):
        raise ValueError("failed to form pivot-column matrix")
    return M, pivot_list


def prepare_degree(degree, D, M_int, pivot_list):
    Mf = M_int.astype(np.float64)
    n, r = Mf.shape
    if r > 0:
        Q, _ = np.linalg.qr(Mf, mode="reduced")
    else:
        Q = np.zeros((n, 0), dtype=np.float64)
    ones = np.ones((n, 1), dtype=np.float64)
    fit_A_ub = np.vstack([
        np.hstack([Mf, -ones]),
        np.hstack([-Mf, -ones]),
    ])
    fit_c = np.zeros(r + 1, dtype=np.float64)
    fit_c[r] = 1.0
    return {
        "degree": int(degree),
        "D": D,
        "M_int": M_int,
        "cols": pivot_list,
        "Mf": Mf,
        "Q": Q,
        "fit_A_ub": fit_A_ub,
        "fit_c": fit_c,
        "n": n,
        "r": r,
    }


def _finalize_dual(d, pre, v, err):
    Mf = pre["Mf"]
    Q = pre["Q"]
    n = pre["n"]
    r = pre["r"]

    # If M has full row rank, only the zero dual vector is orthogonal to M.
    if r == n:
        return np.zeros(n, dtype=np.float64)

    if d is None:
        return None
    try:
        d = np.asarray(d, dtype=np.float64).reshape(-1)
    except Exception:
        return None
    if d.shape != (n,) or not np.all(np.isfinite(d)):
        return None

    # Project onto null(M.T).
    if r > 0:
        d = d - Q @ (Q.T @ d)
        d = d - Q @ (Q.T @ d)
    if not np.all(np.isfinite(d)):
        return None

    l1 = float(np.sum(np.abs(d)))
    if l1 > 1e-15:
        d = d / l1
        l1b = float(np.sum(np.abs(d)))
        for _ in range(3):
            if l1b <= 1.0:
                break
            d = d / l1b
            l1b = float(np.sum(np.abs(d)))
        if l1b > 1.0:
            d = d * (1.0 - 2e-15)
    else:
        d = np.zeros(n, dtype=np.float64)

    if float(np.sum(np.abs(d))) > 1.0:
        d = d * (1.0 - 2e-15)

    # Ensure dual@v is a lower bound, not slightly above the primal value.
    gap = float(d @ v)
    if not math.isfinite(gap):
        return None
    if gap > err:
        if err > 0.0 and gap > 0.0:
            d = d * ((err / gap) * (1.0 - 1e-12))
        else:
            d = np.zeros(n, dtype=np.float64)
        l1 = float(np.sum(np.abs(d)))
        if l1 > 1.0:
            d = d / l1

    stat = float(np.max(np.abs(Mf.T @ d))) if Mf.size else 0.0
    gap = float(d @ v)
    if not (math.isfinite(stat) and math.isfinite(gap)):
        return None

    if gap > err:
        if err > 0.0 and gap > 0.0:
            d = d * ((err / gap) * (1.0 - 1e-12))
        else:
            d = np.zeros(n, dtype=np.float64)
        stat = float(np.max(np.abs(Mf.T @ d))) if Mf.size else 0.0
        gap = float(d @ v)

    tol_err = 1e-5 * max(1.0, abs(err))
    if stat > 1e-7:
        return None
    if gap > err + 1e-9 * max(1.0, abs(err)):
        return None
    if gap < err - tol_err:
        return None
    if not np.all(np.isfinite(d)):
        return None
    if float(np.sum(np.abs(d))) > 1.0:
        return None
    return d


def _dual_linprog(Mf, v):
    n, r = Mf.shape
    c_obj = np.concatenate([-v, v])
    A_eq = np.hstack([Mf.T, -Mf.T])
    b_eq = np.zeros(r, dtype=np.float64)
    A_ub = np.ones((1, 2 * n), dtype=np.float64)
    b_ub = np.array([1.0], dtype=np.float64)
    bounds = [(0.0, None)] * (2 * n)
    res = linprog(
        c_obj,
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=bounds,
        method="highs",
    )
    if not (getattr(res, "success", False) and getattr(res, "status", None) == 0):
        return None
    x_raw = getattr(res, "x", None)
    if x_raw is None:
        return None
    x = np.asarray(x_raw, dtype=np.float64)
    if x.shape != (2 * n,) or not np.all(np.isfinite(x)):
        return None
    return x[:n] - x[n:]


def fit_chebyshev(pre, v):
    n = pre["n"]
    r = pre["r"]
    Mf = pre["Mf"]
    b_ub = np.concatenate([v, -v])
    bounds = [(None, None)] * r + [(0.0, None)]
    res = linprog(
        pre["fit_c"],
        A_ub=pre["fit_A_ub"],
        b_ub=b_ub,
        bounds=bounds,
        method="highs",
    )
    if not (getattr(res, "success", False) and getattr(res, "status", None) == 0):
        return {
            "error": f"fit linprog failed: status={getattr(res, 'status', None)} "
                     f"{getattr(res, 'message', '')}"
        }
    x_raw = getattr(res, "x", None)
    if x_raw is None:
        return {"error": "fit linprog returned no x"}
    x = np.asarray(x_raw, dtype=np.float64)
    if x.shape != (r + 1,) or not np.all(np.isfinite(x)):
        return {"error": "fit linprog returned invalid x"}
    c = x[:r].copy()
    residual = Mf @ c - v
    try:
        err = float(np.max(np.abs(residual))) if n > 0 else 0.0
    except Exception as e:
        return {"error": f"fit residual calculation failed: {type(e).__name__}: {e}"}
    if not math.isfinite(err) or err < 0.0:
        return {"error": "fit residual is not finite"}

    dual = None
    try:
        ineq = getattr(res, "ineqlin", None)
        marg = None if ineq is None else getattr(ineq, "marginals", None)
        if marg is not None:
            marg = np.asarray(marg, dtype=np.float64)
            if marg.shape == (2 * n,) and np.all(np.isfinite(marg)):
                base = marg[:n] - marg[n:]
                for cand in (base, -base):
                    dd = _finalize_dual(cand, pre, v, err)
                    if dd is not None:
                        if dual is None or abs(float(dd @ v) - err) < abs(float(dual @ v) - err):
                            dual = dd
    except Exception:
        dual = None

    if dual is None:
        try:
            d0 = _dual_linprog(Mf, v)
            dual = _finalize_dual(d0, pre, v, err)
        except Exception:
            dual = None

    if dual is None:
        return {"error": "dual certificate generation failed"}

    return {
        "c": [float(xi) for xi in c],
        "err": float(err),
        "dual": [float(xi) for xi in dual],
    }


def build_constraints(M_int, v, family):
    n, r = M_int.shape
    rows = []
    labels = []
    if family == "order":
        for i in range(n):
            vi = float(v[i])
            Mi = M_int[i]
            for j in range(n):
                if vi > float(v[j]) + ORDER_EPS:
                    rows.append(Mi - M_int[j])
                    labels.append((i, j))
    elif family == "preference":
        for i in range(n):
            vi = float(v[i])
            if vi > PREF_EPS:
                rows.append(M_int[i].copy())
                labels.append((i, -1))
            elif vi < -PREF_EPS:
                rows.append(-M_int[i])
                labels.append((-1, i))
    else:
        raise ValueError(f"unknown constraint family: {family}")

    if rows:
        A_int = np.vstack(rows).astype(np.int64, copy=False)
    else:
        A_int = np.zeros((0, r), dtype=np.int64)
    return A_int, labels


def verify_witness(A_int, weights, labels, M_int, D_int):
    if not weights:
        return False
    m = A_int.shape[0]
    for idx, wt in weights:
        if int(wt) <= 0 or idx < 0 or idx >= m:
            return False

    r = A_int.shape[1]
    for j in range(r):
        total = 0
        for idx, wt in weights:
            total += int(wt) * int(A_int[idx, j])
        if total != 0:
            return False

    # Verify directly from row differences of the pivot matrix and the full design matrix.
    for mat in (M_int, D_int):
        K = mat.shape[1]
        for col in range(K):
            total = 0
            for idx, wt in weights:
                a, b = labels[idx]
                va = int(mat[a, col]) if a >= 0 else 0
                vb = int(mat[b, col]) if b >= 0 else 0
                total += int(wt) * (va - vb)
            if total != 0:
                return False
    return True


def _lcm(a, b):
    return a // math.gcd(a, b) * b


def positive_witness_on_support(A_int, support, r):
    k = len(support)
    if k == 0:
        return None
    if k == 1:
        idx = support[0]
        if all(int(A_int[idx, j]) == 0 for j in range(r)):
            return [(int(idx), 1)]
        return None

    data = [[int(A_int[idx, j]) for idx in support] for j in range(r)]
    mat = sympy.Matrix(data)
    ns = mat.nullspace()
    if not ns:
        return None

    def convert(qvec):
        vals = []
        for x in qvec:
            try:
                q = sympy.sympify(x)
                if isinstance(q, sympy.Float):
                    q = sympy.Rational(q)
                vals.append(q)
            except Exception:
                return None
        if len(vals) != k:
            return None
        if not any(q != 0 for q in vals):
            return None
        if all(q >= 0 for q in vals) and any(q > 0 for q in vals):
            pairs = [(i, vals[i]) for i in range(k) if vals[i] > 0]
        elif all(q <= 0 for q in vals) and any(q < 0 for q in vals):
            pairs = [(i, -vals[i]) for i in range(k) if vals[i] < 0]
        else:
            return None
        if not pairs:
            return None

        den_lcm = 1
        for _, q in pairs:
            _, den = q.as_numer_denom()
            den_i = int(den)
            if den_i <= 0:
                return None
            den_lcm = _lcm(den_lcm, den_i)

        ints = []
        for _, q in pairs:
            num, den = q.as_numer_denom()
            den_i = int(den)
            val = int(num) * (den_lcm // den_i)
            if val <= 0:
                return None
            ints.append(val)

        g = 0
        for val in ints:
            g = math.gcd(g, val)
        if g <= 0:
            return None

        out = []
        for (local_idx, _), val in zip(pairs, ints):
            w = val // g
            if w <= 0:
                return None
            out.append((int(support[local_idx]), int(w)))
        return out

    for vec in ns:
        out = convert([vec[i] for i in range(k)])
        if out is not None:
            return out

    if len(ns) == 1:
        return None

    # Rare fallback when the support contains redundant rows.
    try:
        d = len(ns)
        N = np.array(
            [[float(ns[j][i]) for j in range(d)] for i in range(k)],
            dtype=np.float64,
        )
        if not np.all(np.isfinite(N)):
            return None
        res = linprog(
            np.zeros(d, dtype=np.float64),
            A_ub=-N,
            b_ub=-np.ones(k, dtype=np.float64),
            bounds=[(None, None)] * d,
            method="highs",
        )
        if getattr(res, "success", False) and getattr(res, "status", None) == 0:
            x_raw = getattr(res, "x", None)
            if x_raw is not None:
                x = np.asarray(x_raw, dtype=np.float64)
                if x.shape == (d,) and np.all(np.isfinite(x)):
                    alpha = [sympy.Rational(float(t)) for t in x]
                    qvec = [
                        sum((ns[j][i] * alpha[j] for j in range(d)), sympy.Integer(0))
                        for i in range(k)
                    ]
                    out = convert(qvec)
                    if out is not None:
                        return out
    except Exception:
        pass
    return None


def find_witness(A_int, labels, M_int, D_int, r):
    m = A_int.shape[0]
    try:
        A_eq = np.vstack([
            A_int.T.astype(np.float64),
            np.ones((1, m), dtype=np.float64),
        ])
        b_eq = np.zeros(r + 1, dtype=np.float64)
        b_eq[r] = 1.0
        res = linprog(
            np.zeros(m, dtype=np.float64),
            A_eq=A_eq,
            b_eq=b_eq,
            bounds=[(0.0, None)] * m,
            method="highs-ds",
        )
    except Exception as e:
        return None, f"witness LP exception: {type(e).__name__}: {e}"

    if not (getattr(res, "success", False) and getattr(res, "status", None) == 0):
        return (
            None,
            f"witness LP failed: status={getattr(res, 'status', None)} "
            f"{getattr(res, 'message', '')}",
        )
    x_raw = getattr(res, "x", None)
    if x_raw is None:
        return None, "witness LP returned no weights"
    w = np.asarray(x_raw, dtype=np.float64)
    if w.shape != (m,) or not np.all(np.isfinite(w)):
        return None, "witness LP returned invalid weights"
    wpos = np.maximum(w, 0.0)

    candidates = []
    seen = set()

    def add_support(indices):
        idxs = tuple(sorted({int(i) for i in indices if 0 <= int(i) < m}))
        if idxs and idxs not in seen:
            seen.add(idxs)
            candidates.append(list(idxs))

    for th in (1e-9, 1e-10, 1e-8, 1e-11, 1e-12, 1e-7):
        add_support([i for i in range(m) if wpos[i] > th])

    pos_idx = [i for i in range(m) if wpos[i] > 1e-14]
    if pos_idx:
        order = sorted(pos_idx, key=lambda i: (-float(wpos[i]), i))
        add_support(order[:min(len(order), r + 1)])
        total = float(sum(wpos[i] for i in pos_idx))
        target = total - 1e-8 * max(1.0, abs(total))
        cum = 0.0
        chosen = []
        for i in order:
            chosen.append(i)
            cum += float(wpos[i])
            if cum >= target:
                break
        add_support(chosen)
        add_support(pos_idx)

    last_problem = None
    cap = max(r + 100, 5)
    for support in candidates:
        if len(support) > cap:
            continue
        out = positive_witness_on_support(A_int, support, r)
        if out is None:
            last_problem = "support nullspace has no positive vector"
            continue
        if verify_witness(A_int, out, labels, M_int, D_int):
            triples = [
                [int(labels[idx][0]), int(labels[idx][1]), int(wt)]
                for idx, wt in sorted(out, key=lambda p: p[0])
            ]
            return triples, None
        last_problem = "exact weighted-sum verification failed"

    msg = "could not construct exact integer witness"
    if last_problem:
        msg += f": {last_problem}"
    return None, msg


def check_feasibility(pre, v, family):
    M_int = pre["M_int"]
    D_int = pre["D"]
    n = pre["n"]
    r = pre["r"]
    A_int, labels = build_constraints(M_int, v, family)
    m = A_int.shape[0]
    if m == 0:
        return {
            "feasible": True,
            "coef": [0.0] * r,
            "min_margin": None,
        }

    # A zero row with right-hand side 1 is an immediate exact certificate.
    for idx in range(m):
        if not np.any(A_int[idx]):
            lbl = labels[idx]
            weights = [(idx, 1)]
            if verify_witness(A_int, weights, labels, M_int, D_int):
                return {
                    "feasible": False,
                    "witness": [[int(lbl[0]), int(lbl[1]), 1]],
                }

    A_float = A_int.astype(np.float64, copy=False)

    # When M has full row rank, the coefficient vector can be obtained directly.
    if r == n:
        try:
            if family == "order":
                ordered = sorted(range(n), key=lambda i: (float(v[i]), i))
                y = np.empty(n, dtype=np.float64)
                for rank, i in enumerate(ordered):
                    y[i] = float(rank)
            else:
                y = np.zeros(n, dtype=np.float64)
                for i in range(n):
                    vi = float(v[i])
                    if vi > PREF_EPS:
                        y[i] = 1.0
                    elif vi < -PREF_EPS:
                        y[i] = -1.0
            c = np.linalg.solve(pre["Mf"], y)
            if np.all(np.isfinite(c)):
                margins = A_float @ c
                mm = float(np.min(margins))
                if math.isfinite(mm) and mm > 0.0:
                    factor = (1.0 + 1e-7) / mm
                    c2 = c * factor
                    margins2 = A_float @ c2
                    mm2 = float(np.min(margins2))
                    if (
                        math.isfinite(mm2)
                        and mm2 > 0.0
                        and np.all(np.isfinite(c2))
                    ):
                        return {
                            "feasible": True,
                            "coef": [float(x) for x in c2],
                            "min_margin": float(mm2),
                        }
        except Exception:
            pass

    res = linprog(
        np.zeros(r, dtype=np.float64),
        A_ub=-A_float,
        b_ub=-np.ones(m, dtype=np.float64),
        bounds=[(None, None)] * r,
        method="highs",
    )

    if getattr(res, "success", False) and getattr(res, "status", None) == 0:
        x_raw = getattr(res, "x", None)
        if x_raw is None:
            return {"feasible": None, "error": "feasibility LP returned no x"}
        c = np.asarray(x_raw, dtype=np.float64)
        if c.shape != (r,) or not np.all(np.isfinite(c)):
            return {"feasible": None, "error": "feasibility LP returned invalid x"}
        margins = A_float @ c
        mm = float(np.min(margins))
        if not math.isfinite(mm) or mm <= 0.0:
            return {
                "feasible": None,
                "error": f"feasibility LP solution has non-positive minimum margin {mm!r}",
            }
        factor = (1.0 + 1e-7) / mm
        c2 = c * factor
        margins2 = A_float @ c2
        mm2 = float(np.min(margins2))
        if not math.isfinite(mm2) or mm2 <= 0.0 or not np.all(np.isfinite(c2)):
            return {"feasible": None, "error": "feasibility LP scaling failed"}
        return {
            "feasible": True,
            "coef": [float(x) for x in c2],
            "min_margin": float(mm2),
        }

    if getattr(res, "status", None) == 2:
        witness, werr = find_witness(A_int, labels, M_int, D_int, r)
        if witness is not None:
            return {"feasible": False, "witness": witness}
        return {
            "feasible": None,
            "error": werr or "infeasible without verifiable witness",
        }

    return {
        "feasible": None,
        "error": f"feasibility LP failed: status={getattr(res, 'status', None)} "
                 f"{getattr(res, 'message', '')}",
    }


def parse_z(raw):
    if not isinstance(raw, list) or len(raw) != N_ROWS:
        raise ValueError(f"z must contain {N_ROWS} rows")
    rows = []
    for row in raw:
        if not isinstance(row, list) or len(row) != N_Z:
            raise ValueError(f"each z row must contain {N_Z} entries")
        out = []
        for x in row:
            if isinstance(x, bool) or not isinstance(x, (int, float)):
                raise ValueError("z entry is not numeric")
            if x not in (-1, 0, 1):
                raise ValueError("z entry is not in {-1,0,1}")
            out.append(int(x))
        rows.append(out)
    return np.asarray(rows, dtype=np.int64)


def parse_scores_value(raw):
    if not isinstance(raw, list):
        raise ValueError("score vector is not a list")
    if len(raw) != N_ROWS:
        raise ValueError(f"expected {N_ROWS} scores, got {len(raw)}")
    vals = []
    for x in raw:
        if isinstance(x, bool) or not isinstance(x, (int, float)):
            raise ValueError("score is not numeric")
        fx = float(x)
        if not math.isfinite(fx):
            raise ValueError("score is not finite")
        vals.append(fx)
    return np.asarray(vals, dtype=np.float64)


def record_field_error(errors, marker, degree, field, msg):
    errors.append(f"{marker} [degree {int(degree)}, {field}]: {msg}")


def write_line(out_f, obj):
    text = json.dumps(
        obj,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )
    out_f.write(text + "\n")
    out_f.flush()


def main():
    errors = []
    rows_written = 0
    fatal = False
    out_f = None
    monitor = None

    try:
        monitor = ResourceMonitor()
        out_f = open("result.jsonl", "w", encoding="utf-8", newline="\n")
        monitor.check()

        with open("obs.json", "r", encoding="utf-8") as fh:
            obs = json.load(fh)
        if not isinstance(obs, dict):
            raise ValueError("obs.json top level is not an object")
        if "z" not in obs or "scores" not in obs:
            raise ValueError("obs.json must contain z and scores")
        z = parse_z(obs["z"])
        scores = obs["scores"]
        if not isinstance(scores, dict):
            raise ValueError("scores is not an object")
        del obs

        monitor.check()
        D1, D2, D3 = build_design_matrices(z)

        degree_specs = []
        for degree, D in ((1, D1), (2, D2), (3, D3)):
            monitor.check()
            M_int, pivot_list = rref_full_rank_matrix(D)
            if M_int.shape[1] > N_ROWS:
                raise ValueError("computed rank exceeds row count")
            pre = prepare_degree(degree, D, M_int, pivot_list)
            degree_specs.append(pre)
            try:
                _sympy_clear_cache()
            except Exception:
                pass
            gc.collect()
            monitor.check()

        for marker, raw_v in scores.items():
            monitor.check()
            v = None
            v_err = None
            try:
                v = parse_scores_value(raw_v)
            except Exception as e:
                v_err = f"{type(e).__name__}: {e}"

            for pre in degree_specs:
                monitor.check()
                deg = pre["degree"]

                if v is None:
                    msg = f"invalid scores: {v_err}"
                    fit_obj = {"error": msg}
                    order_obj = {"feasible": None, "error": msg}
                    pref_obj = {"feasible": None, "error": msg}
                    record_field_error(errors, marker, deg, "fit", msg)
                    record_field_error(errors, marker, deg, "order", msg)
                    record_field_error(errors, marker, deg, "preference", msg)
                else:
                    try:
                        fit_obj = fit_chebyshev(pre, v)
                    except ResourceStop:
                        raise
                    except Exception as e:
                        fit_obj = {"error": f"{type(e).__name__}: {e}"}
                    if "error" in fit_obj:
                        record_field_error(
                            errors, marker, deg, "fit", str(fit_obj["error"])
                        )

                    try:
                        order_obj = check_feasibility(pre, v, "order")
                    except ResourceStop:
                        raise
                    except Exception as e:
                        order_obj = {
                            "feasible": None,
                            "error": f"{type(e).__name__}: {e}",
                        }
                    if order_obj.get("feasible") is None:
                        record_field_error(
                            errors,
                            marker,
                            deg,
                            "order",
                            str(order_obj.get("error", "unknown error")),
                        )

                    try:
                        pref_obj = check_feasibility(pre, v, "preference")
                    except ResourceStop:
                        raise
                    except Exception as e:
                        pref_obj = {
                            "feasible": None,
                            "error": f"{type(e).__name__}: {e}",
                        }
                    if pref_obj.get("feasible") is None:
                        record_field_error(
                            errors,
                            marker,
                            deg,
                            "preference",
                            str(pref_obj.get("error", "unknown error")),
                        )

                line = {
                    "name": marker,
                    "degree": int(deg),
                    "cols": [int(x) for x in pre["cols"]],
                    "fit": fit_obj,
                    "order": order_obj,
                    "preference": pref_obj,
                }
                monitor.check()
                write_line(out_f, line)
                rows_written += 1

            try:
                _sympy_clear_cache()
            except Exception:
                pass
            gc.collect()

    except ResourceStop as e:
        errors.append(f"resource stop: {e}")
    except Exception as e:
        errors.append(f"fatal: {type(e).__name__}: {e}")
        fatal = True
    finally:
        if out_f is not None:
            try:
                out_f.flush()
                out_f.close()
            except Exception as e:
                errors.append(f"output close: {type(e).__name__}: {e}")
                fatal = True

        peak_ws = monitor.peak_working_set() if monitor is not None else 0
        min_avail = monitor.min_avail if monitor is not None else None
        report = {
            "lines": int(rows_written),
            "errors": errors,
            "error_count": len(errors),
            "resources": {
                "peak_working_set_mib": round(peak_ws / MIB, 3),
                "min_available_mib": (
                    round(float(min_avail) / MIB, 3)
                    if min_avail is not None
                    else None
                ),
                "working_set_limit_mib": 580,
                "available_stop_mib": 1700,
            },
        }
        try:
            print(json.dumps(report, ensure_ascii=False, allow_nan=False))
        except Exception as e:
            fallback = {
                "lines": int(rows_written),
                "errors": errors + [f"report serialization: {type(e).__name__}: {e}"],
                "error_count": len(errors) + 1,
            }
            print(json.dumps(fallback, ensure_ascii=False, allow_nan=False))

    return 1 if fatal else 0


if __name__ == "__main__":
    sys.exit(main())
