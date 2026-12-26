import os
import sys
import time
import json
import traceback
import math

for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[_var] = "1"

import psutil

START_TIME = time.perf_counter()
PROC = psutil.Process()
LIMIT_BYTES = 500 * 1024 * 1024
FIELDS = [
    "p",
    "b",
    "counts",
    "d0",
    "jacobian",
    "sv5",
    "sv7",
    "chosen",
    "q",
    "d1",
    "prop0",
    "prop1",
    "max_error",
    "success",
    "ratio",
    "alternating",
    "peak_bytes",
    "seconds",
]
OUT = {key: None for key in FIELDS}
OUT["success"] = False


def peak_bytes():
    try:
        info = PROC.memory_info()
        if hasattr(info, "peak_wset"):
            return int(info.peak_wset)
        if hasattr(info, "peak_rss"):
            return int(info.peak_rss)
    except Exception:
        pass
    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF)
        if sys.platform.startswith("linux"):
            return int(usage.ru_maxrss * 1024)
        return int(usage.ru_maxrss)
    except Exception:
        try:
            return int(PROC.memory_info().rss)
        except Exception:
            return None


def check_memory():
    pk = peak_bytes()
    if pk is not None and pk > LIMIT_BYTES:
        raise MemoryError("peak memory %d exceeds %d" % (pk, LIMIT_BYTES))


def clean_json(value):
    if isinstance(value, dict):
        return {k: clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(v) for v in value]
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if hasattr(value, "item"):
        try:
            return clean_json(value.item())
        except Exception:
            return None
    return value


def finalize(exit_code=0, error_message=None):
    OUT["peak_bytes"] = peak_bytes()
    OUT["seconds"] = time.perf_counter() - START_TIME
    if OUT["peak_bytes"] is not None and OUT["peak_bytes"] > LIMIT_BYTES:
        OUT["success"] = False
        msg = "peak_bytes exceeds 500MiB: %d" % OUT["peak_bytes"]
        error_message = msg if not error_message else error_message + "; " + msg
    with open("groups.json", "w", encoding="utf-8") as fh:
        json.dump(clean_json(OUT), fh, ensure_ascii=False, allow_nan=False)
    if error_message:
        print(error_message, file=sys.stderr)
    return exit_code


vm = psutil.virtual_memory()
INITIAL_AVAILABLE = int(vm.available)
if INITIAL_AVAILABLE < LIMIT_BYTES:
    code = finalize(
        1,
        "initial available memory %d < %d" % (INITIAL_AVAILABLE, LIMIT_BYTES),
    )
    print("initial_available_bytes=%d" % INITIAL_AVAILABLE)
    print("peak_bytes=%s" % OUT["peak_bytes"])
    print("seconds=%s" % OUT["seconds"])
    sys.exit(code)

try:
    import numpy as np
    import scipy.optimize

    check_memory()

    with open("fit.json", "r", encoding="utf-8") as fh:
        fit = json.load(fh)

    data = np.loadtxt("data.csv", delimiter=",", skiprows=1, dtype=np.float64)
    check_memory()

    n = data.shape[0]
    treatment_cols = [2, 5, 8]  # A_1, A_2, A_3 (0-based)
    unstabilized = np.ones(n, dtype=np.float64)
    for t, col in enumerate(treatment_cols):
        coef = np.asarray(fit["treatment"][t]["coef"], dtype=np.float64)
        left = data[:, :col]
        eta = coef[0] + left.dot(coef[1:])
        a_col = data[:, col]
        unstabilized *= 1.0 + np.exp((1.0 - 2.0 * a_col) * eta)

    a1 = data[:, 2].astype(np.int64)
    a2 = data[:, 5].astype(np.int64)
    a3 = data[:, 8].astype(np.int64)
    history = (a1 << 2) | (a2 << 1) | a3
    counts = np.bincount(history, minlength=8).astype(np.int64)
    if np.any(counts <= 0):
        raise ValueError("empty history group: %s" % counts.tolist())
    sample_prop = counts.astype(np.float64) / float(n)
    stabilized = unstabilized * sample_prop[history]

    mass_raw = np.bincount(history, weights=stabilized, minlength=8)
    total_mass = float(mass_raw.sum())
    if not np.isfinite(total_mass) or total_mass <= 0.0:
        raise ValueError("invalid total stabilized mass: %r" % total_mass)
    p = mass_raw / total_mass

    x2_0 = data[:, 1]
    b = np.empty(8, dtype=np.float64)
    for g in range(8):
        mask = history == g
        w = stabilized[mask]
        denom = float(w.sum())
        if denom <= 0.0 or not np.isfinite(denom):
            raise ValueError("invalid stabilized weight sum for history %d" % g)
        b[g] = float(np.dot(w, x2_0[mask]) / denom)

    bits = np.array(
        [[(g >> 2) & 1, (g >> 1) & 1, g & 1] for g in range(8)],
        dtype=np.float64,
    )

    def make_rows(bvec):
        rows = []
        ind1 = (bits[:, 1] == 1.0).astype(np.float64)
        ind0 = 1.0 - ind1
        rows.append((ind1 * bits[:, 0], ind1.copy(), ind0 * bits[:, 0], ind0.copy()))

        ind1 = (bits[:, 2] == 1.0).astype(np.float64)
        ind0 = 1.0 - ind1
        rows.append((ind1 * bits[:, 1], ind1.copy(), ind0 * bits[:, 1], ind0.copy()))

        ind1 = (bits[:, 2] == 1.0).astype(np.float64)
        ind0 = 1.0 - ind1
        rows.append((ind1 * bits[:, 0], ind1.copy(), ind0 * bits[:, 0], ind0.copy()))

        ind1 = (bits[:, 0] == 1.0).astype(np.float64)
        ind0 = 1.0 - ind1
        rows.append((ind1 * bvec, ind1.copy(), ind0 * bvec, ind0.copy()))

        ind1 = (bits[:, 2] == 1.0).astype(np.float64)
        ind0 = 1.0 - ind1
        rows.append((ind1 * bvec, ind1.copy(), ind0 * bvec, ind0.copy()))
        return rows

    rows = make_rows(b)

    def eval_d_and_jac(q):
        q = np.asarray(q, dtype=np.float64)
        vals = np.empty(5, dtype=np.float64)
        jac = np.empty((5, 7), dtype=np.float64)
        for r, (num1, den1, num0, den0) in enumerate(rows):
            n1 = float(np.dot(num1, q))
            d1 = float(np.dot(den1, q))
            n0 = float(np.dot(num0, q))
            d0 = float(np.dot(den0, q))
            vals[r] = n1 / d1 - n0 / d0
            dn1 = num1[:7] - num1[7]
            dd1 = den1[:7] - den1[7]
            dn0 = num0[:7] - num0[7]
            dd0 = den0[:7] - den0[7]
            jac[r, :] = (
                (dn1 * d1 - n1 * dd1) / (d1 * d1)
                - (dn0 * d0 - n0 * dd0) / (d0 * d0)
            )
        return vals, jac

    d0_vec, jac5 = eval_d_and_jac(p)
    OUT["p"] = [float(v) for v in p]
    OUT["b"] = [float(v) for v in b]
    OUT["counts"] = [int(v) for v in counts]
    OUT["d0"] = [float(v) for v in d0_vec]

    balance = np.asarray(fit["st"]["balance"], dtype=np.float64)
    max_balance_diff = float(np.max(np.abs(d0_vec - balance)))
    if not np.isfinite(max_balance_diff) or max_balance_diff > 1e-9:
        raise RuntimeError(
            "D(p) mismatch with fit.st.balance: max_abs_diff=%r" % max_balance_diff
        )

    OUT["jacobian"] = [[float(v) for v in row] for row in jac5]
    prop_p = bits.T.dot(p)
    prop_jac = bits[:7, :].T - bits[7, :][:, None]

    sv5 = np.linalg.svd(jac5, compute_uv=False)
    OUT["sv5"] = [float(v) for v in sv5]

    pair_list = [(1, 2), (1, 3), (2, 3)]
    sv7 = {}
    chosen = None
    for pair in pair_list:
        idx = [pair[0] - 1, pair[1] - 1]
        mat7 = np.vstack([jac5, prop_jac[idx, :]])
        sv = np.linalg.svd(mat7, compute_uv=False)
        key = "%d%d" % pair
        sv7[key] = [float(v) for v in sv]
        if chosen is None and float(sv[-1]) > 1e-7:
            chosen = pair
    OUT["sv7"] = sv7
    OUT["chosen"] = None if chosen is None else "%d%d" % chosen
    OUT["prop0"] = [float(v) for v in prop_p]

    u = np.where((bits.sum(axis=1) % 2.0 == 0.0), 1.0, -1.0)
    alternating = jac5.dot(u[:7])
    OUT["alternating"] = [float(v) for v in alternating]

    check_memory()

    if chosen is None:
        OUT["success"] = False
        print("未找到满足最小奇异值 > 1e-7 的组合")
        code = finalize(0)
    else:
        first = chosen[0] - 1
        second = chosen[1] - 1
        target_first = float(prop_p[first]) + 0.002
        target_second = float(prop_p[second])
        prop_row_idx = [first, second]

        def residual(x):
            q = np.empty(8, dtype=np.float64)
            q[:7] = x
            q[7] = 1.0 - np.sum(x)
            d_vals, _ = eval_d_and_jac(q)
            prop_vals = bits.T.dot(q)
            return np.concatenate(
                [
                    d_vals - d0_vec,
                    [
                        prop_vals[first] - target_first,
                        prop_vals[second] - target_second,
                    ],
                ]
            )

        def residual_jac(x):
            q = np.empty(8, dtype=np.float64)
            q[:7] = x
            q[7] = 1.0 - np.sum(x)
            _, jd = eval_d_and_jac(q)
            return np.vstack([jd, prop_jac[prop_row_idx, :]])

        result = scipy.optimize.root(
            residual,
            p[:7].copy(),
            method="hybr",
            jac=residual_jac,
            options={"xtol": 1e-11, "maxfev": 200},
        )
        x_sol = np.asarray(result.x, dtype=np.float64)
        q_sol = np.empty(8, dtype=np.float64)
        q_sol[:7] = x_sol
        q_sol[7] = 1.0 - np.sum(x_sol)

        finite_x = bool(np.all(np.isfinite(x_sol)))
        if finite_x:
            f_sol = residual(x_sol)
            max_error = (
                float(np.max(np.abs(f_sol)))
                if bool(np.all(np.isfinite(f_sol)))
                else None
            )
            d1_vec, _ = eval_d_and_jac(q_sol)
            prop_q = bits.T.dot(q_sol)
            ratio = q_sol / p
            OUT["q"] = [float(v) for v in q_sol]
            OUT["d1"] = [float(v) for v in d1_vec]
            OUT["prop1"] = [float(v) for v in prop_q]
            OUT["max_error"] = max_error
            OUT["ratio"] = [float(v) for v in ratio]
        else:
            max_error = None
            OUT["max_error"] = None

        ok = (
            bool(result.success)
            and finite_x
            and bool(np.all(np.isfinite(q_sol)))
            and bool(np.all(q_sol > 0.0))
        )
        OUT["success"] = ok
        if not ok:
            print(
                "root failed or nonpositive q: success=%r message=%r q=%r"
                % (result.success, result.message, q_sol.tolist()),
                file=sys.stderr,
            )
        code = finalize(0 if ok else 1)

    check_memory()
    print("initial_available_bytes=%d" % INITIAL_AVAILABLE)
    print("peak_bytes=%s" % OUT["peak_bytes"])
    print("seconds=%s" % OUT["seconds"])
    print("success=%s" % OUT["success"])
    sys.exit(code)

except Exception as exc:
    traceback.print_exc()
    code = finalize(1, "%s: %s" % (type(exc).__name__, exc))
    print("initial_available_bytes=%d" % INITIAL_AVAILABLE)
    print("peak_bytes=%s" % OUT["peak_bytes"])
    print("seconds=%s" % OUT["seconds"])
    print("success=%s" % OUT["success"])
    sys.exit(code)
