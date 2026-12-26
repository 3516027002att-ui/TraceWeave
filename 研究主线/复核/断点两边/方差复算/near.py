import os

for _thread_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_thread_var] = "1"

import json
import math
import sys
import time
import traceback

import numpy as np
import pandas as pd
import psutil


START_TIME = time.monotonic()
TIME_LIMIT_SECONDS = 15 * 60
WORKING_SET_LIMIT = 600 * 1024 * 1024
AVAILABLE_MEMORY_LIMIT = 1830 * 1024 * 1024
PROCESS = psutil.Process()


def check_limits():
    if time.monotonic() - START_TIME > TIME_LIMIT_SECONDS:
        raise TimeoutError("15 minute time limit exceeded")

    available = psutil.virtual_memory().available
    if available < AVAILABLE_MEMORY_LIMIT:
        raise RuntimeError(
            f"available memory {available} bytes is below 1830 MiB; stopping"
        )

    mem = PROCESS.memory_info()
    sizes = []
    for attr in ("wset", "rss"):
        if hasattr(mem, attr):
            sizes.append(getattr(mem, attr))
    working_set = max(sizes) if sizes else 0
    if working_set > WORKING_SET_LIMIT:
        raise MemoryError(
            f"working set {working_set} bytes exceeds 600 MiB; stopping"
        )


def make_bins(t_values, y_values):
    t_int = np.asarray(t_values, dtype=np.int64)
    unique_t, inverse, counts = np.unique(
        t_int, return_inverse=True, return_counts=True
    )
    m = np.bincount(inverse, weights=y_values, minlength=len(unique_t))
    n = counts.astype(np.float64)
    m = m.astype(np.float64)

    if np.any(n < 4.0):
        bad = [
            (int(unique_t[i]), int(n[i]))
            for i in np.flatnonzero(n < 4.0)
        ]
        raise ValueError(f"non-empty bin with n<4: {bad}")

    return unique_t.astype(np.float64), n, m


def fit_weights(t, n, q, degree, max_t):
    q = float(q)
    if not math.isfinite(q) or q <= 0.0:
        raise ValueError(f"invalid bandwidth: {q}")

    scale = min(q, float(max_t))
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"invalid coordinate scale: {scale}")

    u = t / scale
    design = np.vander(u, degree + 1, increasing=True)
    kernel = np.maximum(q - t, 0.0)
    normal = design.T @ ((n * kernel)[:, None] * design)
    normal = 0.5 * (normal + normal.T)
    try:
        solved = np.linalg.solve(normal, design.T)
    except np.linalg.LinAlgError as exc:
        raise np.linalg.LinAlgError(
            f"singular normal matrix at bandwidth {q}"
        ) from exc
    weights = kernel[None, :] * solved
    if not np.all(np.isfinite(weights)):
        raise FloatingPointError(f"non-finite weights at bandwidth {q}")
    return weights, scale


def ensure_finite(value):
    if isinstance(value, dict):
        for item in value.values():
            ensure_finite(item)
    elif isinstance(value, list):
        for item in value:
            ensure_finite(item)
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise FloatingPointError("non-finite value in output")
    elif isinstance(value, (int, str, bool)) or value is None:
        return
    else:
        raise TypeError(f"unexpected output type: {type(value)}")


def main():
    check_limits()

    df = pd.read_stata("hansen_dwi.dta", columns=["Alcohol1", "recidivism"])
    a = df["Alcohol1"].to_numpy(dtype=np.float64)
    y = df["recidivism"].to_numpy(dtype=np.float64)
    del df

    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(y)):
        raise ValueError("non-finite input values")
    if not np.all((y == 0.0) | (y == 1.0)):
        raise ValueError("recidivism is not binary 0/1")

    x = a - 80.0
    left_mask = x < 0.0
    right_mask = (x >= 0.0) & (np.abs(x) <= 110.0)
    t_left_all = np.abs(x[left_mask])
    t_right_all = np.abs(x[right_mask])

    if not (
        np.all(t_left_all == np.floor(t_left_all))
        and np.all(t_right_all == np.floor(t_right_all))
    ):
        raise ValueError("distance t is not integer-valued")

    tl, nl, ml = make_bins(t_left_all, y[left_mask])
    tr, nr, mr = make_bins(t_right_all, y[right_mask])
    if len(tl) == 0 or len(tr) == 0:
        raise ValueError("empty left or right sample")

    max_left = float(tl.max())
    max_right = float(tr.max())

    w_main_left, _ = fit_weights(tl, nl, 32.25, 2, max_left)
    w_main_right, _ = fit_weights(tr, nr, 86.75, 2, max_right)
    l_left = float(np.sum(nl * w_main_left[0] * (tl ** 3)))
    l_right = float(np.sum(nr * w_main_right[0] * (tr ** 3)))
    if not (math.isfinite(l_left) and math.isfinite(l_right)):
        raise FloatingPointError("non-finite main-fit intercept")

    var_factor_left = ml * (nl - ml) / (nl - 1.0)
    var_factor_right = mr * (nr - mr) / (nr - 1.0)

    def eval_left(b):
        w_cubic, scale = fit_weights(tl, nl, b, 3, max_left)
        c = w_main_left[0] - l_left * (w_cubic[3] / (scale ** 3))
        T = float(np.sum(c * ml))
        V = float(np.sum(c * c * var_factor_left))
        if not (math.isfinite(T) and math.isfinite(V) and V >= 0.0):
            raise FloatingPointError(f"invalid left T/V at b={b}")
        return T, V

    def eval_right(b):
        w_cubic, scale = fit_weights(tr, nr, b, 3, max_right)
        c = w_main_right[0] - l_right * (w_cubic[3] / (scale ** 3))
        T = float(np.sum(c * mr))
        V = float(np.sum(c * c * var_factor_right))
        if not (math.isfinite(T) and math.isfinite(V) and V >= 0.0):
            raise FloatingPointError(f"invalid right T/V at b={b}")
        return T, V

    left_grid = (
        [i / 100.0 for i in range(401, 8001)]
        + [float(i) for i in range(81, 401)]
        + [1000.0, 10000.0]
    )
    if any(
        left_grid[i] >= left_grid[i + 1]
        for i in range(len(left_grid) - 1)
    ):
        raise ValueError("left bandwidth grid is not strictly increasing")

    left_T = np.empty(len(left_grid), dtype=np.float64)
    left_V = np.empty(len(left_grid), dtype=np.float64)
    for i, b in enumerate(left_grid):
        left_T[i], left_V[i] = eval_left(b)
        if (i + 1) % 256 == 0:
            check_limits()
    check_limits()

    if not (np.all(np.isfinite(left_T)) and np.all(np.isfinite(left_V))):
        raise FloatingPointError("non-finite left-grid results")

    with open("exclusion.json", "r", encoding="utf-8") as handle:
        exclusion = json.load(handle)
    leaves = exclusion["leaves"]

    def right_c_at(t_value, b):
        w_cubic, scale = fit_weights(tr, nr, b, 3, max_right)
        c = w_main_right[0] - l_right * (w_cubic[3] / (scale ** 3))
        pos = int(np.searchsorted(tr, float(t_value)))
        if pos >= len(tr) or tr[pos] != float(t_value):
            raise ValueError(f"t bin {t_value} not found in right sample")
        value = float(c[pos])
        if not math.isfinite(value):
            raise FloatingPointError(f"non-finite c_t at t={t_value}, b={b}")
        return value

    low_est = -0.01775
    high_est = -0.01765
    low_se = 0.00885
    high_se = 0.00895
    cross_level = -0.0177

    roots_output = []

    for leaf_index, leaf in enumerate(leaves):
        if not isinstance(leaf, list) or len(leaf) != 4:
            raise ValueError(f"invalid leaf at index {leaf_index}")
        j, e, k, t_list = leaf
        lo = float(j) + float(k) / float(2 ** int(e))
        hi = float(j) + float(k + 1) / float(2 ** int(e))
        if not hi > lo:
            raise ValueError(f"invalid bandwidth interval at leaf {leaf_index}")
        if not isinstance(t_list, list) or len(t_list) == 0:
            raise ValueError(f"empty t list at leaf {leaf_index}")

        for t_raw in t_list:
            t_value = float(t_raw)
            flo = right_c_at(t_value, lo)
            fhi = right_c_at(t_value, hi)
            if not flo * fhi < 0.0:
                raise ValueError(
                    "endpoint coefficients do not have opposite signs: "
                    f"leaf {leaf_index}, t={t_value}, left={flo}, right={fhi}"
                )

            a_b = lo
            b_b = hi
            fa = flo
            for _ in range(40):
                mid = 0.5 * (a_b + b_b)
                fm = right_c_at(t_value, mid)
                if fa * fm <= 0.0:
                    b_b = mid
                else:
                    a_b = mid
                    fa = fm
            root_b = 0.5 * (a_b + b_b)

            right_T, right_V = eval_right(root_b)
            est = right_T - left_T
            variance_sum = right_V + left_V
            if np.any(variance_sum < 0.0) or not np.all(
                np.isfinite(variance_sum)
            ):
                raise FloatingPointError("invalid variance sum")
            se = np.sqrt(variance_sum)
            if not (np.all(np.isfinite(est)) and np.all(np.isfinite(se))):
                raise FloatingPointError("non-finite point estimate or SE")

            hit_mask = (
                (est > low_est)
                & (est < high_est)
                & (se > low_se)
                & (se < high_se)
            )
            hit_count = int(np.count_nonzero(hit_mask))

            margin = np.minimum(
                np.minimum(est - low_est, high_est - est),
                np.minimum(se - low_se, high_se - se),
            )
            best_index = int(np.argmax(margin))
            best = [
                float(left_grid[best_index]),
                float(est[best_index]),
                float(se[best_index]),
                float(margin[best_index]),
            ]

            centered = est - cross_level
            crossing_indices = np.flatnonzero(
                centered[:-1] * centered[1:] < 0.0
            )
            cross_output = []
            for crossing_index in crossing_indices:
                q = int(crossing_index)
                a_b = left_grid[q]
                b_b = left_grid[q + 1]
                fa = float(centered[q])
                for _ in range(35):
                    mid = 0.5 * (a_b + b_b)
                    left_T_mid, _ = eval_left(mid)
                    fm = right_T - left_T_mid - cross_level
                    if fa * fm <= 0.0:
                        b_b = mid
                    else:
                        a_b = mid
                        fa = fm
                cross_b = 0.5 * (a_b + b_b)
                left_T_cross, left_V_cross = eval_left(cross_b)
                cross_est = right_T - left_T_cross
                cross_variance_sum = right_V + left_V_cross
                if (
                    cross_variance_sum < 0.0
                    or not math.isfinite(cross_variance_sum)
                ):
                    raise FloatingPointError("invalid cross variance sum")
                cross_se = math.sqrt(cross_variance_sum)
                if not (
                    math.isfinite(cross_est) and math.isfinite(cross_se)
                ):
                    raise FloatingPointError("non-finite cross result")
                cross_output.append(
                    [float(cross_b), float(cross_est), float(cross_se)]
                )

            roots_output.append(
                {
                    "t": int(round(t_value)),
                    "b": float(root_b),
                    "value": float(right_T),
                    "var": float(right_V),
                    "bracket": [float(flo), float(fhi)],
                    "count": hit_count,
                    "best": best,
                    "cross": cross_output,
                }
            )
            check_limits()

    right_extra_grid = [70.0 + 0.25 * i for i in range(161)]
    global_count = 0
    global_best_margin = -math.inf
    global_best = None

    for index_r, right_b in enumerate(right_extra_grid):
        right_T, right_V = eval_right(right_b)
        est = right_T - left_T
        variance_sum = right_V + left_V
        if np.any(variance_sum < 0.0) or not np.all(
            np.isfinite(variance_sum)
        ):
            raise FloatingPointError("invalid global variance sum")
        se = np.sqrt(variance_sum)
        if not (np.all(np.isfinite(est)) and np.all(np.isfinite(se))):
            raise FloatingPointError("non-finite global point estimate or SE")

        hit_mask = (
            (est > low_est)
            & (est < high_est)
            & (se > low_se)
            & (se < high_se)
        )
        global_count += int(np.count_nonzero(hit_mask))

        margin = np.minimum(
            np.minimum(est - low_est, high_est - est),
            np.minimum(se - low_se, high_se - se),
        )
        best_index = int(np.argmax(margin))
        best_margin = float(margin[best_index])
        if best_margin > global_best_margin:
            global_best_margin = best_margin
            global_best = [
                float(right_b),
                float(left_grid[best_index]),
                float(est[best_index]),
                float(se[best_index]),
                best_margin,
            ]

        if (index_r + 1) % 16 == 0:
            check_limits()

    if global_best is None:
        raise RuntimeError("global best witness was not set")

    result = {
        "roots": roots_output,
        "global": {
            "count": int(global_count),
            "best": global_best,
        },
    }
    ensure_finite(result)
    payload = json.dumps(result, ensure_ascii=False, allow_nan=False)
    check_limits()

    with open("nn.json", "w", encoding="utf-8") as handle:
        handle.write(payload)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
