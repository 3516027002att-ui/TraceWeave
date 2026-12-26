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
WORKING_SET_LIMIT = 500 * 1024 * 1024
AVAILABLE_MEMORY_LIMIT = 1750 * 1024 * 1024
PROCESS = psutil.Process()

LOW_EST = -0.01775
HIGH_EST = -0.01765
LOW_SE = 0.00885
HIGH_SE = 0.00895
CROSS_LEVEL = -0.0177
CROSS_SE_TARGET = 0.0089

MAIN_LEFT_BW = 32.25
MAIN_RIGHT_BW = 86.75


def check_limits():
    if time.monotonic() - START_TIME > TIME_LIMIT_SECONDS:
        raise TimeoutError("15 minute time limit exceeded")

    available = psutil.virtual_memory().available
    if available < AVAILABLE_MEMORY_LIMIT:
        raise RuntimeError(
            f"available memory {available} bytes is below 1750 MiB; stopping"
        )

    mem = PROCESS.memory_info()
    sizes = []
    for attr in ("wset", "rss"):
        if hasattr(mem, attr):
            sizes.append(getattr(mem, attr))
    working_set = max(sizes) if sizes else 0
    if working_set > WORKING_SET_LIMIT:
        raise MemoryError(
            f"working set {working_set} bytes exceeds 500 MiB; stopping"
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


def make_input_grids():
    # Generate on an integer-thousandths lattice to avoid drift and duplicates.
    left_dense = np.arange(12000, 80001, 20, dtype=np.int64)
    left_sparse = np.arange(81000, 160001, 1000, dtype=np.int64)
    left_grid = np.concatenate((left_dense, left_sparse)).astype(np.float64)
    left_grid = left_grid / 1000.0

    right_ints = np.arange(110000, 270001, 50, dtype=np.int64)
    right_grid = right_ints.astype(np.float64) / 1000.0

    if left_grid.size != 3481:
        raise ValueError(f"unexpected left grid size: {left_grid.size}")
    if right_grid.size != 3201:
        raise ValueError(f"unexpected right grid size: {right_grid.size}")
    if any(left_grid[i] >= left_grid[i + 1] for i in range(len(left_grid) - 1)):
        raise ValueError("left bandwidth grid is not strictly increasing")
    if any(
        right_grid[i] >= right_grid[i + 1] for i in range(len(right_grid) - 1)
    ):
        raise ValueError("right bandwidth grid is not strictly increasing")

    return left_grid, right_grid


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
    del a, y, x, left_mask, right_mask, t_left_all, t_right_all

    max_left = float(tl.max())
    max_right = float(tr.max())

    w_main_left, _ = fit_weights(tl, nl, MAIN_LEFT_BW, 2, max_left)
    w_main_right, _ = fit_weights(tr, nr, MAIN_RIGHT_BW, 2, max_right)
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

    left_grid, right_grid = make_input_grids()

    left_T = np.empty(len(left_grid), dtype=np.float64)
    left_V = np.empty(len(left_grid), dtype=np.float64)
    for i, b in enumerate(left_grid):
        left_T[i], left_V[i] = eval_left(float(b))
        if (i + 1) % 256 == 0:
            check_limits()
    check_limits()

    right_T = np.empty(len(right_grid), dtype=np.float64)
    right_V = np.empty(len(right_grid), dtype=np.float64)
    for i, b in enumerate(right_grid):
        right_T[i], right_V[i] = eval_right(float(b))
        if (i + 1) % 256 == 0:
            check_limits()
    check_limits()

    if not (
        np.all(np.isfinite(left_T))
        and np.all(np.isfinite(left_V))
        and np.all(np.isfinite(right_T))
        and np.all(np.isfinite(right_V))
    ):
        raise FloatingPointError("non-finite bandwidth-grid results")

    total_grid = int(len(left_grid) * len(right_grid))

    hit_count = 0
    best_margin = -math.inf
    best = None
    hit_r_min = math.inf
    hit_r_max = -math.inf
    hit_l_min = math.inf
    hit_l_max = -math.inf
    cross_output = []
    bisection_steps = 0

    for ir in range(len(right_grid)):
        b_r = float(right_grid[ir])
        r_t = float(right_T[ir])
        r_v = float(right_V[ir])

        est = r_t - left_T
        variance_sum = r_v + left_V
        if np.any(variance_sum < 0.0) or not np.all(np.isfinite(variance_sum)):
            raise FloatingPointError("invalid grid variance sum")
        se = np.sqrt(variance_sum)
        if not (
            np.all(np.isfinite(est)) and np.all(np.isfinite(se))
        ):
            raise FloatingPointError("non-finite grid point estimate or SE")

        hit_mask = (
            (est > LOW_EST)
            & (est < HIGH_EST)
            & (se > LOW_SE)
            & (se < HIGH_SE)
        )
        row_hits = int(np.count_nonzero(hit_mask))
        if row_hits:
            hit_count += row_hits
            if b_r < hit_r_min:
                hit_r_min = b_r
            if b_r > hit_r_max:
                hit_r_max = b_r
            hit_indices = np.flatnonzero(hit_mask)
            first_l = float(left_grid[hit_indices[0]])
            last_l = float(left_grid[hit_indices[-1]])
            if first_l < hit_l_min:
                hit_l_min = first_l
            if last_l > hit_l_max:
                hit_l_max = last_l

        margin = np.minimum(
            np.minimum(est - LOW_EST, HIGH_EST - est),
            np.minimum(se - LOW_SE, HIGH_SE - se),
        )
        best_index = int(np.argmax(margin))
        best_margin_row = float(margin[best_index])
        if best_margin_row > best_margin:
            best_margin = best_margin_row
            best = [
                b_r,
                float(left_grid[best_index]),
                float(est[best_index]),
                float(se[best_index]),
                best_margin_row,
            ]

        centered = est - CROSS_LEVEL
        crossing_indices = np.flatnonzero(
            centered[:-1] * centered[1:] < 0.0
        )
        row_cross = None
        best_cross_diff = math.inf

        for crossing_index in crossing_indices:
            q = int(crossing_index)
            a_b = float(left_grid[q])
            b_b = float(left_grid[q + 1])
            fa = float(centered[q])

            for _ in range(32):
                mid = 0.5 * (a_b + b_b)
                left_T_mid, _ = eval_left(mid)
                fm = r_t - left_T_mid - CROSS_LEVEL
                if fa * fm <= 0.0:
                    b_b = mid
                else:
                    a_b = mid
                    fa = fm
                bisection_steps += 1
                if bisection_steps >= 2048:
                    check_limits()
                    bisection_steps = 0

            root_b = 0.5 * (a_b + b_b)
            left_T_cross, left_V_cross = eval_left(root_b)
            cross_est = float(r_t - left_T_cross)
            cross_var_sum = r_v + left_V_cross
            if cross_var_sum < 0.0 or not math.isfinite(cross_var_sum):
                raise FloatingPointError("invalid cross variance sum")
            cross_se = math.sqrt(cross_var_sum)
            if not (
                math.isfinite(cross_est) and math.isfinite(cross_se)
            ):
                raise FloatingPointError("non-finite cross result")

            se_diff = abs(cross_se - CROSS_SE_TARGET)
            if se_diff < best_cross_diff:
                best_cross_diff = se_diff
                row_cross = [
                    b_r,
                    float(root_b),
                    cross_est,
                    float(cross_se),
                ]

        cross_output.append(row_cross)

        if (ir + 1) % 16 == 0:
            check_limits()
    check_limits()

    if best is None:
        raise RuntimeError("best witness was not set")

    result = {
        "grid": total_grid,
        "count": int(hit_count),
        "best": best,
    }
    if hit_count > 0:
        result["ranges"] = {
            "b_R": [float(hit_r_min), float(hit_r_max)],
            "b_L": [float(hit_l_min), float(hit_l_max)],
        }
    result["cross"] = cross_output

    ensure_finite(result)
    payload = json.dumps(result, ensure_ascii=False, allow_nan=False)
    check_limits()

    with open("extra.json", "w", encoding="utf-8") as handle:
        handle.write(payload)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
