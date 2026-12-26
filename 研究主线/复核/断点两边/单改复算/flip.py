import os

for _thread_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_thread_var] = "1"

import gc
import json
import math

import numpy as np
import pandas as pd
import psutil

RSS_LIMIT = 400 * 1024 * 1024
AVAIL_MIN = 1500 * 1024 * 1024

CUTOFF = 80.0
T_MAX = 120.0
H_LEFT = 32.25
H_RIGHT = 86.75
B_LEFT = 45.04
B_RIGHT = 116.5

ROW_T_LO = 70.0
ROW_T_HI = 86.0
POINT_LO = -0.01775
POINT_HI = -0.01765
SE_LO = 0.00885
SE_HI = 0.00895


def check_resources():
    proc = psutil.Process()
    rss = proc.memory_info().rss
    if rss > RSS_LIMIT:
        raise MemoryError(f"working set exceeds 400 MiB: {rss} bytes")
    available = psutil.virtual_memory().available
    if available < AVAIL_MIN:
        raise MemoryError(f"available memory below 1500 MiB: {available} bytes")


def load_xy():
    cols = ["Alcohol1", "recidivism"]
    x_parts = []
    y_parts = []
    reader = pd.read_stata(
        "hansen_dwi.dta",
        columns=cols,
        convert_categoricals=False,
        chunksize=50000,
    )
    try:
        for chunk in reader:
            check_resources()
            if "Alcohol1" not in chunk.columns or "recidivism" not in chunk.columns:
                raise ValueError("required columns are missing")
            a = pd.to_numeric(chunk["Alcohol1"], errors="coerce").to_numpy(
                dtype=np.float64, copy=False
            )
            y = pd.to_numeric(chunk["recidivism"], errors="coerce").to_numpy(
                dtype=np.float64, copy=False
            )
            finite_a = np.isfinite(a)
            if not np.any(finite_a):
                continue
            x = a[finite_a] - CUTOFF
            t = np.abs(x)
            keep_t = t <= T_MAX
            if not np.any(keep_t):
                continue
            x = x[keep_t]
            y = y[finite_a][keep_t]
            finite_y = np.isfinite(y)
            if np.any(finite_y):
                yv = y[finite_y]
                if np.any((yv != 0.0) & (yv != 1.0)):
                    raise ValueError("recidivism is not binary 0/1")
            x_parts.append(x[finite_y])
            y_parts.append(y[finite_y].astype(np.int64))
    finally:
        close_reader = getattr(reader, "close", None)
        if close_reader is not None:
            close_reader()

    if not x_parts:
        raise ValueError("no valid records within t <= 120")
    x_all = np.concatenate(x_parts)
    y_all = np.concatenate(y_parts)
    if x_all.size == 0:
        raise ValueError("no valid records within t <= 120")
    return x_all, y_all


def aggregate_side(t_arr, y_arr, mask):
    ts = t_arr[mask]
    ys = y_arr[mask]
    if ts.size == 0:
        raise ValueError("side has no records")
    t_vals, inv = np.unique(ts, return_inverse=True)
    n_vals = np.bincount(inv).astype(np.int64)
    m_vals = np.zeros(t_vals.shape[0], dtype=np.int64)
    np.add.at(m_vals, inv, ys)
    return t_vals, n_vals, m_vals


def coefficient_weights(t_arr, n_arr, bandwidth, degree, target_power):
    """Weights on bin counts m_t for the coefficient of t**target_power.

    Fits a frequency-weighted local polynomial using triangular weights
    max(bandwidth - t, 0). Coordinates are scaled by the bandwidth and the
    normal equations are solved through a reduced QR decomposition.
    """
    scale = float(bandwidth)
    u = t_arr / scale
    k = np.maximum(scale - t_arr, 0.0) / scale
    selected = (n_arr > 0) & (k > 0.0)
    if not np.any(selected):
        raise ValueError("no non-empty bins inside bandwidth")

    a_sel = np.vander(u[selected], N=degree + 1, increasing=True)
    sw = np.sqrt(n_arr[selected].astype(np.float64) * k[selected])
    z = a_sel * sw[:, None]
    r = np.linalg.qr(z, mode="reduced")[1]
    diag = np.abs(np.diag(r))
    if diag.size != degree + 1 or np.any(diag <= 1e-14 * max(1.0, float(np.max(diag)))):
        raise np.linalg.LinAlgError("rank-deficient local polynomial design")

    e = np.zeros(degree + 1, dtype=np.float64)
    e[target_power] = 1.0
    r_transpose_solution = np.linalg.solve(r.T, e)
    v = np.linalg.solve(r, r_transpose_solution)
    a_all = np.vander(u, N=degree + 1, increasing=True)
    return (k * (a_all @ v)) / (scale ** target_power)


def validate_moments(t_arr, n_arr, w, degree, target_power, label):
    nf = n_arr.astype(np.float64)
    for power in range(degree + 1):
        terms = nf * w * (t_arr ** power)
        lhs = float(np.sum(terms))
        rhs = 1.0 if power == target_power else 0.0
        scale = float(np.sum(np.abs(terms)))
        if not math.isfinite(lhs) or abs(lhs - rhs) > 1e-7 * max(1.0, scale):
            raise ArithmeticError(f"{label} moment {power} failed: {lhs} vs {rhs}")


def validate_nonempty_n4(t_arr, n_arr, m_arr, c_arr, label):
    # Explicit verification for every non-empty bin with n >= 4.
    mask = n_arr >= 4
    if not np.any(mask):
        return
    if np.any(n_arr[mask] <= 0):
        raise ArithmeticError(f"{label}: non-positive bin count")
    if np.any(m_arr[mask] < 0) or np.any(m_arr[mask] > n_arr[mask]):
        raise ArithmeticError(f"{label}: invalid m in bin with n >= 4")
    if not np.all(np.isfinite(c_arr[mask])):
        raise ArithmeticError(f"{label}: non-finite coefficient in bin with n >= 4")
    var_terms = (
        m_arr[mask].astype(np.float64)
        * (n_arr[mask] - m_arr[mask]).astype(np.float64)
        / (n_arr[mask] - 1.0)
    )
    if not np.all(np.isfinite(var_terms)) or np.any(var_terms < 0.0):
        raise ArithmeticError(f"{label}: invalid variance term in bin with n >= 4")


def tv_stats(n_arr, m_arr, c_arr):
    t_value = float(np.sum(c_arr * m_arr.astype(np.float64)))
    var = np.zeros(n_arr.shape[0], dtype=np.float64)
    mask = n_arr > 1
    if np.any(mask):
        nf = n_arr[mask].astype(np.float64)
        mf = m_arr[mask].astype(np.float64)
        var[mask] = mf * (nf - mf) / (nf - 1.0)
    v_value = float(np.sum(c_arr * c_arr * var))
    if not math.isfinite(t_value) or not math.isfinite(v_value):
        raise ArithmeticError("non-finite T or V")
    return t_value, v_value


def as_t_number(value):
    f = float(value)
    if f.is_integer():
        return int(f)
    return f


def is_out_of_band(point, se):
    return not (POINT_LO < point < POINT_HI) or not (SE_LO < se < SE_HI)


def main():
    check_resources()

    x_all, y_all = load_xy()
    t_all = np.abs(x_all)
    side_right = x_all >= 0.0
    del x_all

    t_left, n_left, m_left = aggregate_side(t_all, y_all, ~side_right)
    t_right, n_right, m_right = aggregate_side(t_all, y_all, side_right)
    del t_all, y_all, side_right
    gc.collect()
    check_resources()

    a_left = coefficient_weights(t_left, n_left, H_LEFT, 2, 0)
    d_left = coefficient_weights(t_left, n_left, B_LEFT, 3, 3)
    s_left = float(
        np.sum(n_left.astype(np.float64) * a_left * (t_left ** 3))
    )
    c_left = a_left - s_left * d_left
    validate_moments(t_left, n_left, a_left, 2, 0, "left a")
    validate_moments(t_left, n_left, d_left, 3, 3, "left d")
    validate_moments(t_left, n_left, c_left, 3, 0, "left c")
    validate_nonempty_n4(t_left, n_left, m_left, c_left, "left")

    a_right = coefficient_weights(t_right, n_right, H_RIGHT, 2, 0)
    d_right = coefficient_weights(t_right, n_right, B_RIGHT, 3, 3)
    s_right = float(
        np.sum(n_right.astype(np.float64) * a_right * (t_right ** 3))
    )
    c_right = a_right - s_right * d_right
    validate_moments(t_right, n_right, a_right, 2, 0, "right a")
    validate_moments(t_right, n_right, d_right, 3, 3, "right d")
    validate_moments(t_right, n_right, c_right, 3, 0, "right c")
    validate_nonempty_n4(t_right, n_right, m_right, c_right, "right")

    t_l, v_l = tv_stats(n_left, m_left, c_left)
    t_r, v_r = tv_stats(n_right, m_right, c_right)
    base_point = t_r - t_l
    v_total = v_r + v_l
    if v_total < 0.0:
        raise ArithmeticError("negative total variance")
    base_se = math.sqrt(v_total)
    if not math.isfinite(base_point) or not math.isfinite(base_se):
        raise ArithmeticError("non-finite base estimate")

    def right_point_se(m_values):
        tr_now, vr_now = tv_stats(n_right, m_values, c_right)
        v_now = vr_now + v_l
        if v_now < 0.0:
            raise ArithmeticError("negative variance after flip")
        point_now = tr_now - t_l
        se_now = math.sqrt(v_now)
        if not math.isfinite(point_now) or not math.isfinite(se_now):
            raise ArithmeticError("non-finite estimate after flip")
        return point_now, se_now

    rows = []
    batch_groups = []
    changed = 0

    candidate_idx = np.where(
        (t_right >= ROW_T_LO) & (t_right <= ROW_T_HI)
    )[0]
    for idx in candidate_idx:
        t_value = as_t_number(t_right[idx])
        n_i = int(n_right[idx])
        m_i = int(m_right[idx])
        for old_value in (0, 1):
            count = (n_i - m_i) if old_value == 0 else m_i
            if count <= 0:
                continue
            delta = 1 if old_value == 0 else -1
            m_mod = m_right.copy()
            m_mod[idx] = m_i + delta
            if m_mod[idx] < 0 or m_mod[idx] > n_right[idx]:
                raise ArithmeticError("invalid m after single flip")
            new_point, new_se = right_point_se(m_mod)
            rows.append(
                [
                    t_value,
                    int(old_value),
                    int(count),
                    float(c_right[idx]),
                    float(new_point),
                    float(new_se),
                ]
            )
            if is_out_of_band(new_point, new_se):
                changed += count
            batch_groups.append((t_value, int(old_value), int(count), int(idx), delta))

    batches = []
    for t_value, old_value, count, idx, delta in batch_groups:
        limit = min(100, count)
        found = None
        for k in range(2, limit + 1):
            m_mod = m_right.copy()
            m_mod[idx] = int(m_right[idx]) + delta * k
            if m_mod[idx] < 0 or m_mod[idx] > n_right[idx]:
                raise ArithmeticError("invalid m after batch flip")
            batch_point, batch_se = right_point_se(m_mod)
            if is_out_of_band(batch_point, batch_se):
                found = [
                    t_value,
                    old_value,
                    int(k),
                    float(batch_point),
                    float(batch_se),
                ]
                break
        if found is None:
            batches.append([t_value, old_value, None, None, None])
        else:
            batches.append(found)

    result = {
        "base": [float(base_point), float(base_se)],
        "rows": rows,
        "changed": int(changed),
        "batches": batches,
    }
    check_resources()
    with open("flip.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2, allow_nan=False)
        fh.write("\n")


if __name__ == "__main__":
    main()
