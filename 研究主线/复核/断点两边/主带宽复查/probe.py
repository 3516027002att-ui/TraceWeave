# -*- coding: utf-8 -*-
import os

for _name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[_name] = "1"

import json
import math
import time

_START_TIME = time.monotonic()

import numpy as np
import pandas as pd
import psutil

_PROCESS = psutil.Process()
_MB = 1024.0 * 1024.0


def check_limits(stage):
    elapsed = time.monotonic() - _START_TIME
    if elapsed > 15.0 * 60.0:
        raise RuntimeError(f"运行超过15分钟: {stage}, elapsed={elapsed:.3f}s")
    available = psutil.virtual_memory().available
    if available < 1480.0 * _MB:
        raise RuntimeError(
            f"可用内存低于1480MiB: {stage}, available={available / _MB:.1f}MiB"
        )
    mi = _PROCESS.memory_info()
    working_set = getattr(mi, "wset", None)
    if working_set is None:
        working_set = mi.rss
    if working_set > 400.0 * _MB:
        raise RuntimeError(
            f"工作集超过400MiB: {stage}, working_set={working_set / _MB:.1f}MiB"
        )


def aggregate(t_values, y_values):
    unique_t, inverse = np.unique(t_values, return_inverse=True)
    n = np.bincount(inverse, minlength=unique_t.size).astype(np.float64)
    m = np.bincount(
        inverse, weights=y_values, minlength=unique_t.size
    ).astype(np.float64)
    return unique_t.astype(np.float64), n, m


def poly_weights(n, t_bins, bandwidth, degree_poly, degree_target):
    """线性权重：加权多项式回归中 t^degree_target 系数的逐观测权重。

    权重核为 max(bandwidth - t, 0)。使用 u=t/bandwidth 缩放并在缩放坐标中做 QR，
    最后换回原坐标。
    """
    b = float(bandwidth)
    if not (b > 0.0):
        raise RuntimeError(f"非正带宽: {bandwidth}")
    kernel = np.maximum(b - t_bins, 0.0)
    active = (n > 0.0) & (kernel > 0.0)
    out = np.zeros(t_bins.shape, dtype=np.float64)
    if not np.any(active):
        raise RuntimeError(f"带宽 {b} 无正权重观测")

    t_active = t_bins[active]
    u = t_active / b
    design = np.empty((t_active.size, degree_poly + 1), dtype=np.float64)
    design[:, 0] = 1.0
    for j in range(1, degree_poly + 1):
        design[:, j] = design[:, j - 1] * u

    sqrt_weight = np.sqrt(n[active] * kernel[active])
    weighted_design = design * sqrt_weight[:, None]
    r_matrix = np.linalg.qr(weighted_design, mode="reduced")[1]

    e = np.zeros(degree_poly + 1, dtype=np.float64)
    e[degree_target] = 1.0
    y_tmp = np.linalg.solve(r_matrix.T, e)
    v = np.linalg.solve(r_matrix, y_tmp)

    scaled_weights = kernel[active] * (design @ v)
    out[active] = scaled_weights / (b ** degree_target)
    if not np.all(np.isfinite(out)):
        raise RuntimeError(f"多项式权重出现非有限值: bandwidth={b}")
    return out


def main():
    check_limits("start")

    data_path = "hansen_dwi.dta"
    frame = pd.read_stata(
        data_path,
        columns=["Alcohol1", "recidivism"],
        convert_categoricals=False,
    )
    if list(frame.columns) != ["Alcohol1", "recidivism"]:
        raise RuntimeError(f"读取列异常: {list(frame.columns)}")
    alcohol = frame["Alcohol1"].to_numpy(dtype=np.float64, copy=True)
    recidivism = frame["recidivism"].to_numpy(dtype=np.float64, copy=True)
    del frame
    check_limits("after_read")

    if not np.all(np.isfinite(alcohol)):
        raise RuntimeError("Alcohol1 存在缺失或非有限值")
    if not np.all(np.isfinite(recidivism)):
        raise RuntimeError("recidivism 存在缺失或非有限值")
    if not np.all((recidivism == 0.0) | (recidivism == 1.0)):
        raise RuntimeError("recidivism 存在非0/1取值")

    x = alcohol - 80.0
    t = np.abs(x)
    left_mask = x < 0.0
    right_mask = (x >= 0.0) & (t <= 145.0)

    t_left, n_left, m_left = aggregate(t[left_mask], recidivism[left_mask])
    t_right, n_right, m_right = aggregate(t[right_mask], recidivism[right_mask])
    del alcohol, recidivism, x, t, left_mask, right_mask

    for side_name, n_side in (("左", n_left), ("右", n_right)):
        if n_side.size == 0:
            raise RuntimeError(f"{side_name}侧无观测")
        if np.any(n_side < 4.0):
            bad = np.where(n_side < 4.0)[0]
            raise RuntimeError(
                f"{side_name}侧存在非空档 n<4, 档数={bad.size}"
            )

    q_left = m_left * (n_left - m_left) / (n_left - 1.0)
    q_right = m_right * (n_right - m_right) / (n_right - 1.0)
    left_t_cubed = t_left ** 3
    right_t_cubed = t_right ** 3

    left_h = np.array(
        [32.0 + 0.0625 * i for i in range(9)], dtype=np.float64
    )
    right_h = np.array(
        [86.5 + 0.0625 * i for i in range(9)], dtype=np.float64
    )
    left_b_grid = np.concatenate(
        [
            np.arange(405, 8001, 5, dtype=np.float64) / 100.0,
            np.arange(81, 251, 1, dtype=np.float64),
        ]
    )
    right_b_grid = np.arange(700, 1451, 1, dtype=np.float64) / 10.0
    if left_h.size != 9 or right_h.size != 9:
        raise RuntimeError("主带宽网格长度异常")
    if left_b_grid.size != 1690:
        raise RuntimeError(f"左校正带宽网格长度异常: {left_b_grid.size}")
    if right_b_grid.size != 751:
        raise RuntimeError(f"右校正带宽网格长度异常: {right_b_grid.size}")

    left_a = np.empty((left_h.size, t_left.size), dtype=np.float64)
    left_b_factor = np.empty(left_h.size, dtype=np.float64)
    for i, h in enumerate(left_h):
        a_vec = poly_weights(n_left, t_left, h, 2, 0)
        left_a[i] = a_vec
        left_b_factor[i] = np.sum(
            n_left * a_vec * left_t_cubed
        )
    check_limits("after_left_a")

    left_d = np.empty(
        (left_b_grid.size, t_left.size), dtype=np.float64
    )
    for j, b in enumerate(left_b_grid):
        left_d[j] = poly_weights(n_left, t_left, b, 3, 3)
        if j % 100 == 0:
            check_limits(f"left_d_grid[{j}]")

    left_T = np.empty(
        (left_h.size, left_b_grid.size), dtype=np.float64
    )
    left_V = np.empty(
        (left_h.size, left_b_grid.size), dtype=np.float64
    )
    for i in range(left_h.size):
        c_matrix = (
            left_a[i][None, :]
            - left_b_factor[i] * left_d
        )
        left_T[i] = c_matrix @ m_left
        left_V[i] = (c_matrix * c_matrix) @ q_left
        check_limits(f"left_TV[{i}]")
    if not np.all(np.isfinite(left_T)) or not np.all(
        np.isfinite(left_V)
    ):
        raise RuntimeError("左T/V出现非有限值")

    right_a = np.empty((right_h.size, t_right.size), dtype=np.float64)
    right_b_factor = np.empty(right_h.size, dtype=np.float64)
    for i, h in enumerate(right_h):
        a_vec = poly_weights(n_right, t_right, h, 2, 0)
        right_a[i] = a_vec
        right_b_factor[i] = np.sum(
            n_right * a_vec * right_t_cubed
        )
    check_limits("after_right_a")

    right_d_grid = np.empty(
        (right_b_grid.size, t_right.size), dtype=np.float64
    )
    for j, b in enumerate(right_b_grid):
        right_d_grid[j] = poly_weights(n_right, t_right, b, 3, 3)
        if j % 100 == 0:
            check_limits(f"right_d_grid[{j}]")

    root_bins = np.arange(70.0, 87.0, 1.0, dtype=np.float64)
    root_bin_indices = np.empty(root_bins.size, dtype=np.int64)
    for i, bin_value in enumerate(root_bins):
        matches = np.where(
            np.isclose(
                t_right, bin_value, rtol=0.0, atol=1e-12
            )
        )[0]
        if matches.size != 1:
            raise RuntimeError(
                f"右档 t={bin_value} 匹配数异常: {matches.size}"
            )
        root_bin_indices[i] = int(matches[0])

    left_T_flat = left_T.reshape(-1)
    left_V_flat = left_V.reshape(-1)
    left_h_flat = np.repeat(left_h, left_b_grid.size)
    left_b_flat = np.tile(left_b_grid, left_h.size)

    roots_entries = []
    for h_idx, h_value in enumerate(right_h):
        a_vec = right_a[h_idx]
        b_factor = right_b_factor[h_idx]
        c_grid = (
            a_vec[root_bin_indices][None, :]
            - b_factor * right_d_grid[:, root_bin_indices]
        )

        for bin_pos, bin_value in enumerate(root_bins):
            c_values = c_grid[:, bin_pos]
            found_roots = []

            exact_positions = np.where(c_values == 0.0)[0]
            for pos in exact_positions:
                found_roots.append(float(right_b_grid[pos]))

            cross_positions = np.where(
                (c_values[:-1] < 0.0) & (c_values[1:] > 0.0)
                | (c_values[:-1] > 0.0) & (c_values[1:] < 0.0)
            )[0]
            for pos in cross_positions:
                lo = float(right_b_grid[pos])
                hi = float(right_b_grid[pos + 1])
                f_lo = float(c_values[pos])
                for _ in range(32):
                    mid = 0.5 * (lo + hi)
                    d_mid = poly_weights(
                        n_right, t_right, mid, 3, 3
                    )
                    f_mid = float(
                        a_vec[root_bin_indices[bin_pos]]
                        - b_factor
                        * d_mid[root_bin_indices[bin_pos]]
                    )
                    same_sign = (
                        (f_lo < 0.0 and f_mid < 0.0)
                        or (f_lo > 0.0 and f_mid > 0.0)
                    )
                    if same_sign:
                        lo = mid
                        f_lo = f_mid
                    else:
                        hi = mid
                found_roots.append(0.5 * (lo + hi))

            found_roots.sort()
            deduped_roots = []
            for root_b in found_roots:
                if (
                    not deduped_roots
                    or abs(root_b - deduped_roots[-1]) > 1e-10
                ):
                    deduped_roots.append(root_b)

            for root_b in deduped_roots:
                d_root = poly_weights(
                    n_right, t_right, root_b, 3, 3
                )
                c_root = a_vec - b_factor * d_root
                right_T = float(np.dot(c_root, m_right))
                right_V = float(
                    np.dot(c_root * c_root, q_right)
                )
                if not (
                    math.isfinite(right_T)
                    and math.isfinite(right_V)
                ):
                    raise RuntimeError(
                        f"右根 T/V 非有限: h={h_value}, "
                        f"bin={bin_value}, b={root_b}"
                    )

                point = right_T - left_T_flat
                se = np.sqrt(right_V + left_V_flat)
                margin = np.minimum(
                    np.minimum(
                        point + 0.01775,
                        -0.01765 - point,
                    ),
                    np.minimum(
                        se - 0.00885,
                        0.00895 - se,
                    ),
                )
                if not np.all(np.isfinite(margin)):
                    raise RuntimeError(
                        f"余量出现非有限值: h={h_value}, "
                        f"bin={bin_value}, b={root_b}"
                    )
                match_count = int(
                    np.count_nonzero(margin > 0.0)
                )
                best_idx = int(np.argmax(margin))
                roots_entries.append(
                    [
                        float(h_value),
                        int(round(bin_value)),
                        float(root_b),
                        right_T,
                        right_V,
                        match_count,
                        float(margin[best_idx]),
                        float(left_h_flat[best_idx]),
                        float(left_b_flat[best_idx]),
                        float(point[best_idx]),
                        float(se[best_idx]),
                    ]
                )
        check_limits(f"roots_h[{h_idx}]")

    fixed_left_b = 45.04
    fixed_right_b = 116.5
    left_d_fixed = poly_weights(
        n_left, t_left, fixed_left_b, 3, 3
    )
    right_d_fixed = poly_weights(
        n_right, t_right, fixed_right_b, 3, 3
    )

    left_T_fixed = np.empty(left_h.size, dtype=np.float64)
    left_V_fixed = np.empty(left_h.size, dtype=np.float64)
    for i in range(left_h.size):
        c_vec = (
            left_a[i] - left_b_factor[i] * left_d_fixed
        )
        left_T_fixed[i] = float(np.dot(c_vec, m_left))
        left_V_fixed[i] = float(
            np.dot(c_vec * c_vec, q_left)
        )

    right_T_fixed = np.empty(right_h.size, dtype=np.float64)
    right_V_fixed = np.empty(right_h.size, dtype=np.float64)
    for i in range(right_h.size):
        c_vec = (
            right_a[i] - right_b_factor[i] * right_d_fixed
        )
        right_T_fixed[i] = float(np.dot(c_vec, m_right))
        right_V_fixed[i] = float(
            np.dot(c_vec * c_vec, q_right)
        )

    fixed_entries = []
    for i, lh in enumerate(left_h):
        for j, rh in enumerate(right_h):
            point = float(
                right_T_fixed[j] - left_T_fixed[i]
            )
            se = float(
                math.sqrt(
                    right_V_fixed[j] + left_V_fixed[i]
                )
            )
            if not (math.isfinite(point) and math.isfinite(se)):
                raise RuntimeError(
                    f"固定带宽结果非有限: lh={lh}, rh={rh}"
                )
            fixed_entries.append(
                [float(lh), float(rh), point, se]
            )

    if not (len(fixed_entries) == 81):
        raise RuntimeError(
            f"固定带宽结果数量异常: {len(fixed_entries)}"
        )
    check_limits("before_write")

    output = {
        "roots": roots_entries,
        "fixed": fixed_entries,
    }
    with open("probe.json", "w", encoding="utf-8") as handle:
        json.dump(
            output,
            handle,
            ensure_ascii=False,
            allow_nan=False,
            indent=2,
        )
        handle.write("\n")


if __name__ == "__main__":
    main()
