import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["BLIS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import sys
import time
import json
import math
import psutil

N_POINTS = 262144
CHUNK = 4096
DIM = 7
J = [3, 4]
THRESH_Z = 1.96
THRESH_W = 5.991
REST_TOL = 1e-7
SECOND_MIN = 1e-8
MIN_AVAILABLE = 400 * 1024 * 1024


def report_anomaly(message):
    sys.stderr.write("异常: " + message + "\n")
    return 1


def check_memory():
    available = 0
    for attempt in range(8):
        available = int(psutil.virtual_memory().available)
        if available >= MIN_AVAILABLE:
            return True, available
        if attempt < 7:
            time.sleep(15)
    return False, available


def main():
    start_time = time.perf_counter()

    memory_ok, available = check_memory()
    if not memory_ok:
        return report_anomaly(f"可用内存不足400MiB (available={available})")

    if os.path.exists("result.json"):
        return report_anomaly("输出冲突: result.json 已存在")

    try:
        with open("stats.json", "r", encoding="utf-8") as fh:
            stats = json.load(fh)
    except Exception as exc:
        return report_anomaly(f"读取 stats.json 失败: {exc}")

    if not isinstance(stats, dict):
        return report_anomaly("维度不符: stats.json 顶层不是对象")
    for key in ("Gram", "V", "a", "b", "S", "C", "n"):
        if key not in stats:
            return report_anomaly(f"维度不符: 缺少字段 {key}")

    import numpy as np

    try:
        G = np.asarray(stats["Gram"], dtype=np.float64)
        V = np.asarray(stats["V"], dtype=np.float64)
        a = np.asarray(stats["a"], dtype=np.float64)
        b = np.asarray(stats["b"], dtype=np.float64)
        S = float(stats["S"])
        C = float(stats["C"])
        n_raw = stats["n"]
    except Exception as exc:
        return report_anomaly(f"维度不符或类型错误: {exc}")

    if G.shape != (DIM, DIM) or V.shape != (DIM, DIM):
        return report_anomaly(f"维度不符: G={G.shape}, V={V.shape}")
    if a.shape != (DIM,) or b.shape != (DIM,):
        return report_anomaly(f"维度不符: a={a.shape}, b={b.shape}")
    if "columns" in stats:
        cols = stats["columns"]
        if not isinstance(cols, list) or len(cols) != DIM:
            return report_anomaly("维度不符: columns 长度不为7")
    if (
        not isinstance(n_raw, (int, float))
        or isinstance(n_raw, bool)
        or not math.isfinite(float(n_raw))
        or float(n_raw) != math.floor(float(n_raw))
        or float(n_raw) <= DIM
    ):
        return report_anomaly("维度不符: n 必须为大于7的整数")

    if not (
        np.all(np.isfinite(G))
        and np.all(np.isfinite(V))
        and np.all(np.isfinite(a))
        and np.all(np.isfinite(b))
        and math.isfinite(S)
        and math.isfinite(C)
    ):
        return report_anomaly("输入含非有限值")
    if C <= 0.0 or S < 0.0:
        return report_anomaly("参数范围异常: 需 C>0 且 S>=0")

    n_value = float(n_raw)

    D = V - np.linalg.inv(G)
    D = 0.5 * (D + D.T)
    evals_D, evecs_D = np.linalg.eigh(D)

    max_rest = float(np.max(np.abs(evals_D[:-2])))
    second_largest = float(evals_D[-2])
    if max_rest > REST_TOL or second_largest < SECOND_MIN:
        return report_anomaly(
            f"D特征值条件不满足: max_abs_rest={max_rest}, second={second_largest}"
        )

    L = evecs_D[:, -2:] * np.sqrt(evals_D[-2:])[None, :]

    M = L.T @ G @ L
    M = 0.5 * (M + M.T)
    mevals, Q = np.linalg.eigh(M)
    if not np.all(np.isfinite(mevals)) or np.any(mevals <= 0.0):
        return report_anomaly(f"M特征值非正或非有限: {mevals.tolist()}")

    M_inv_sqrt = (Q * (1.0 / np.sqrt(mevals))[None, :]) @ Q.T

    scale = (S + C) / (n_value - DIM)
    U = V * scale
    denom = np.sqrt(np.diag(U)[J])
    if not np.all(np.isfinite(denom)) or np.any(denom <= 0.0):
        return report_anomaly("U[J,J]对角元非正或非有限")
    U_sub = U[np.ix_(J, J)]
    try:
        U_sub_inv = np.linalg.inv(U_sub)
    except Exception as exc:
        return report_anomaly(f"U[J,J]求逆失败: {exc}")

    sqrt_C = math.sqrt(C)
    counts_arr = np.zeros(8, dtype=np.int64)
    best_criterion = np.full(8, -np.inf, dtype=np.float64)
    best_example = [None] * 8
    lo_arr = np.full(4, np.inf, dtype=np.float64)
    hi_arr = np.full(4, -np.inf, dtype=np.float64)
    total_feasible = 0

    for block_start in range(0, N_POINTS, CHUNK):
        block_stop = block_start + CHUNK
        i_float = np.arange(block_start, block_stop, dtype=np.float64)
        t = (2.0 * np.pi * i_float) / float(N_POINTS)
        circle_basis = np.stack((np.cos(t), np.sin(t)), axis=0)
        u = sqrt_C * (M_inv_sqrt @ circle_basis)
        u2_all = np.einsum("ij,ij->j", u, u)
        x_all = a[:, None] + L @ u
        xJ_all = x_all[J, :]
        z_all = xJ_all / denom[:, None]
        W_all = np.einsum("ij,ij->j", xJ_all, U_sub_inv @ xJ_all)

        feasible = u2_all <= S
        if not np.any(feasible):
            continue

        x_f = x_all[:, feasible]
        z0_f = z_all[0, feasible]
        z1_f = z_all[1, feasible]
        W_f = W_all[feasible]
        u2_f = u2_all[feasible]
        total_feasible += int(z0_f.size)

        feasible_values = np.vstack((z0_f, z1_f, W_f, u2_f))
        lo_arr = np.minimum(lo_arr, np.min(feasible_values, axis=1))
        hi_arr = np.maximum(hi_arr, np.max(feasible_values, axis=1))

        bit0 = np.abs(z0_f) > THRESH_Z
        bit1 = np.abs(z1_f) > THRESH_Z
        bit2 = W_f > THRESH_W
        codes = (
            bit0.astype(np.int8) * 4
            + bit1.astype(np.int8) * 2
            + bit2.astype(np.int8)
        )
        block_counts = np.bincount(codes, minlength=8)
        counts_arr += block_counts

        criterion = np.minimum(
            np.minimum(
                np.abs(np.abs(z0_f) - THRESH_Z),
                np.abs(np.abs(z1_f) - THRESH_Z),
            ),
            np.abs(W_f - THRESH_W),
        )

        for code in range(8):
            if block_counts[code] == 0:
                continue
            positions = np.flatnonzero(codes == code)
            local_index = positions[int(np.argmax(criterion[positions]))]
            criterion_value = float(criterion[local_index])
            if criterion_value > best_criterion[code]:
                best_criterion[code] = criterion_value
                best_example[code] = {
                    "x": [float(value) for value in x_f[:, local_index]],
                    "z": [
                        float(z0_f[local_index]),
                        float(z1_f[local_index]),
                    ],
                    "W": float(W_f[local_index]),
                    "u2": float(u2_f[local_index]),
                }

    if total_feasible == 0:
        return report_anomaly("无可行点")

    counts = {}
    example = {}
    for code in range(8):
        if counts_arr[code] > 0:
            key = format(code, "03b")
            if best_example[code] is None:
                return report_anomaly(f"类别 {key} 缺少示例")
            counts[key] = int(counts_arr[code])
            example[key] = best_example[code]

    lo = [float(value) for value in lo_arr]
    hi = [float(value) for value in hi_arr]

    process_memory = psutil.Process().memory_info()
    peak_bytes = int(getattr(process_memory, "peak_wset", process_memory.rss))

    seconds = time.perf_counter() - start_time

    result = {
        "evals": [float(value) for value in evals_D],
        "mevals": [float(value) for value in mevals],
        "counts": counts,
        "example": example,
        "lo": lo,
        "hi": hi,
        "peak_bytes": peak_bytes,
        "seconds": float(seconds),
    }

    try:
        payload = json.dumps(result, ensure_ascii=False, allow_nan=False)
    except Exception as exc:
        return report_anomaly(f"结果序列化失败: {exc}")

    try:
        with open("result.json", "x", encoding="utf-8") as fh:
            fh.write(payload)
    except FileExistsError:
        return report_anomaly("输出冲突: result.json 已存在")
    except Exception as exc:
        return report_anomaly(f"写入 result.json 失败: {exc}")

    print(f"成功 耗时={seconds:.6f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
