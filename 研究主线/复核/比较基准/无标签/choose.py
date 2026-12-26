#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os

# 必须在导入 numpy 之前限制 BLAS/OpenMP 线程数，确保单线程执行。
for _thread_env in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[_thread_env] = "1"

import ctypes
import itertools
import json
import sys
import traceback

import numpy as np


N = 16
N_CHOOSE = 7
N_CANDIDATES = 6435
TOL_FACTOR = 1e-10
MAX_RSS_BYTES = 300 * 1024 * 1024
MIN_AVAILABLE_BYTES = 1600 * 1024 * 1024

_IS_WINDOWS = os.name == "nt"

if _IS_WINDOWS:
    class _MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_ulong),
            ("PageFaultCount", ctypes.c_ulong),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _psapi = ctypes.WinDLL("psapi", use_last_error=True)
    _kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    _psapi.GetProcessMemoryInfo.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_PROCESS_MEMORY_COUNTERS),
        ctypes.c_ulong,
    ]
    _psapi.GetProcessMemoryInfo.restype = ctypes.c_int


class MemoryLimitError(RuntimeError):
    pass


def available_physical_bytes():
    if _IS_WINDOWS:
        status = _MEMORYSTATUSEX()
        status.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
        if not _kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return None
        return int(status.ullAvailPhys)
    try:
        return int(
            os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        )
    except (AttributeError, ValueError, OSError):
        return None


def current_rss_bytes():
    if _IS_WINDOWS:
        counters = _PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
        ok = _psapi.GetProcessMemoryInfo(
            _kernel32.GetCurrentProcess(),
            ctypes.byref(counters),
            counters.cb,
        )
        if not ok:
            return 0
        return int(counters.WorkingSetSize)
    try:
        with open("/proc/self/statm", "r", encoding="ascii") as f:
            pages = int(f.read().split()[1])
        return pages * os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, ValueError, OSError, IndexError):
        return 0


def check_limits():
    available = available_physical_bytes()
    if available is not None and available < MIN_AVAILABLE_BYTES:
        raise MemoryLimitError(
            "系统可用内存低于 1600MiB: %d bytes" % available
        )
    rss = current_rss_bytes()
    if rss >= MAX_RSS_BYTES:
        raise MemoryLimitError("进程 RSS 达到或超过 300MiB: %d bytes" % rss)


def load_packed():
    with open("packed.json", "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise TypeError("packed.json 顶层必须是对象")
    return data


def build_candidates():
    positive_tuples = []
    vectors = np.empty((N_CANDIDATES, N), dtype=np.float64)
    idx = 0
    for extra in itertools.combinations(range(1, N), N_CHOOSE):
        positive = (0,) + extra
        positive_tuples.append(positive)
        v = np.full(N, -1.0, dtype=np.float64)
        v[list(positive)] = 1.0
        vectors[idx, :] = v
        idx += 1
    if idx != N_CANDIDATES:
        raise RuntimeError("候选数量不是 6435: %d" % idx)
    return positive_tuples, vectors


def validate_matrix(raw_matrix):
    K = np.asarray(raw_matrix, dtype=np.float64)
    if K.shape != (N, N):
        raise ValueError("矩阵形状不是 16x16: %r" % (K.shape,))
    if not np.isfinite(K).all():
        raise ValueError("矩阵包含非有限值")
    return K


def compute_scores(K, vectors):
    # 与 v.T @ K @ v 等价，einsum 默认路径单线程执行。
    scores = np.einsum(
        "ni,ij,nj->n", vectors, K, vectors,
        dtype=np.float64,
        optimize=False,
    )
    if not np.isfinite(scores).all():
        raise RuntimeError("候选分数包含非有限值")
    return scores


def process_matrix(raw_matrix, positive_tuples, vectors):
    K = validate_matrix(raw_matrix)
    scores = compute_scores(K, vectors)

    groups = [list(range(N))]
    rounds = []

    for round_index in range(4):
        legal_mask = np.ones(N_CANDIDATES, dtype=bool)
        for group in groups:
            # 组内 +1 与 -1 数量相等，即同时平分为两半。
            legal_mask &= (
                vectors[:, group].sum(axis=1, dtype=np.float64) == 0.0
            )

        legal_indices = np.flatnonzero(legal_mask)
        n_legal = int(legal_indices.size)
        if n_legal == 0:
            raise RuntimeError(
                "第 %d 轮没有合法候选" % (round_index + 1)
            )

        legal_scores = scores[legal_indices]
        best = float(np.max(legal_scores))
        tolerance = TOL_FACTOR * max(1.0, abs(best))
        tied_local = np.flatnonzero(
            np.abs(legal_scores - best) <= tolerance
        )
        ties = int(tied_local.size)

        first_tie_enum_indices = legal_indices[tied_local[:16]]
        first_ties = [
            [int(x) for x in positive_tuples[int(i)]]
            for i in first_tie_enum_indices
        ]

        if n_legal >= 2:
            second = float(np.partition(legal_scores, n_legal - 2)[n_legal - 2])
        else:
            second = None

        picked_enum_index = int(
            legal_indices[int(tied_local[0])]
        )
        picked_vector = vectors[picked_enum_index]
        pick = [int(x) for x in picked_vector]

        rounds.append({
            "n": n_legal,
            "best": best,
            "second": second,
            "ties": ties,
            "first_ties": first_ties,
            "pick": pick,
        })

        new_groups = []
        for group in groups:
            plus = [int(i) for i in group if picked_vector[i] == 1.0]
            minus = [int(i) for i in group if picked_vector[i] == -1.0]
            if len(plus) != len(minus) or len(plus) + len(minus) != len(group):
                raise RuntimeError(
                    "第 %d 轮分组未平分" % (round_index + 1)
                )
            if plus:
                new_groups.append(plus)
            if minus:
                new_groups.append(minus)
        groups = new_groups

    flat_indices = [i for group in groups for i in group]
    if (
        len(groups) != N
        or any(len(group) != 1 for group in groups)
        or sorted(flat_indices) != list(range(N))
    ):
        raise RuntimeError("最终分组自检失败，每行未单独成组")

    return rounds


def write_json(filename, obj):
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write("\n")


def run_self_test():
    check_limits()
    packed = load_packed()
    if not packed:
        raise RuntimeError("packed.json 为空")

    positive_tuples, vectors = build_candidates()
    key = next(iter(packed))  # 保持输入顺序，不按标签排序
    matrix = packed[key]
    rounds = process_matrix(matrix, positive_tuples, vectors)

    if len(rounds) != 4 or rounds[0]["n"] != N_CANDIDATES:
        raise RuntimeError("自测轮次或首轮候选数异常")

    K = validate_matrix(matrix)
    for output in rounds:
        pick = output["pick"]
        if len(pick) != N or any(x not in (-1, 1) for x in pick):
            raise RuntimeError("自测 pick 向量格式异常")
        v = np.asarray(pick, dtype=np.float64)
        value = float(v @ K @ v)
        tolerance = TOL_FACTOR * max(1.0, abs(output["best"]))
        if abs(value - output["best"]) > tolerance:
            raise RuntimeError("自测选中候选分数与 best 不一致")
        if not (1 <= output["ties"] <= output["n"]):
            raise RuntimeError("自测 ties 计数异常")
        if output["second"] is not None and output["second"] > output["best"] + tolerance:
            raise RuntimeError("自测 second 大于 best")
        for pos in output["first_ties"]:
            if (
                len(pos) != 8
                or pos[0] != 0
                or any(pos[i] >= pos[i + 1] for i in range(7))
            ):
                raise RuntimeError("自测 first_ties 正号下标格式异常")

    print(json.dumps({key: rounds}, ensure_ascii=False, indent=2))
    return 0


def run_full():
    check_limits()
    packed = load_packed()
    positive_tuples, vectors = build_candidates()

    results = {}
    errors = {}

    for key, matrix in packed.items():
        try:
            check_limits()
            results[key] = process_matrix(matrix, positive_tuples, vectors)
        except MemoryLimitError:
            errors[key] = traceback.format_exc()
            break
        except Exception:
            errors[key] = traceback.format_exc()

    write_json("chosen.json", results)

    if errors:
        write_json("exceptions.json", errors)
        for key, tb in errors.items():
            last_line = tb.strip().splitlines()[-1] if tb.strip() else repr(tb)
            sys.stderr.write("异常 %s: %s\n" % (key, last_line))
        return 1

    return 0


def main():
    try:
        if len(sys.argv) == 1:
            return run_full()
        if len(sys.argv) == 2 and sys.argv[1] == "--self-test":
            return run_self_test()
        raise SystemExit("用法: python choose.py [--self-test]")
    except Exception:
        tb = traceback.format_exc()
        try:
            write_json("exceptions.json", {"_fatal": tb})
        except Exception:
            pass
        sys.stderr.write(tb)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
