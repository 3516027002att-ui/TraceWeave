import os

for _name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "BLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLAS",
    "OMP",
):
    os.environ[_name] = "1"

import ctypes
import itertools
import math
import sys
import time

import numpy as np

import audit


TIME_LIMIT = 20 * 60
MEMORY_FLOOR = int(2.1 * 1024 * 1024 * 1024)
EXPECTED_S0 = 351
EXPECTED_REST = 33
EXPECTED_COMBINATIONS = 1_107_568


def available_phys_bytes():
    try:
        class MEMORYSTATUSEX(ctypes.Structure):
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

        status = MEMORYSTATUSEX()
        status.dwLength = ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return int(status.ullAvailPhys)
    except Exception:
        return None
    return None


def check_resources(started):
    if time.monotonic() - started > TIME_LIMIT:
        raise RuntimeError("20 minute limit exceeded")
    avail = available_phys_bytes()
    if avail is not None and avail < MEMORY_FLOOR:
        raise RuntimeError(
            "available physical memory below 2.1 GiB: {0}".format(avail)
        )


def valid_number(value):
    return value is not None and math.isfinite(value)


def y_cents(rec):
    value = rec["fte2"] - rec["fte1"]
    scaled = value * 100.0
    cents = int(round(scaled))
    if abs(scaled - cents) > 1e-6:
        raise RuntimeError("non-cent y value: {0!r}".format(value))
    return cents


def main():
    started = time.monotonic()
    check_resources(started)

    records = audit.load_records()
    diff_valid = [
        rec
        for rec in records
        if rec["fte1"] is not None and rec["fte2"] is not None
    ]
    s0 = [
        rec
        for rec in diff_valid
        if valid_number(rec["wage1"]) and valid_number(rec["wage2"])
    ]
    s0.sort(key=lambda rec: rec["line"])
    s0_lines = {rec["line"] for rec in s0}

    rest = [rec for rec in diff_valid if rec["line"] not in s0_lines]
    rest.sort(key=lambda rec: rec["line"])
    m = len(rest)
    total = math.comb(m, 6) if m >= 6 else 0
    if (
        len(s0) != EXPECTED_S0
        or m != EXPECTED_REST
        or total != EXPECTED_COMBINATIONS
    ):
        raise RuntimeError(
            "unexpected combination space: s0={0} rest={1} total={2}".format(
                len(s0), m, total
            )
        )

    base_y = [y_cents(rec) for rec in s0]
    base_S = sum(base_y)
    base_Q = sum(v * v for v in base_y)
    base_state = np.array([rec["state"] for rec in s0], dtype=np.int64)
    base_n1 = int(np.count_nonzero(base_state == 1))
    base_n0 = len(s0) - base_n1
    base_sy1 = sum(
        v for rec, v in zip(s0, base_y) if rec["state"] == 1
    )
    base_sy0 = base_S - base_sy1

    cand_lines = [int(rec["line"]) for rec in rest]
    cand_y = [y_cents(rec) for rec in rest]
    cand_y2 = [v * v for v in cand_y]
    cand_state = [rec["state"] for rec in rest]

    n = len(s0) + 6
    mean_low = -2375 * n
    mean_high = -2365 * n
    sd_low = 88245 * 88245 * n * (n - 1)
    sd_high = 88255 * 88255 * n * (n - 1)

    stats = {}
    for i in range(16):
        stats[format(i, "04b")] = {
            "count": 0,
            "freq": [0] * m,
            "examples": [],
        }

    check_resources(started)
    for combo_no, comb in enumerate(itertools.combinations(range(m), 6)):
        if combo_no and (combo_no & 131071) == 0:
            check_resources(started)

        S = base_S
        Q = base_Q
        n0 = base_n0
        n1 = base_n1
        sy0 = base_sy0
        sy1 = base_sy1
        for j in comb:
            v = cand_y[j]
            S += v
            Q += cand_y2[j]
            if cand_state[j] == 1:
                n1 += 1
                sy1 += v
            else:
                n0 += 1
                sy0 += v

        mean_ok = (S * 100 >= mean_low) and (S * 100 <= mean_high)

        sd_lhs = (n * Q - S * S) * 10000
        sd_ok = (sd_lhs >= sd_low) and (sd_lhs <= sd_high)

        D = n0 * sy1 - n1 * sy0
        coef_ok = (D * 10 >= 2325 * n0 * n1) and (
            D * 10 <= 2335 * n0 * n1
        )

        Rnum = n0 * n1 * Q - n0 * sy1 * sy1 - n1 * sy0 * sy0
        se_lhs = Rnum * n * 100
        se_factor = n0 * n0 * n1 * n1 * (n - 2)
        se_ok = (se_lhs >= 1185 * 1185 * se_factor) and (
            se_lhs <= 1195 * 1195 * se_factor
        )

        code = (
            ("1" if mean_ok else "0")
            + ("1" if sd_ok else "0")
            + ("1" if coef_ok else "0")
            + ("1" if se_ok else "0")
        )
        entry = stats[code]
        entry["count"] += 1
        freq = entry["freq"]
        for j in comb:
            freq[j] += 1
        if len(entry["examples"]) < 3:
            entry["examples"].append([cand_lines[j] for j in comb])

    audit.write_json("masks.json", stats)
    return 0


if __name__ == "__main__":
    sys.exit(main())
