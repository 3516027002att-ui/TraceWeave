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
import json
import math
import sys
import time
import traceback

import numpy as np

import audit


TIME_LIMIT = 20 * 60
MEMORY_FLOOR = int(2.1 * 1024 * 1024 * 1024)
MAX_COMBINATIONS = 2_000_000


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


def fit_models_s1(design, y, idx, nrec):
    g, Ncol, c2, c3, c4, co, southj, centralj, pa1, pa2 = design
    C = [
        ("c2", c2),
        ("c3", c3),
        ("c4", c4),
        ("CO_OWNED", co),
    ]
    R = [
        ("SOUTHJ", southj),
        ("CENTRALJ", centralj),
        ("PA1", pa1),
        ("PA2", pa2),
    ]
    specs = [
        ("N", [("N", Ncol)]),
        ("N+C", [("N", Ncol)] + C),
        ("G", [("G", g)]),
        ("G+C", [("G", g)] + C),
        ("G+C+R", [("G", g)] + C + R),
        ("G+N", [("G", g), ("N", Ncol)]),
        ("G+N+C", [("G", g), ("N", Ncol)] + C),
        ("G+c2+c3+c4+R", [("G", g)] + C[:3] + R),
    ]
    n = int(y.size)
    ones = np.ones(n, dtype=np.float64)
    models = []
    rank_error = None
    for model_no, (name, cols) in enumerate(specs, 1):
        names = ["intercept"] + [nm for nm, _ in cols]
        X = np.column_stack([ones] + [v for _, v in cols])
        p = X.shape[1]
        rank = int(np.linalg.matrix_rank(X))
        if rank < p:
            rank_error = {
                "error": "rank_deficient",
                "model_index": model_no,
                "model": name,
                "n": n,
                "rank": rank,
                "params": p,
                "parameter_names": names,
                "stopped": True,
                "models_retained": len(models),
            }
            break
        gram = X.T @ X
        gram_inv = np.linalg.inv(gram)
        b = gram_inv @ (X.T @ y)
        resid = y - X @ b
        rss = float(resid @ resid)
        dof = n - p
        sigma = math.sqrt(rss / dof)
        se = np.sqrt(np.maximum(0.0, np.diag(gram_inv) * (rss / dof)))
        sample_inf = gram_inv @ X.T
        influence = np.zeros((p, nrec), dtype=np.float64)
        influence[:, idx] = sample_inf
        models.append(
            {
                "b": b.tolist(),
                "se": se.tolist(),
                "sigma": float(sigma),
                "dof": int(dof),
                "influence": influence.tolist(),
            }
        )
    return models, rank_error


def build_filters(records, s0, added_lines, started):
    s0_lines = {rec["line"] for rec in s0}
    diff_valid = [
        rec
        for rec in records
        if rec["fte1"] is not None and rec["fte2"] is not None
    ]
    rest = [rec for rec in diff_valid if rec["line"] not in s0_lines]
    rest.sort(key=lambda rec: rec["line"])
    m = len(rest)
    total = math.comb(m, 6) if m >= 6 else 0
    if total > MAX_COMBINATIONS:
        return []

    base_y = [y_cents(rec) for rec in s0]
    base_S = sum(base_y)
    base_Q = sum(v * v for v in base_y)
    base_n1 = sum(1 for rec in s0 if rec["state"] == 1)
    base_n0 = len(s0) - base_n1
    base_sy1 = sum(
        v for rec, v in zip(s0, base_y) if rec["state"] == 1
    )
    base_sy0 = base_S - base_sy1

    cand_lines = [rec["line"] for rec in rest]
    cand_y = [y_cents(rec) for rec in rest]
    cand_y2 = [v * v for v in cand_y]
    cand_state = [rec["state"] for rec in rest]

    n = len(s0) + 6
    mean_low = -2375 * n
    mean_high = -2365 * n
    sd_low = 88245 * 88245 * n * (n - 1)
    sd_high = 88255 * 88255 * n * (n - 1)

    actual = tuple(sorted(int(v) for v in added_lines))
    actual_positions = []
    if len(actual) == 6 and len(set(actual)) == 6:
        pos_by_line = {line: i for i, line in enumerate(cand_lines)}
        for line in actual:
            if line not in pos_by_line:
                actual_positions = []
                break
            actual_positions.append(pos_by_line[line])
    actual_flags = [False] * 5
    if len(actual_positions) == 6:
        S = base_S
        Q = base_Q
        n0 = base_n0
        n1 = base_n1
        sy0 = base_sy0
        sy1 = base_sy1
        for j in actual_positions:
            v = cand_y[j]
            S += v
            Q += v * v
            if cand_state[j] == 1:
                n1 += 1
                sy1 += v
            else:
                n0 += 1
                sy0 += v
        mean_ok = S * 100 >= mean_low and S * 100 <= mean_high
        sd_lhs = (n * Q - S * S) * 10000
        sd_ok = sd_lhs >= sd_low and sd_lhs <= sd_high
        D = n0 * sy1 - n1 * sy0
        coef_ok = D * 10 >= 2325 * n0 * n1 and D * 10 <= 2335 * n0 * n1
        Rnum = n0 * n1 * Q - n0 * sy1 * sy1 - n1 * sy0 * sy0
        se_lhs = Rnum * n * 100
        se_factor = n0 * n0 * n1 * n1 * (n - 2)
        se_ok = (
            se_lhs >= 1185 * 1185 * se_factor
            and se_lhs <= 1195 * 1195 * se_factor
        )
        actual_flags = [
            True,
            mean_ok,
            mean_ok and sd_ok,
            mean_ok and sd_ok and coef_ok,
            mean_ok and sd_ok and coef_ok and se_ok,
        ]

    counts = [total, 0, 0, 0, 0]
    examples = [[], [], [], [], []]
    if total == 0:
        return [
            {
                "count": int(counts[i]),
                "examples": [],
                "actual": bool(actual_flags[i]),
            }
            for i in range(5)
        ]

    check_resources(started)
    for combo_no, comb in enumerate(itertools.combinations(range(m), 6)):
        if combo_no and (combo_no & 131071) == 0:
            check_resources(started)
        if len(examples[0]) < 3:
            examples[0].append(
                tuple(int(cand_lines[j]) for j in comb)
            )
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

        if S * 100 < mean_low or S * 100 > mean_high:
            continue
        lines = tuple(int(cand_lines[j]) for j in comb)
        counts[1] += 1
        if len(examples[1]) < 3:
            examples[1].append(lines)

        sd_lhs = (n * Q - S * S) * 10000
        if sd_lhs < sd_low or sd_lhs > sd_high:
            continue
        counts[2] += 1
        if len(examples[2]) < 3:
            examples[2].append(lines)

        D = n0 * sy1 - n1 * sy0
        if D * 10 < 2325 * n0 * n1 or D * 10 > 2335 * n0 * n1:
            continue
        counts[3] += 1
        if len(examples[3]) < 3:
            examples[3].append(lines)

        Rnum = n0 * n1 * Q - n0 * sy1 * sy1 - n1 * sy0 * sy0
        se_lhs = Rnum * n * 100
        se_factor = n0 * n0 * n1 * n1 * (n - 2)
        if (
            se_lhs < 1185 * 1185 * se_factor
            or se_lhs > 1195 * 1195 * se_factor
        ):
            continue
        counts[4] += 1
        if len(examples[4]) < 3:
            examples[4].append(lines)

    return [
        {
            "count": int(counts[i]),
            "examples": [
                [int(v) for v in tup] for tup in examples[i]
            ],
            "actual": bool(actual_flags[i]),
        }
        for i in range(5)
    ]


def main():
    started = time.monotonic()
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
    added = [
        rec
        for rec in diff_valid
        if rec["status2"] == 3 and rec["line"] not in s0_lines
    ]
    added.sort(key=lambda rec: rec["line"])
    added_lines = [int(rec["line"]) for rec in added]
    s1 = sorted(s0 + added, key=lambda rec: rec["line"])

    state = np.array([rec["state"] for rec in s1], dtype=np.int64)
    wage1 = np.array([rec["wage1"] for rec in s1], dtype=np.float64)
    fte1 = np.array([rec["fte1"] for rec in s1], dtype=np.float64)
    fte2 = np.array([rec["fte2"] for rec in s1], dtype=np.float64)
    if not np.all(np.isfinite(wage1)):
        raise RuntimeError("missing first-period wage in S1")
    y = fte2 - fte1
    g = np.where(
        state == 0,
        0.0,
        np.maximum(0.0, (5.05 - wage1) / wage1),
    )
    Ncol = state.astype(np.float64)
    chain = np.array([rec["chain"] for rec in s1], dtype=np.int64)
    co = np.array([rec["co_owned"] for rec in s1], dtype=np.float64)
    c2 = (chain == 2).astype(np.float64)
    c3 = (chain == 3).astype(np.float64)
    c4 = (chain == 4).astype(np.float64)
    southj = np.array([rec["southj"] for rec in s1], dtype=np.float64)
    centralj = np.array([rec["centralj"] for rec in s1], dtype=np.float64)
    pa1 = np.array([rec["pa1"] for rec in s1], dtype=np.float64)
    pa2 = np.array([rec["pa2"] for rec in s1], dtype=np.float64)

    idx = np.array([rec["line"] - 1 for rec in s1], dtype=np.int64)
    nrec = len(records)
    design = (
        g,
        Ncol,
        c2,
        c3,
        c4,
        co,
        southj,
        centralj,
        pa1,
        pa2,
    )
    models, rank_error = fit_models_s1(design, y, idx, nrec)

    filters = []
    if rank_error is None:
        filters = build_filters(records, s0, added_lines, started)

    result = {
        "indices": [int(rec["line"]) for rec in s1],
        "gbar": float(g[state == 1].mean()),
        "ybar": float(y.mean()),
        "ysd": float(np.std(y, ddof=1)),
        "models": models,
        "added": added_lines,
        "filters": filters,
    }
    audit.write_json("extra.json", result)

    if rank_error is not None:
        with open("error.json", "w", encoding="utf-8", newline="\n") as fh:
            json.dump(
                rank_error,
                fh,
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            )
            fh.write("\n")
        print(
            "RANK_DEFICIENT model {model_index} ({model}): "
            "rank {rank} < params {params}; stopped with "
            "{models_retained} models retained".format(**rank_error),
            file=sys.stderr,
        )
        return 3
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        receipt = {"error": "exception", "traceback": traceback.format_exc()}
        with open("error.json", "w", encoding="utf-8", newline="\n") as fh:
            json.dump(
                receipt,
                fh,
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            )
            fh.write("\n")
        traceback.print_exc()
        sys.exit(1)
