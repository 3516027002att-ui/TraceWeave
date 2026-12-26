import json
import os


for _thread_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
    "GOTO_NUM_THREADS",
):
    os.environ[_thread_var] = "1"

import psutil


_MIB = 1024 * 1024
_MAX_WORKING_SET = 380 * _MIB
_MIN_AVAILABLE = 2700 * _MIB
_PROCESS = psutil.Process()


def _guard():
    if psutil.virtual_memory().available < _MIN_AVAILABLE:
        raise SystemExit(1)
    memory = _PROCESS.memory_info()
    working_set = getattr(memory, "wset", memory.rss)
    if working_set > _MAX_WORKING_SET or memory.rss > _MAX_WORKING_SET:
        raise SystemExit(1)


_guard()

import numpy as np
from scipy.optimize import linear_sum_assignment

_guard()


def _best_assignment(table, banned):
    n = table.shape[0]
    low = float(np.min(table))
    high = float(np.max(table))
    span = high - low
    margin = max(1.0, span)
    forbidden = low - (n + 1) * margin - 1.0

    invalid_upper = forbidden + (n - 1) * high
    valid_lower = n * low
    if np.isfinite(forbidden) and np.isfinite(invalid_upper) and invalid_upper < valid_lower:
        cost = table.copy()
        cost[banned, banned] = forbidden
    else:
        scale = float(np.max(np.abs(table)))
        if not np.isfinite(scale) or scale == 0.0:
            cost = np.zeros_like(table)
        else:
            cost = table / scale
        cost[banned, banned] = -2.0 * n - 2.0

    rows, cols = linear_sum_assignment(cost, maximize=True)
    permutation = [0] * n
    for row, col in zip(rows, cols):
        permutation[int(row)] = int(col)

    if permutation[banned] == banned:
        raise RuntimeError("forbidden assignment selected")

    score = float(sum(float(table[row, permutation[row]]) for row in range(n)))
    return permutation, score


def main():
    _guard()
    with open("result.json", "r", encoding="utf-8") as source:
        tables = json.load(source)

    output = {}
    for model in ("qwen", "dec", "bloom", "smol"):
        for e in ("0", "1"):
            for b in ("0", "1"):
                for w in ("0", "1"):
                    _guard()
                    raw_table = tables[model][e][b][w]["p"]["B"]
                    table = np.asarray(raw_table, dtype=np.float64)
                    if table.shape != (9, 9):
                        raise ValueError("table must be 9x9")
                    if not np.isfinite(table).all():
                        raise ValueError("table entries must be finite")

                    perms = []
                    values = []
                    for banned in range(9):
                        _guard()
                        permutation, score = _best_assignment(table, banned)
                        perms.append(permutation)
                        values.append(score)

                    original = float(
                        sum(float(table[i, i]) for i in range(9))
                    )
                    gap = float(original - max(values))
                    key = f"{model}:{e}:{b}:{w}"
                    output[key] = {
                        "gap": gap,
                        "perms": perms,
                        "values": values,
                    }

    _guard()
    with open("fixed.json", "w", encoding="utf-8") as target:
        json.dump(
            output,
            target,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        )


if __name__ == "__main__":
    main()
