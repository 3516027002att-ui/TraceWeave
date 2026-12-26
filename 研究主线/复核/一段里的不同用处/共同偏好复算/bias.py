import os

for _thread_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[_thread_var] = "1"

import json
import math
import sys
import time
from collections import defaultdict

import numpy as np
import psutil
from scipy.optimize import linear_sum_assignment


MAX_RSS = 430 * 1024 * 1024
MIN_AVAILABLE = 2800 * 1024 * 1024
TIME_LIMIT = 20 * 60
START_TIME = time.monotonic()
PROCESS = psutil.Process()


def check_limits():
    if time.monotonic() - START_TIME >= TIME_LIMIT:
        raise TimeoutError("time limit exceeded")
    rss = PROCESS.memory_info().rss
    if rss >= MAX_RSS:
        raise MemoryError(f"process memory limit exceeded: {rss} bytes")
    available = psutil.virtual_memory().available
    if available <= MIN_AVAILABLE:
        raise MemoryError(f"available memory too low: {available} bytes")


def assignment_opt(score_matrix, rows, cols):
    mat = score_matrix[np.ix_(rows, cols)]
    row_ind, col_ind = linear_sum_assignment(-mat)
    return float(mat[row_ind, col_ind].sum())


def main():
    check_limits()

    with open("answers.json", "r", encoding="utf-8") as f:
        answers = json.load(f)

    methods = (
        ("T", "T"),
        ("Tqwen0", "Tqwen0"),
        ("Tqwen12", "Tqwen12"),
    )
    result = []

    with np.load("scores.npz") as scores:
        for article, info in answers.items():
            check_limits()
            m = info["m"]
            slots = info["slots"]
            n_rows = len(slots)

            matrices = []
            for label, suffix in methods:
                key = f"{article}_b_{suffix}"
                score = np.asarray(scores[key], dtype=np.float64)
                if score.shape != (n_rows, m):
                    raise ValueError(
                        f"shape mismatch for {key}: {score.shape} != {(n_rows, m)}"
                    )
                if not np.all(np.isfinite(score)):
                    raise ValueError(f"non-finite score in {key}")
                full_mean = score.mean(axis=0)
                matrices.append((label, score, full_mean))

            groups = defaultdict(list)
            for row_index, slot in enumerate(slots):
                p = slot["p"]
                j = slot["j"]
                groups[p].append((row_index, j))

            valid_ps = [
                p
                for p in groups
                if isinstance(p, int) and not isinstance(p, bool) and p >= 0
            ]
            for p in sorted(valid_ps):
                check_limits()
                pairs = groups[p]
                js = [j for _, j in pairs]
                if len(js) < 2:
                    continue
                if any(
                    not (
                        isinstance(j, int)
                        and not isinstance(j, bool)
                        and 0 <= j < m
                    )
                    for j in js
                ):
                    continue
                distinct = sorted(set(js))
                if len(distinct) < 2:
                    continue

                paragraph_rows = [row_index for row_index, _ in pairs]
                local_matrices = []
                for label, score, full_mean in matrices:
                    orig = score[paragraph_rows]
                    full = orig - full_mean[None, :]
                    para = orig - orig.mean(axis=0)[None, :]
                    local_matrices.append((label, (orig, full, para)))

                for local_i in range(len(pairs)):
                    check_limits()
                    global_i = paragraph_rows[local_i]
                    a = js[local_i]
                    other_bs = [b for b in distinct if b != a]
                    remaining = [
                        local_j for local_j in range(len(pairs)) if local_j != local_i
                    ]

                    cols_removed_a = list(js)
                    cols_removed_a.remove(a)
                    cols_removed_b = {}
                    for b in other_bs:
                        cols_b = list(js)
                        cols_b.remove(b)
                        cols_removed_b[b] = cols_b

                    for label, variants in local_matrices:
                        for b in other_bs:
                            check_limits()
                            triples = []
                            g_values = []
                            for variant_matrix in variants:
                                d = float(
                                    variant_matrix[local_i, a]
                                    - variant_matrix[local_i, b]
                                )
                                opt_a = assignment_opt(
                                    variant_matrix, remaining, cols_removed_a
                                )
                                opt_b = assignment_opt(
                                    variant_matrix, remaining, cols_removed_b[b]
                                )
                                e = opt_a - opt_b
                                g = d + e
                                if not (
                                    math.isfinite(d)
                                    and math.isfinite(e)
                                    and math.isfinite(g)
                                ):
                                    raise ValueError(
                                        f"non-finite result for {article} p={p} row={global_i} method={label} a={a} b={b}"
                                    )
                                triples.append([d, e, g])
                                g_values.append(g)
                            if max(g_values) - min(g_values) > 1e-12:
                                raise ValueError(
                                    f"g invariance check failed for {article} p={p} row={global_i} method={label} a={a} b={b}"
                                )
                            result.append(
                                [
                                    article,
                                    p,
                                    global_i,
                                    label,
                                    a,
                                    b,
                                    triples[0],
                                    triples[1],
                                    triples[2],
                                ]
                            )

    payload = json.dumps(
        result,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )
    check_limits()
    with open("bias.json", "x", encoding="utf-8", newline="\n") as f:
        f.write(payload)

    return len(result)


if __name__ == "__main__":
    try:
        completion_count = main()
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
    print(completion_count)
