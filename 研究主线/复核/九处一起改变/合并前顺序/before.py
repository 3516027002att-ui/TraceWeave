import os

for _thread_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[_thread_var] = "1"

import json
import math

import numpy as np
import psutil
from scipy.optimize import linear_sum_assignment


PROCESS_LIMIT = 420 * 1024 * 1024
AVAILABLE_LIMIT = 2700 * 1024 * 1024
MODELS = ("qwen", "dec", "bloom", "smol")
BITS = ("0", "1")

_process = psutil.Process()


def guard():
    if _process.memory_info().rss >= PROCESS_LIMIT:
        raise MemoryError("process working set is not below 420 MiB")
    if psutil.virtual_memory().available < AVAILABLE_LIMIT:
        raise MemoryError("system available memory is below 2700 MiB")


guard()
with open("meta.json", "r", encoding="utf-8") as fh:
    meta = json.load(fh)
with open("result.json", "r", encoding="utf-8") as fh:
    result = json.load(fh)
guard()

z = np.asarray(meta["z"], dtype=np.int64)
files = meta["files"]
if z.ndim != 2 or z.shape[1] != 9:
    raise ValueError("meta z has an unexpected shape")

A_by_eb = {}
for e in BITS:
    for b in BITS:
        A = np.empty((12, 9), dtype=np.int64)
        sign = (-1) ** int(b)
        for t in range(12):
            address = "new/%03d" % (int(e) * 24 + int(b) * 12 + t)
            hits = [h for h, names in enumerate(files) if address in names]
            if len(hits) != 1:
                raise ValueError("address %s matched %d entries" % (address, len(hits)))
            h = hits[0]
            row = np.asarray(z[h], dtype=np.int64)
            if row.shape != (9,):
                raise ValueError("meta z row has an unexpected shape")
            A[t, :] = (row * sign + 1) // 2
        if not np.all(A.sum(axis=1) == 3):
            raise ValueError("A row sums are not all 3")
        if not np.all(A.sum(axis=0) == 4):
            raise ValueError("A column sums are not all 4")
        A_by_eb[(e, b)] = A

output = {}
for model in MODELS:
    for e in BITS:
        for b in BITS:
            A = A_by_eb[(e, b)]
            for w in BITS:
                guard()
                key = "%s:%s:%s:%s" % (model, e, b, w)
                layer = result[model][e][b][w]["p"]
                X = np.asarray(layer["S"], dtype=np.float64)
                B = np.asarray(layer["B"], dtype=np.float64)
                if X.shape != (12, 9) or B.shape != (9, 9):
                    raise ValueError("unexpected X or B shape for %s" % key)
                if not np.all(np.isfinite(X)) or not np.all(np.isfinite(B)):
                    raise ValueError("non-finite X or B for %s" % key)

                check = (X.T @ A - X.sum(axis=0)[:, None] / 3.0) / 3.0
                if not np.allclose(check, B, rtol=0.0, atol=1e-9):
                    raise ValueError("projection mismatch for %s" % key)

                values = np.unique(X)
                thresholds = values[:-1]

                threshold_rows = []
                first = None
                row_ok = [True] * 9

                for s in thresholds:
                    guard()
                    mask = (X > s).astype(np.int64)
                    D = mask.T @ A

                    original_sum = int(np.trace(D))
                    row_ind, col_ind = linear_sum_assignment(-D)
                    best_sum = int(D[row_ind, col_ind].sum())

                    t = float(s)
                    if not math.isfinite(t):
                        raise ValueError("non-finite threshold for %s" % key)
                    threshold_rows.append([t, original_sum, best_sum])

                    if first is None and best_sum > original_sum:
                        perm = [0] * 9
                        for r, c in zip(row_ind.tolist(), col_ind.tolist()):
                            perm[int(r)] = int(c)
                        if sorted(perm) != list(range(9)):
                            raise ValueError("invalid witness permutation for %s" % key)
                        first = {"t": t, "perm": perm}

                    row_max = D.max(axis=1)
                    for i in range(9):
                        if D[i, i] != row_max[i]:
                            row_ok[i] = False

                output[key] = {
                    "thresholds": threshold_rows,
                    "first": first,
                    "row": row_ok,
                }

guard()
with open("before.json", "w", encoding="utf-8") as fh:
    json.dump(output, fh, ensure_ascii=False, allow_nan=False, indent=2)
    fh.write("\n")
