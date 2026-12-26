import json
import math

import numpy as np
from scipy.optimize import linear_sum_assignment


def analyze_table(raw):
    a = np.asarray(raw, dtype=np.float64)
    n = a.shape[0]
    diag = np.diag(a)

    diag_sum = 0.0
    for i in range(n):
        diag_sum += float(diag[i])

    size = 1 << n
    popcount = [0] * size
    for mask in range(1, size):
        popcount[mask] = popcount[mask >> 1] + (mask & 1)

    neg_inf = -math.inf
    dp = [neg_inf] * size
    dp[0] = 0.0
    for mask in range(size):
        cur = dp[mask]
        if cur == neg_inf:
            continue
        row = popcount[mask]
        if row >= n:
            continue
        row_values = a[row]
        for col in range(n):
            if col == row:
                continue
            bit = 1 << col
            if mask & bit:
                continue
            candidate = cur + float(row_values[col])
            next_mask = mask | bit
            if candidate > dp[next_mask]:
                dp[next_mask] = candidate

    best_non_original = dp[size - 1]
    gap = diag_sum - best_non_original

    top = 0
    for i in range(n):
        diagonal_value = float(a[i, i])
        is_strictly_largest = True
        for j in range(n):
            if j == i:
                continue
            if not (diagonal_value - float(a[i, j]) > 1e-8):
                is_strictly_largest = False
                break
        if is_strictly_largest:
            top += 1

    unique_values = sorted(set(value for row in raw for value in row))
    thresholds = []
    first = None

    for threshold_value in unique_values[:-1]:
        t = float(threshold_value)
        diag_count = int(np.count_nonzero(diag > t))
        above = (a > t).astype(np.float64)
        rows, cols = linear_sum_assignment(-above)
        perm = [0] * n
        for r, c in zip(rows.tolist(), cols.tolist()):
            perm[int(r)] = int(c)
        max_count = sum(1 for i in range(n) if above[i, perm[i]] > 0.5)
        thresholds.append([threshold_value, diag_count, max_count])
        if first is None and max_count > diag_count:
            first = {"t": threshold_value, "perm": perm}

    return {
        "gap": float(gap),
        "top": int(top),
        "thresholds": thresholds,
        "first": first,
    }


def main():
    with open("result.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    models = ("qwen", "dec", "bloom", "smol")
    bits = ("0", "1")
    result = {}

    for model in models:
        for e in bits:
            for b in bits:
                for w in bits:
                    raw = data[model][e][b][w]["p"]["B"]
                    result[f"{model}:{e}:{b}:{w}"] = analyze_table(raw)

    with open("ordinal.json", "w", encoding="utf-8") as f:
        json.dump(
            result,
            f,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        )


if __name__ == "__main__":
    main()
