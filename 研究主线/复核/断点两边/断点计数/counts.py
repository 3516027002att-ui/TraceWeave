import bisect
import json
import math

import numpy as np
import pandas as pd


INPUT = "hansen_dwi.dta"
OUTPUT = "counts.json"

LEFT_TARGETS = [12499, 15286, 15865]
RIGHT_TARGETS = [18585, 86534, 127204]


def recover_thousandths(series):
    x = series.to_numpy(dtype=np.float64, copy=True)
    scaled = x * 1000.0
    out = np.full(scaled.shape, np.nan, dtype=np.float64)
    finite = np.isfinite(scaled)
    vals = scaled[finite]
    out[finite] = np.sign(vals) * np.floor(np.abs(vals) + 0.5)
    return out


def build_side(k, side):
    finite = np.isfinite(k)
    if side == "left":
        mask = finite & (k < 80.0)
        uniq, counts = np.unique(k[mask], return_counts=True)
        uniq = uniq[::-1]
        counts = counts[::-1]
    else:
        mask = finite & (k >= 80.0)
        uniq, counts = np.unique(k[mask], return_counts=True)

    ks = uniq.astype(np.int64)
    counts = counts.astype(np.int64)
    cum = np.cumsum(counts, dtype=np.int64)
    ge150 = np.cumsum(
        np.where(ks >= 150, counts, 0).astype(np.int64), dtype=np.int64
    )
    return ks, counts, cum, ge150


def make_rows(ks, counts, cum, ge150, targets):
    rows = []
    total = int(cum[-1]) if len(cum) else 0
    cum_list = [int(v) for v in cum]

    for target in targets:
        target = int(target)
        pos = bisect.bisect_left(cum_list, target)

        if pos < len(cum_list) and cum_list[pos] == target:
            i = pos
            last_k = int(ks[i])
            before = int(cum[i - 1]) if i > 0 else 0
            after = int(cum[i])
            if i + 1 < len(cum_list):
                next_k = int(ks[i + 1])
                next_after = int(cum[i + 1])
            else:
                next_k = None
                next_after = None
            ge_after = int(ge150[i])
        elif pos == 0:
            last_k = None
            next_k = int(ks[0]) if len(ks) else None
            before = 0
            after = 0
            next_after = int(cum[0]) if len(cum) else None
            ge_after = 0
        elif pos >= len(cum_list):
            i = len(cum_list) - 1
            last_k = int(ks[i])
            next_k = None
            before = int(cum[i - 1]) if i > 0 else 0
            after = int(cum[i])
            next_after = None
            ge_after = int(ge150[i])
        else:
            i = pos
            j = i - 1
            last_k = int(ks[j])
            next_k = int(ks[i])
            before = int(cum[j - 1]) if j > 0 else 0
            after = int(cum[j])
            next_after = int(cum[i])
            ge_after = int(ge150[j])

        rows.append(
            [
                target,
                last_k,
                next_k,
                before,
                after,
                next_after,
                ge_after,
            ]
        )

    return rows, total


def main():
    df = pd.read_stata(INPUT, convert_categoricals=False)
    n = int(len(df))

    k = recover_thousandths(df["bac1"])
    alcohol1 = df["Alcohol1"].to_numpy(dtype=np.float64, copy=True)
    equal = int(
        np.count_nonzero(
            np.isfinite(k) & np.isfinite(alcohol1) & (k == alcohol1)
        )
    )

    left_ks, left_counts, left_cum, left_ge150 = build_side(k, "left")
    right_ks, right_counts, right_cum, right_ge150 = build_side(k, "right")

    left, _ = make_rows(
        left_ks, left_counts, left_cum, left_ge150, LEFT_TARGETS
    )
    right, _ = make_rows(
        right_ks, right_counts, right_cum, right_ge150, RIGHT_TARGETS
    )

    finite_k = np.isfinite(k)
    capacity = int(np.count_nonzero(finite_k & (k >= 80.0) & (k < 150.0)))
    above = int(np.count_nonzero(finite_k & (k >= 150.0)))

    k2 = recover_thousandths(df["bac2"])
    actual = df["recidivism"].to_numpy(dtype=np.float64, copy=True)
    valid = np.isfinite(actual) & np.isfinite(k2)
    pred = k2 >= 80.0

    actual0 = valid & (actual == 0.0)
    actual1 = valid & (actual == 1.0)
    cross = [
        [
            int(np.count_nonzero(actual0 & ~pred)),
            int(np.count_nonzero(actual0 & pred)),
        ],
        [
            int(np.count_nonzero(actual1 & ~pred)),
            int(np.count_nonzero(actual1 & pred)),
        ],
    ]

    result = {
        "n": n,
        "equal": equal,
        "left": left,
        "right": right,
        "capacity": capacity,
        "above": above,
        "cross": cross,
    }

    with open(OUTPUT, "w", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, ensure_ascii=False, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
