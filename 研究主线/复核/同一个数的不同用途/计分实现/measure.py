#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compute fixed model-comparison metrics and write result.json."""

import json
import math
import sys
from pathlib import Path

import numpy as np
import psutil


MODELS = ("dec", "qwen", "bloom", "smol")
LAYER_KEYS = {
    "dec": ("0", "1", "12", "24"),
    "qwen": ("0", "1", "12", "24"),
    "bloom": ("0", "1", "12", "24"),
    "smol": ("0", "1", "16", "32"),
}

AVAILABLE_MIN_BYTES = 1700 * 1024 * 1024
WORKING_SET_MAX_BYTES = 600 * 1024 * 1024
PROCESS = psutil.Process()


def check_memory():
    vm = psutil.virtual_memory()
    if vm.available < AVAILABLE_MIN_BYTES:
        raise RuntimeError(
            f"available memory {vm.available / (1024 * 1024):.1f} MiB is below 1700 MiB"
        )
    rss = PROCESS.memory_info().rss
    if rss > WORKING_SET_MAX_BYTES:
        raise RuntimeError(
            f"process working set {rss / (1024 * 1024):.1f} MiB exceeds 600 MiB"
        )


def parse_interval(ref, n, single=False):
    if not isinstance(ref, (list, tuple)) or len(ref) != 4:
        raise ValueError("each ref must contain four elements")
    lv = ref[2]
    hv = ref[3]
    if isinstance(lv, bool) or isinstance(hv, bool):
        raise ValueError("interval bounds must be numeric")
    if not isinstance(lv, (int, float)) or not isinstance(hv, (int, float)):
        raise ValueError("interval bounds must be numeric")
    lf = float(lv)
    hf = float(hv)
    if not (math.isfinite(lf) and math.isfinite(hf)):
        raise ValueError("interval bounds must be finite")
    if lf != int(lf) or hf != int(hf):
        raise ValueError("interval bounds must be integers")
    l = int(lf)
    h = int(hf)
    if not (0 <= l <= h <= n):
        raise ValueError(f"interval [{l}, {h}) outside length {n}")
    if single and h - l != 1:
        raise ValueError(f"colon interval must have length 1, got [{l}, {h})")
    return l, h


def best_nonidentity_assignment(X):
    """Exact maximum-weight assignment over the 9! permutations, excluding identity."""
    n = 9
    vals = [[float(X[i, j]) for j in range(n)] for i in range(n)]

    # State: (used_column_mask, has_left_diagonal) -> maximum partial sum.
    dp = {(0, 0): 0.0}
    parents = []
    for row in range(n):
        ndp = {}
        par = {}
        for (mask, left), value in dp.items():
            for col in range(n):
                bit = 1 << col
                if mask & bit:
                    continue
                nmask = mask | bit
                nleft = 1 if (left or (col != row)) else 0
                key = (nmask, nleft)
                cand = value + vals[row][col]
                if key not in ndp or cand > ndp[key]:
                    ndp[key] = cand
                    par[key] = (mask, left, col)
        dp = ndp
        parents.append(par)

    final_key = ((1 << n) - 1, 1)
    if final_key not in dp:
        raise RuntimeError("no non-identity permutation found")
    best_sum = float(dp[final_key])

    perm = [0] * n
    cur = final_key
    for row in range(n - 1, -1, -1):
        old_mask, old_left, col = parents[row][cur]
        perm[row] = int(col)
        cur = (old_mask, old_left)
    if cur != (0, 0):
        raise RuntimeError("failed to reconstruct optimal permutation")
    if perm == list(range(n)):
        raise RuntimeError("optimal permutation unexpectedly equals identity")
    return best_sum, perm


def compute_metrics(X):
    X = np.asarray(X, dtype=np.float64)
    if X.shape != (9, 9):
        raise ValueError("matrix must have shape 9x9")
    if not np.isfinite(X).all():
        raise ValueError("matrix contains a non-finite value")

    n = 9
    eps = 1e-8

    ranks = []
    for q in range(n):
        diag = float(X[q, q])
        count = 0
        for r in range(n):
            if r == q:
                continue
            if float(X[q, r]) >= diag - eps:
                count += 1
        ranks.append(1 + count)

    pair = []
    for q in range(n):
        for r in range(q + 1, n):
            value = (
                float(X[q, q])
                + float(X[r, r])
                - float(X[q, r])
                - float(X[r, q])
            )
            pair.append(value)

    best_sum, perm = best_nonidentity_assignment(X)
    diag_sum = 0.0
    for q in range(n):
        diag_sum += float(X[q, q])
    margin = diag_sum - best_sum

    return {
        "ranks": ranks,
        "pair": pair,
        "margin": margin,
        "perm": perm,
    }


def process_j(model_dir, layers, j):
    lp_tables = [np.zeros((19, 9, 3), dtype=np.float64) for _ in range(2)]
    ok_tables = [np.zeros((19, 9), dtype=np.int64) for _ in range(2)]

    h_mats = [
        {layer: np.zeros((9, 9), dtype=np.float64) for layer in layers}
        for _ in range(2)
    ]
    hc_mats = [
        {layer: np.zeros((9, 9), dtype=np.float64) for layer in layers}
        for _ in range(2)
    ]
    odd_saved = [
        {layer: None for layer in layers}
        for _ in range(2)
    ]

    for t in range(19):
        check_memory()

        idx = 19 * j + t
        json_path = model_dir / f"{idx:03d}.json"
        npz_path = model_dir / f"{idx:03d}.npz"
        if not json_path.is_file():
            raise FileNotFoundError(f"missing input file {json_path.name}")
        if not npz_path.is_file():
            raise FileNotFoundError(f"missing input file {npz_path.name}")

        with json_path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, dict) or "lp" not in data or "refs" not in data:
            raise ValueError(f"bad json structure in {json_path.name}")
        refs = data["refs"]
        lp_raw = data["lp"]
        del data

        if not isinstance(refs, list) or len(refs) != 81:
            raise ValueError(f"refs must be a list of 81 in {json_path.name}")
        if not isinstance(lp_raw, list):
            raise ValueError(f"lp must be a flat list in {json_path.name}")

        raw_lp = np.asarray(lp_raw, dtype=np.float64)
        del lp_raw
        if raw_lp.ndim != 1 or raw_lp.size == 0:
            raise ValueError(f"lp must be non-empty and 1-D in {json_path.name}")
        if not np.isfinite(raw_lp).all():
            raise ValueError(f"lp contains a non-finite value in {json_path.name}")
        n = int(raw_lp.size)

        colon_intervals = [[None for _ in range(9)] for _ in range(2)]
        for w in range(2):
            for q in range(9):
                base_index = 9 + (w * 9 + q) * 4
                for u in range(4):
                    if u == 0:
                        l, h = parse_interval(
                            refs[base_index + u], n, single=True
                        )
                        colon_intervals[w][q] = (l, h)
                    else:
                        l, h = parse_interval(
                            refs[base_index + u], n, single=False
                        )
                        seg_sum = float(
                            np.sum(raw_lp[l:h], dtype=np.float64)
                        )
                        if not math.isfinite(seg_sum):
                            raise ValueError(
                                f"non-finite option lp sum in {json_path.name}"
                            )
                        lp_tables[w][t, q, u - 1] = seg_sum
        del raw_lp, refs

        changed_i = -1 if t == 0 else (t - 1) // 2
        for w in range(2):
            table = lp_tables[w]
            for q in range(9):
                if t == 0:
                    correct = 1
                elif q != changed_i:
                    correct = 1
                else:
                    correct = 0 if (t % 2 == 1) else 2
                correct_value = float(table[t, q, correct])
                good = 1
                for c in range(3):
                    if c == correct:
                        continue
                    if not (correct_value - float(table[t, q, c]) > 1e-8):
                        good = 0
                        break
                ok_tables[w][t, q] = good

        check_memory()
        with np.load(npz_path, allow_pickle=False) as npz:
            available_keys = set(npz.files)
            for layer in layers:
                if layer not in available_keys:
                    raise KeyError(
                        f"missing layer key {layer!r} in {npz_path.name}"
                    )

            if t > 0:
                for layer in layers:
                    check_memory()
                    mat = npz[layer]
                    if not isinstance(mat, np.ndarray):
                        raise TypeError(
                            f"layer {layer!r} in {npz_path.name} is not an array"
                        )
                    if (
                        mat.ndim != 2
                        or int(mat.shape[0]) != n
                        or int(mat.shape[1]) <= 0
                    ):
                        raise ValueError(
                            f"layer {layer!r} in {npz_path.name} has shape "
                            f"{mat.shape}, expected ({n}, d)"
                        )
                    d = int(mat.shape[1])

                    vecs = np.empty((2, 9, d), dtype=np.float64)
                    for w in range(2):
                        for q in range(9):
                            l, h = colon_intervals[w][q]
                            picked = np.asarray(
                                mat[l:h, :], dtype=np.float64
                            )
                            if picked.shape != (1, d):
                                raise ValueError(
                                    f"bad colon slice in {npz_path.name}"
                                )
                            vecs[w, q, :] = picked[0]
                    del picked
                    del mat
                    check_memory()

                    if t % 2 == 1:
                        for w in range(2):
                            odd_saved[w][layer] = vecs[w].copy()
                    else:
                        i = (t - 1) // 2
                        for w in range(2):
                            odd = odd_saved[w][layer]
                            if odd is None:
                                raise RuntimeError("missing odd colon vectors")
                            if odd.shape != vecs[w].shape:
                                raise ValueError(
                                    "layer dimension mismatch between paired batches"
                                )
                            u_vecs = vecs[w] - odd
                            if not np.isfinite(u_vecs).all():
                                raise ValueError(
                                    "non-finite colon vector difference"
                                )

                            h_mats[w][layer][:, i] = np.sum(
                                u_vecs * u_vecs,
                                axis=1,
                                dtype=np.float64,
                            )

                            mean_vec = np.mean(
                                u_vecs, axis=0, keepdims=True
                            )
                            centered = u_vecs - mean_vec
                            hc_mats[w][layer][:, i] = np.sum(
                                centered * centered,
                                axis=1,
                                dtype=np.float64,
                            )
                            odd_saved[w][layer] = None
                    del vecs

    records = []
    for w in range(2):
        lp_table = lp_tables[w]
        lo = np.empty((9, 9), dtype=np.float64)
        hi = np.empty((9, 9), dtype=np.float64)
        D = np.empty((9, 9), dtype=np.float64)

        for q in range(9):
            for i in range(9):
                t_odd = 2 * i + 1
                t_even = 2 * i + 2

                first_odd = float(lp_table[t_odd, q, 0])
                mid_odd = float(lp_table[t_odd, q, 1])
                third_odd = float(lp_table[t_odd, q, 2])

                first_even = float(lp_table[t_even, q, 0])
                mid_even = float(lp_table[t_even, q, 1])
                third_even = float(lp_table[t_even, q, 2])

                lo[q, i] = first_odd - mid_odd
                hi[q, i] = third_even - mid_even

                # D is s(0.09 version) - s(0.07 version), where
                # s is third option minus first option.
                s_07 = third_odd - first_odd
                s_09 = third_even - first_even
                D[q, i] = s_09 - s_07

        Dc = D - np.mean(D, axis=0, keepdims=True)

        matrix_arrays = {
            "lo": lo,
            "hi": hi,
            "D": D,
            "Dc": Dc,
        }
        for layer in layers:
            matrix_arrays["h" + layer] = h_mats[w][layer]
            matrix_arrays["h" + layer + "c"] = hc_mats[w][layer]

        matrices_plain = {}
        metrics = {}
        for key, mat in matrix_arrays.items():
            mat64 = np.asarray(mat, dtype=np.float64)
            if mat64.shape != (9, 9) or not np.isfinite(mat64).all():
                raise ValueError(f"bad matrix {key!r}")
            matrices_plain[key] = mat64.tolist()
            metrics[key] = compute_metrics(mat64)

        records.append(
            {
                "lp": lp_tables[w].tolist(),
                "ok": ok_tables[w].tolist(),
                "matrices": matrices_plain,
                "metrics": metrics,
            }
        )

    return records


def validate_result(obj):
    if isinstance(obj, (np.ndarray, np.generic)):
        raise TypeError("numpy object found in output")
    if obj is None or isinstance(obj, str) or isinstance(obj, bool):
        return
    if isinstance(obj, int):
        return
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError("non-finite value in output")
        return
    if isinstance(obj, list):
        for item in obj:
            validate_result(item)
        return
    if isinstance(obj, dict):
        for key, value in obj.items():
            if not isinstance(key, str):
                raise TypeError("non-string key in output")
            validate_result(value)
        return
    raise TypeError(f"unsupported output type {type(obj).__name__}")


def main():
    check_memory()
    root = Path(__file__).resolve().parent
    result = {}

    for model in MODELS:
        check_memory()
        layers = LAYER_KEYS[model]
        model_dir = root / model
        model_result = {}

        for j in (0, 1):
            check_memory()
            records = process_j(model_dir, layers, j)
            model_result[str(j)] = {
                "0": records[0],
                "1": records[1],
            }

        result[model] = model_result

    check_memory()
    validate_result(result)

    out_path = root / "result.json"
    with out_path.open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(
            result,
            fh,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        )
    print("result.json")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
