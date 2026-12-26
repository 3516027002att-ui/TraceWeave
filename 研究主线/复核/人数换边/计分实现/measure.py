#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os

# Keep the whole run single-threaded, including NumPy/BLAS helpers.
for _thread_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[_thread_var] = "1"

import gc
import json
import sys

import numpy as np
import psutil


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULT_NAME = "result.json"
MODELS = ("dec", "qwen", "bloom", "smol")

LAYER_KEYS = {
    "dec": ("0", "1", "12", "24"),
    "qwen": ("0", "1", "12", "24"),
    "bloom": ("0", "1", "12", "24"),
    "smol": ("0", "1", "16", "32"),
}

# Unordered single-bit-flip edges, lexicographic by [i, z].
EDGES = sorted(
    [i, z]
    for i in range(8)
    for z in range(i + 1, 8)
    if (lambda x: x != 0 and (x & (x - 1)) == 0)(i ^ z)
)

MIN_AVAILABLE_BYTES = 1700 * 1024 * 1024


def check_available_memory():
    if psutil.virtual_memory().available < MIN_AVAILABLE_BYTES:
        raise SystemExit(1)


def make_groups():
    scales = {}
    for scale in range(3):
        lo = 6 * scale
        b_lo = list(range(lo, lo + 6))
        b_hi = list(range(18 + lo, 18 + lo + 6))
        scales[scale] = sorted(b_lo + b_hi)

    return {
        "all": list(range(36)),
        "s0": scales[0],
        "s1": scales[1],
        "s2": scales[2],
        "train": sorted(scales[0] + scales[1]),
        "w0": list(range(18)),
        "w1": list(range(18, 36)),
    }


GROUPS = make_groups()


def make_edge_masks():
    """For every edge (i,z), build 256-entry masks for strict-comparison errors.

    A mask entry is 1 when that candidate y has a conflict for this edge.
    """
    ys = np.arange(256, dtype=np.uint16)
    masks = []
    for i, z in EDGES:
        i_pos = ((ys >> i) & 1).astype(np.bool_)
        z_pos = ((ys >> z) & 1).astype(np.bool_)
        cut = np.logical_xor(i_pos, z_pos)
        # If s_i > s_z: conflict when i is negative (z is the positive end).
        conflict_ineg = np.logical_and(cut, np.logical_not(i_pos))
        # If s_i < s_z: conflict when i is positive.
        conflict_ipos = np.logical_and(cut, i_pos)
        masks.append(
            (
                cut.astype(np.int64),
                conflict_ipos.astype(np.int64),
                conflict_ineg.astype(np.int64),
            )
        )
    return masks


EDGE_MASKS = make_edge_masks()


def ref_lh(ref):
    return int(ref[-2]), int(ref[-1])


def process_model(model):
    check_available_memory()

    layer_keys = LAYER_KEYS[model]
    model_dir = os.path.join(BASE_DIR, model)

    scores = np.zeros((36, 3, 8), dtype=np.float64)
    score_fill = np.zeros((36, 3, 8), dtype=np.uint8)

    p_dist = np.zeros((36, 3, 12), dtype=np.float64)
    layer_dist = {
        layer: np.zeros((36, 3, 12), dtype=np.float64) for layer in layer_keys
    }

    for b in range(18):
        check_available_memory()
        vecs = None

        for r in (0, 1):
            file_no = 2 * b + r
            stem = os.path.join(model_dir, f"{file_no:03d}")
            json_path = stem + ".json"
            npz_path = stem + ".npz"

            with open(json_path, "r", encoding="utf-8") as fh:
                data = json.load(fh)

            lp = data["lp"]
            refs = data["refs"]
            if len(refs) != 72:
                raise ValueError(f"{json_path}: expected 72 refs, got {len(refs)}")

            lp_arr = np.asarray(lp, dtype=np.float64)
            positions = []

            for c in (0, 1):
                for m in (0, 1):
                    for q in range(6):
                        base = ((c * 2 + m) * 6 + q) * 3
                        ref0 = refs[base]
                        ref1 = refs[base + 1]
                        ref2 = refs[base + 2]

                        l0, h0 = ref_lh(ref0)
                        l1, h1 = ref_lh(ref1)
                        l2, h2 = ref_lh(ref2)
                        if h0 - l0 != 1:
                            raise ValueError(
                                f"{json_path}: u=0 segment is not one token"
                            )

                        yes_sum = float(np.sum(lp_arr[l1:h1], dtype=np.float64))
                        no_sum = float(np.sum(lp_arr[l2:h2], dtype=np.float64))
                        score = yes_sum - no_sum

                        g = 18 * (q // 3) + b
                        t = q % 3
                        i = 4 * c + 2 * m + r

                        scores[g, t, i] = score
                        score_fill[g, t, i] += 1
                        positions.append((q, i, l0))

            del data, lp, refs, lp_arr

            pos_rows = [item[2] for item in positions]
            check_available_memory()

            with np.load(npz_path) as npz:
                for layer in layer_keys:
                    check_available_memory()
                    arr = npz[layer]
                    if vecs is None:
                        d = int(arr.shape[1])
                        vecs = {
                            lk: np.empty((6, 8, d), dtype=np.float64)
                            for lk in layer_keys
                        }
                    selected = np.asarray(arr[pos_rows], dtype=np.float64)
                    for k, (q, i, _l0) in enumerate(positions):
                        vecs[layer][q, i, :] = selected[k]
                    del arr, selected

            del positions, pos_rows
            gc.collect()

        # Both r=0 and r=1 are available now: form all 12 edge distances.
        for q in range(6):
            g = 18 * (q // 3) + b
            t = q % 3
            for e, (i, z) in enumerate(EDGES):
                si = float(scores[g, t, i])
                sz = float(scores[g, t, z])
                p_dist[g, t, e] = abs(si - sz)
                for layer in layer_keys:
                    diff = vecs[layer][q, i] - vecs[layer][q, z]
                    layer_dist[layer][g, t, e] = float(np.linalg.norm(diff))

        del vecs
        gc.collect()

    if not np.all(score_fill == 1):
        raise ValueError(f"{model}: score slots were not filled exactly once")

    if not np.isfinite(scores).all():
        raise ValueError(f"{model}: non-finite score encountered")
    if not np.isfinite(p_dist).all():
        raise ValueError(f"{model}: non-finite p distance encountered")
    for layer in layer_keys:
        if not np.isfinite(layer_dist[layer]).all():
            raise ValueError(f"{model}: non-finite {layer} distance encountered")

    group_errors = {}
    groups_out = {}

    for group_name, glist in GROUPS.items():
        errors = np.zeros((3, 256), dtype=np.int64)

        for t in range(3):
            row = errors[t]
            for g in glist:
                s = scores[g, t]
                for e, (i, z) in enumerate(EDGES):
                    si = float(s[i])
                    sz = float(s[z])
                    cut_mask, ipos_mask, ineg_mask = EDGE_MASKS[e]
                    if si > sz:
                        row += ineg_mask
                    elif si < sz:
                        row += ipos_mask
                    else:
                        row += cut_mask

        allowed = []
        best = []
        for t in range(3):
            row = errors[t]
            allowed.append(np.flatnonzero(row == 0).astype(np.int64).tolist())
            middle = row[1:255]
            min_middle = int(middle.min())
            best.append(
                (np.flatnonzero(middle == min_middle) + 1)
                .astype(np.int64)
                .tolist()
            )

        groups_out[group_name] = {
            "errors": errors.tolist(),
            "allowed": allowed,
            "best": best,
        }
        group_errors[group_name] = errors

    joint_out = {}
    for group_name in ("all", "train", "s2"):
        joint_out[group_name] = compute_joint(group_errors[group_name])

    distance_out = {"p": p_dist.tolist()}
    for layer in layer_keys:
        distance_out[layer] = layer_dist[layer].tolist()

    record = {
        "scores": scores.tolist(),
        "edges": [list(edge) for edge in EDGES],
        "distance": distance_out,
        "groups": groups_out,
        "joint": joint_out,
    }

    del scores, p_dist, layer_dist, group_errors, groups_out, joint_out
    gc.collect()
    return record


def compute_joint(errors):
    """Enumerate the three states of each of the eight vertices directly.

    State 0: outside C; state 1: in B; state 2: in D (where D = C \\ B).
    Consequently B is a subset of C, D is C minus B, all three state classes
    must be nonempty (B != empty, D != empty, C != all vertices).
    B, C, D are emitted as 8-bit masks (same bit order as candidate y).
    """
    e0 = errors[0]
    e1 = errors[1]
    e2 = errors[2]

    minimum = None
    optimal = []

    for code in range(3 ** 8):
        x = code
        b_mask = 0
        c_mask = 0
        d_mask = 0
        seen = 0

        for i in range(8):
            state = x % 3
            x //= 3
            if state == 0:
                seen |= 1
            elif state == 1:
                bit = 1 << i
                b_mask |= bit
                c_mask |= bit
                seen |= 2
            else:
                bit = 1 << i
                c_mask |= bit
                d_mask |= bit
                seen |= 4

        if seen != 7:
            continue

        total = int(e0[b_mask] + e1[c_mask] + e2[d_mask])
        triple = [b_mask, c_mask, d_mask]

        if minimum is None or total < minimum:
            minimum = total
            optimal = [triple]
        elif total == minimum:
            optimal.append(triple)

    optimal.sort()
    return {
        "minimum": int(minimum),
        "count": len(optimal),
        "first": optimal[0],
        "optimal": optimal,
    }


def main():
    check_available_memory()

    result = {}
    for model in MODELS:
        result[model] = process_model(model)

    check_available_memory()

    text = json.dumps(
        result,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )

    result_path = os.path.join(BASE_DIR, RESULT_NAME)
    with open(result_path, "x", encoding="utf-8", newline="") as fh:
        fh.write(text)

    print(RESULT_NAME)


if __name__ == "__main__":
    main()
