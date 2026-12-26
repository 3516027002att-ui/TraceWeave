import os

# Keep all numerical work single-threaded before NumPy is imported.
for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_var] = "1"

import itertools
import json
import re

import numpy as np


MODELS = ("dec", "qwen", "bloom", "smol")
LAYER_ORDER_CONDITIONS = ("all", "even", "odd")
WRITINGS = ("direct", "resp")
COLOR_INDEX = {"red": 0, "green": 1, "yellow": 2}
PANEL_INDEX = {"a": 0, "b": 1, "c": 2}
PANEL_CLAUSE_RE = re.compile(r"In panel \(([abc])\),\s*(.*?)\.", re.DOTALL)
COLOR_RE = re.compile(r"\b(red|green|yellow)\b")
THRESHOLD = 1e-4
DENOM_EPS = 1e-12
PERMS = tuple(itertools.permutations(range(3)))
PERM_TO_INDEX = {perm: idx for idx, perm in enumerate(PERMS)}


def parse_inputs(path):
    with open(path, "r", encoding="utf-8") as f:
        entries = json.load(f)

    if len(entries) != 288:
        raise ValueError(f"expected 288 segments in inputs.json, got {len(entries)}")

    presence_list = []
    missing_list = []
    parity_list = []
    writing_list = []

    for seg_idx, entry in enumerate(entries):
        body = entry["body"]
        clauses = list(PANEL_CLAUSE_RE.finditer(body))
        if len(clauses) != 3:
            raise ValueError(f"segment {seg_idx}: expected 3 panel clauses, got {len(clauses)}")

        present = np.zeros((3, 3), dtype=bool)
        seen_panels = set()

        for match in clauses:
            panel = PANEL_INDEX[match.group(1)]
            if panel in seen_panels:
                raise ValueError(f"segment {seg_idx}: duplicate panel {match.group(1)}")
            seen_panels.add(panel)

            clause = match.group(2)
            colors_found = [COLOR_INDEX[c] for c in COLOR_RE.findall(clause)]
            colors_unique = sorted(set(colors_found))
            if len(colors_unique) != 2:
                raise ValueError(
                    f"segment {seg_idx}: panel {match.group(1)} mentions colors {colors_unique}"
                )
            for color in colors_unique:
                present[panel, color] = True

        if seen_panels != {0, 1, 2}:
            raise ValueError(f"segment {seg_idx}: missing panel clause")
        if not np.all(present.sum(axis=1) == 2) or not np.all(present.sum(axis=0) == 2):
            raise ValueError(f"segment {seg_idx}: presence matrix is not a complement of a permutation")

        missing = []
        for panel in range(3):
            missing_cols = np.flatnonzero(~present[panel])
            if missing_cols.size != 1:
                raise ValueError(f"segment {seg_idx}: panel {panel} does not have one missing color")
            missing.append(int(missing_cols[0]))
        if sorted(missing) != [0, 1, 2]:
            raise ValueError(f"segment {seg_idx}: missing colors are not a permutation")

        inversions = sum(
            1
            for i in range(3)
            for j in range(i + 1, 3)
            if missing[i] > missing[j]
        )
        parity = inversions % 2
        writing = "resp" if "respectively" in body else "direct"

        presence_list.append(present)
        missing_list.append(missing)
        parity_list.append(parity)
        writing_list.append(writing)

    presence = np.asarray(presence_list, dtype=bool)
    missing = np.asarray(missing_list, dtype=np.int64)
    parity = np.asarray(parity_list, dtype=np.int64)
    writing = np.asarray(writing_list)

    for name in WRITINGS:
        idx = writing == name
        if int(idx.sum()) != 144:
            raise ValueError(f"writing {name}: expected 144 segments, got {int(idx.sum())}")
        for p in (0, 1):
            if int(np.sum(idx & (parity == p))) != 72:
                raise ValueError(f"writing {name}: expected 72 parity-{p} segments")

    return presence, missing, parity, writing


def layer_keys_for_model(model_dir):
    first_path = os.path.join(model_dir, "00.npz")
    with np.load(first_path, allow_pickle=False) as npz:
        return list(npz.files)


def build_layer_z(model_dir, layer_key):
    z = None
    for batch in range(48):
        npz_path = os.path.join(model_dir, f"{batch:02d}.npz")
        with np.load(npz_path, allow_pickle=False) as npz:
            arr = np.asarray(npz[layer_key], dtype=np.float64)

        if arr.ndim != 2 or arr.shape[0] != 114:
            raise ValueError(f"{npz_path}[{layer_key}]: unexpected shape {arr.shape}")

        if z is None:
            z = np.empty((288, 3, 3, arr.shape[1]), dtype=np.float64)

        if arr.shape[1] != z.shape[3]:
            raise ValueError(f"{npz_path}[{layer_key}]: inconsistent hidden size {arr.shape}")

        for seg in range(6):
            base = 19 * seg
            # Presence questions are 1,3,...,17 within each segment; each
            # NPZ row is the vector after the body/question, with body at +0.
            rows = base + 1 + 2 * np.arange(9)
            v = arr[rows].reshape(3, 3, arr.shape[1])
            row_mean = v.mean(axis=1, keepdims=True)
            col_mean = v.mean(axis=0, keepdims=True)
            grand_mean = v.mean(axis=(0, 1), keepdims=True)
            z[6 * batch + seg] = v - row_mean - col_mean + grand_mean

    if z is None:
        raise ValueError(f"no NPZ files loaded for {model_dir}")
    return z


def training_direction(z, presence, segment_indices):
    z_train = z[segment_indices]
    p_train = presence[segment_indices]
    pos = z_train[p_train]
    neg = z_train[~p_train]
    if pos.shape[0] == 0 or neg.shape[0] == 0:
        raise ValueError("empty positive or negative training set")
    return pos.mean(axis=0) - neg.mean(axis=0)


def evaluate_scores(scores, missing):
    n = scores.shape[0]
    ar = np.arange(n, dtype=np.int64)

    # local: for each of the three missing pairs, it must be lower by >1e-4
    # than every actually written pair sharing its row or its column.
    local = np.ones(n, dtype=bool)
    for panel in range(3):
        missing_col = missing[:, panel]
        missing_score = scores[ar, panel, missing_col]
        ok = np.ones(n, dtype=bool)

        for col in range(3):
            mask = col != missing_col
            if np.any(mask):
                peer_score = scores[ar, panel, col]
                ok[mask] &= (peer_score[mask] - missing_score[mask]) > THRESHOLD

        for row in range(3):
            if row == panel:
                continue
            peer_score = scores[ar, row, missing_col]
            ok &= (peer_score - missing_score) > THRESHOLD

        local &= ok

    # match: the true missing-pair permutation sum must be lower by >1e-4
    # than each of the other five one-to-one assignments.
    true_perm_index = np.empty(n, dtype=np.int64)
    for i in range(n):
        true_perm_index[i] = PERM_TO_INDEX[tuple(int(x) for x in missing[i])]

    perm_sums = np.empty((n, 6), dtype=np.float64)
    for k, perm in enumerate(PERMS):
        perm_sums[:, k] = (
            scores[:, 0, perm[0]]
            + scores[:, 1, perm[1]]
            + scores[:, 2, perm[2]]
        )

    true_sum = perm_sums[ar, true_perm_index]
    match = np.ones(n, dtype=bool)
    for k in range(6):
        mask = true_perm_index != k
        if np.any(mask):
            match[mask] &= (perm_sums[mask, k] - true_sum[mask]) > THRESHOLD

    return local, match


def evaluate_layer(z, presence, missing, parity, writing):
    n = z.shape[0]
    indices = {
        "direct": np.flatnonzero(writing == "direct"),
        "resp": np.flatnonzero(writing == "resp"),
    }
    results = {}

    for condition in LAYER_ORDER_CONDITIONS:
        if condition == "all":
            parity_value = None
        elif condition == "even":
            parity_value = 0
        else:
            parity_value = 1

        selected = {}
        for name in WRITINGS:
            idx = indices[name]
            if parity_value is not None:
                idx = idx[parity[idx] == parity_value]
            selected[name] = idx

        # Direction for direct-test segments is trained on resp segments.
        u_direct_test = training_direction(z, presence, selected["resp"])
        # Direction for resp-test (combined-sentence) segments is trained on
        # direct segments.
        u_resp_test = training_direction(z, presence, selected["direct"])

        denom_direct = float(np.dot(u_direct_test, u_direct_test))
        denom_resp = float(np.dot(u_resp_test, u_resp_test))

        scores = np.zeros((n, 3, 3), dtype=np.float64)
        if denom_direct > DENOM_EPS:
            idx = indices["direct"]
            scores[idx] = (z[idx] @ u_direct_test) / denom_direct
        if denom_resp > DENOM_EPS:
            idx = indices["resp"]
            scores[idx] = (z[idx] @ u_resp_test) / denom_resp

        local, match = evaluate_scores(scores, missing)
        results[condition] = {
            "scores": scores.tolist(),
            "local": local.tolist(),
            "match": match.tolist(),
            "norms": [denom_direct, denom_resp],
        }

    return results


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    inputs_path = os.path.join(base_dir, "inputs.json")
    presence, missing, parity, writing = parse_inputs(inputs_path)

    results = {}
    for model in MODELS:
        model_dir = os.path.join(base_dir, model)
        layer_keys = layer_keys_for_model(model_dir)
        model_results = {}
        for layer_key in layer_keys:
            z = build_layer_z(model_dir, layer_key)
            model_results[str(layer_key)] = evaluate_layer(
                z, presence, missing, parity, writing
            )
            del z
        results[model] = model_results

    out_path = os.path.join(base_dir, "results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        f.write("\n")

    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
