#!/usr/bin/env python3
import os

# Force single-threaded numerical execution before importing NumPy.
for _key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[_key] = "1"

import json
import math
import re
from pathlib import Path

import numpy as np

MODELS = ("qwen", "dec", "bloom", "smol")
AB_LIST = ("00", "01", "10", "11")
CD_LIST = ("00", "01", "10", "11")
SEGMENTS = tuple(ab + cd for ab in AB_LIST for cd in CD_LIST)
P_COLS = ("p00", "p01", "p10", "p11")
POST_J = ("s", "0", "1")
POST_COLS = tuple(
    f"{f}{e}{j}" for f in (0, 1) for e in (0, 1, 2) for j in POST_J
)
ALL_COLS = P_COLS + POST_COLS
COL_SET = set(ALL_COLS)
TIE = 1e-4
NORM_EPS = 1e-12


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def load_answer_predictions(model_dir, model):
    pred = {}
    diff = {}

    json_names = {
        p.name
        for p in model_dir.iterdir()
        if p.is_file() and p.suffix == ".json"
    }
    expected_json = {f"{ab}.json" for ab in AB_LIST}
    check(
        json_names == expected_json,
        f"{model}: JSON file set mismatch: {sorted(json_names)}",
    )

    for ab in AB_LIST:
        path = model_dir / f"{ab}.json"
        check(path.is_file(), f"{model}: missing {path.name}")
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        check(
            isinstance(data, dict) and isinstance(data.get("answers"), list),
            f"{model}/{path.name}: missing answers list",
        )
        answers = data["answers"]
        expected_rows = {ab + cd for cd in CD_LIST}
        expected_pairs = {
            (row, col) for row in expected_rows for col in ALL_COLS
        }
        seen = set()

        for idx, answer in enumerate(answers):
            check(
                isinstance(answer, dict),
                f"{model}/{path.name}[{idx}]: answer is not an object",
            )
            row = answer.get("row")
            col = answer.get("col")
            logp = answer.get("logp")
            check(
                isinstance(row, str) and row in expected_rows,
                f"{model}/{path.name}[{idx}]: bad row {row!r}",
            )
            check(
                isinstance(col, str) and col in COL_SET,
                f"{model}/{path.name}[{idx}]: bad col {col!r}",
            )
            key = (row, col)
            check(
                key not in seen,
                f"{model}/{path.name}: duplicate answer {key}",
            )
            seen.add(key)

            n_options = 2 if col in P_COLS else 3
            check(
                isinstance(logp, list) and len(logp) == n_options,
                f"{model}/{row}/{col}: expected {n_options} options",
            )
            scores = []
            for opt_idx, option in enumerate(logp):
                check(
                    isinstance(option, list) and len(option) >= 1,
                    f"{model}/{row}/{col} option {opt_idx}: empty/non-list",
                )
                check(
                    all(
                        isinstance(x, (int, float)) and not isinstance(x, bool)
                        for x in option
                    ),
                    f"{model}/{row}/{col} option {opt_idx}: non-numeric value",
                )
                values = np.asarray(option, dtype=np.float64)
                check(
                    values.ndim == 1 and bool(np.all(np.isfinite(values))),
                    f"{model}/{row}/{col} option {opt_idx}: non-finite value",
                )
                scores.append(float(np.sum(values, dtype=np.float64)))

            score_arr = np.asarray(scores, dtype=np.float64)
            check(
                bool(np.all(np.isfinite(score_arr))),
                f"{model}/{row}/{col}: non-finite option score",
            )
            ordered = np.sort(score_arr)
            if float(ordered[-1] - ordered[-2]) > TIE:
                choice = int(np.argmax(score_arr))
            else:
                choice = -1
            pred[key] = choice
            diff[key] = float(score_arr[1] - score_arr[0])

        check(
            seen == expected_pairs,
            f"{model}/{path.name}: incomplete or unexpected answer coverage",
        )

    return pred, diff


def load_layer_arrays(model_dir, model):
    json_names = {f"{ab}.json" for ab in AB_LIST}
    npy_files = {}
    for path in model_dir.iterdir():
        if not path.is_file():
            continue
        if path.suffix == ".json":
            check(
                path.name in json_names,
                f"{model}: unexpected JSON file {path.name}",
            )
            continue
        check(
            path.suffix == ".npy",
            f"{model}: unexpected file {path.name}",
        )
        match = re.fullmatch(r"([01]{2})_([0-9]+)\.npy", path.name)
        check(match is not None, f"{model}: bad NPY name {path.name}")
        ab, layer = match.groups()
        check(ab in AB_LIST, f"{model}: bad NPY ab {path.name}")
        key = (ab, layer)
        check(key not in npy_files, f"{model}: duplicate NPY {path.name}")
        npy_files[key] = path

    check(
        len(npy_files) == 16,
        f"{model}: expected 16 NPY files, got {len(npy_files)}",
    )
    layer_sets = {ab: set() for ab in AB_LIST}
    for ab, layer in npy_files:
        layer_sets[ab].add(layer)
    layer_set = layer_sets[AB_LIST[0]]
    check(len(layer_set) == 4, f"{model}: expected 4 layers")
    for ab in AB_LIST:
        check(
            layer_sets[ab] == layer_set,
            f"{model}: layer mismatch for ab={ab}",
        )

    arrays = {}
    dimensions = set()
    for ab in AB_LIST:
        for layer in layer_set:
            path = npy_files[(ab, layer)]
            arr = np.load(path, allow_pickle=False)
            check(
                isinstance(arr, np.ndarray),
                f"{model}/{path.name}: not an ndarray",
            )
            check(
                np.issubdtype(arr.dtype, np.number)
                and not np.issubdtype(arr.dtype, np.complexfloating),
                f"{model}/{path.name}: unsupported dtype {arr.dtype}",
            )
            check(
                arr.ndim == 2 and arr.shape[0] == 24 and arr.shape[1] > 0,
                f"{model}/{path.name}: bad shape {arr.shape}",
            )
            arr64 = arr.astype(np.float64, copy=True)
            check(
                bool(np.all(np.isfinite(arr64))),
                f"{model}/{path.name}: non-finite values",
            )
            arrays[(ab, layer)] = arr64
            dimensions.add(arr64.shape[1])

    check(
        len(dimensions) == 1,
        f"{model}: inconsistent NPY widths {sorted(dimensions)}",
    )
    layers_sorted = sorted(layer_set, key=int)
    return arrays, layers_sorted, dimensions.pop()


def norm2(vec):
    return float(np.sum(vec * vec, dtype=np.float64))


def ratio_pair(vec_a, vec_b):
    half_sum = (vec_a + vec_b) * 0.5
    half_diff = (vec_a - vec_b) * 0.5
    sum_sq = norm2(half_sum)
    diff_sq = norm2(half_diff)

    total = sum_sq + diff_sq
    ratio2 = None if total <= NORM_EPS else float(diff_sq / total)
    return ratio2


def compute_geo(arrays, layers, dimension):
    geo = {}
    cells = ((0, 0), (0, 1), (1, 0), (1, 1))

    for layer in layers:
        H = {}
        for f in (0, 1):
            for e in (0, 1, 2):
                acc = np.zeros(dimension, dtype=np.float64)
                for ab in AB_LIST:
                    a = int(ab[0])
                    b = int(ab[1])
                    arr = arrays[(ab, layer)]
                    for cd_idx, cd in enumerate(CD_LIST):
                        c = int(cd[0])
                        d = int(cd[1])
                        sign = 1.0 if ((a + b + c + d) % 2 == 0) else -1.0
                        acc += sign * arr[cd_idx * 6 + f * 3 + e]
                H[(f, e)] = acc / 16.0

        rev = [
            ratio_pair(H[(0, 0)], H[(0, 1)]),
            ratio_pair(H[(1, 0)], H[(1, 1)]),
        ]
        fixed = [
            ratio_pair(H[(0, 0)], H[(1, 1)]),
            ratio_pair(H[(1, 0)], H[(0, 1)]),
        ]

        cell_norm2 = {cell: norm2(H[cell]) for cell in cells}
        energy = []
        for kind in range(4):
            terms = []
            for f, e in cells:
                if kind == 0:
                    weight = 1.0
                elif kind == 1:
                    weight = 1.0 if e % 2 == 0 else -1.0
                elif kind == 2:
                    weight = 1.0 if f % 2 == 0 else -1.0
                else:
                    weight = 1.0 if (f + e) % 2 == 0 else -1.0
                terms.append(weight * H[(f, e)])
            v = sum(terms, np.zeros(dimension, dtype=np.float64)) / 4.0
            energy.append(norm2(v))
        mean_cell_norm2 = sum(cell_norm2.values()) / 4.0
        check(
            abs(sum(energy) - mean_cell_norm2) <= 1e-13,
            f"{layer}: energy sum mismatch: {sum(energy)!r} vs {mean_cell_norm2!r}",
        )

        rejected = [
            float(math.sqrt(norm2(H[(0, 2)]))),
            float(math.sqrt(norm2(H[(1, 2)]))),
        ]

        geo[layer] = {
            "rev": rev,
            "fixed": fixed,
            "energy": energy,
            "rejected": rejected,
        }

    return geo


def compute_model(model_dir, model):
    pred, diff = load_answer_predictions(model_dir, model)
    arrays, layers, dimension = load_layer_arrays(model_dir, model)

    truth = {}
    correct = {}
    for row in SEGMENTS:
        parity = sum(int(ch) for ch in row) % 2
        for col in ALL_COLS:
            if col in P_COLS:
                i = int(col[1])
                j = int(col[2])
                true_value = (parity + i + j) % 2
            else:
                e = int(col[1])
                j_char = col[2]
                if j_char == "s":
                    true_value = e
                elif e == 2:
                    true_value = 2
                else:
                    true_value = (parity + e + int(j_char)) % 2
            truth[(row, col)] = true_value
            correct[(row, col)] = pred[(row, col)] == true_value

    proposal = sum(
        1
        for row in SEGMENTS
        for col in P_COLS
        if correct[(row, col)]
    )
    proposal_both = sum(
        1
        for row in SEGMENTS
        if all(correct[(row, col)] for col in P_COLS)
    )

    source = [0, 0]
    marks = [0, 0]
    triple = [0, 0]
    main_count = 0
    all_count = 0

    for row in SEGMENTS:
        for f in (0, 1):
            for e in (0, 1, 2):
                version = 0 if e < 2 else 1
                corr_s = correct[(row, f"{f}{e}s")]
                corr_0 = correct[(row, f"{f}{e}0")]
                corr_1 = correct[(row, f"{f}{e}1")]
                source[version] += int(corr_s)
                marks[version] += int(corr_0) + int(corr_1)
                triple[version] += int(corr_s and corr_0 and corr_1)

        if all(
            correct[(row, f"{f}{e}{j}")]
            for f in (0, 1)
            for e in (0, 1)
            for j in POST_J
        ):
            main_count += 1
        if all(correct[(row, col)] for col in ALL_COLS):
            all_count += 1

    same = [0, 0, 0]
    same_ok = [0, 0, 0]
    for e in (0, 1, 2):
        for row in SEGMENTS:
            for j in POST_J:
                col0 = f"0{e}{j}"
                col1 = f"1{e}{j}"
                choice0 = pred[(row, col0)]
                choice1 = pred[(row, col1)]
                if choice0 == choice1:
                    same[e] += 1
                    if choice0 == truth[(row, col0)]:
                        same_ok[e] += 1

    two = [0, 0]
    order_pass = {}
    for row in SEGMENTS:
        parity = sum(int(ch) for ch in row) % 2
        for j in POST_J:
            if j == "s":
                sign = -1.0
            else:
                author_truth = (parity + int(j)) % 2
                sign = 1.0 if author_truth == 1 else -1.0
            for u in (0, 1):
                y_a = diff[(row, f"{u}0{j}")]
                x_mid = diff[(row, f"{u}2{j}")]
                y_r = diff[(row, f"{1 - u}1{j}")]
                passed = (
                    sign * (y_a - x_mid) > TIE
                    and sign * (x_mid - y_r) > TIE
                )
                order_pass[(row, j, u)] = passed
                if passed:
                    two[0 if j == "s" else 1] += 1

    both_order = [0, 0]
    for row in SEGMENTS:
        for j in POST_J:
            if order_pass[(row, j, 0)] and order_pass[(row, j, 1)]:
                both_order[0 if j == "s" else 1] += 1

    geo = compute_geo(arrays, layers, dimension)

    return {
        "proposal": int(proposal),
        "proposal_both": int(proposal_both),
        "source": [int(x) for x in source],
        "marks": [int(x) for x in marks],
        "triple": [int(x) for x in triple],
        "main": int(main_count),
        "all": int(all_count),
        "same": [int(x) for x in same],
        "same_ok": [int(x) for x in same_ok],
        "two": [int(x) for x in two],
        "both_order": [int(x) for x in both_order],
        "geo": geo,
    }


def main():
    root = Path(__file__).resolve().parent
    result = {}
    for model in MODELS:
        model_dir = root / model
        check(model_dir.is_dir(), f"missing model directory: {model}")
        result[model] = compute_model(model_dir, model)

    out_path = root / "result.json"
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2, allow_nan=False)
        fh.write("\n")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
