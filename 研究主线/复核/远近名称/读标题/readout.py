#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compute the requested layer-wise cosine readouts from the local batch data."""

import os

# Keep the computation single-threaded before NumPy / BLAS is imported.
for _env_name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
    "GOTO_NUM_THREADS",
):
    os.environ[_env_name] = "1"

import json
import time
import numpy as np
import psutil

MODELS = ("dec", "qwen", "bloom", "smol")
TITLES = (
    "Automotive vehicles, parts, and engines",
    "Capital goods",
    "Consumer goods",
    "Industrial supplies and materials",
)
TITLE_TO_INDEX = {title: idx for idx, title in enumerate(TITLES)}
ALLOWED_R = {"A", "B", "C"}
PAIRS = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))

MIB = 1024 * 1024
MAX_PEAK_BYTES = 480 * MIB
MIN_AVAILABLE_BYTES = 2200 * MIB
MAX_SECONDS = 25 * 60


class ResourceGuard:
    def __init__(self):
        self.process = psutil.Process()
        self.start_time = time.monotonic()
        self.max_peak_bytes = 0
        self.min_available_bytes = None

    def check(self, where):
        elapsed = time.monotonic() - self.start_time
        if elapsed > MAX_SECONDS:
            raise TimeoutError(f"elapsed {elapsed:.1f}s exceeds 25 minutes at {where}")

        mem = self.process.memory_info()
        rss = int(mem.rss)
        peak = int(getattr(mem, "peak_wset", rss))
        peak = max(rss, peak)
        if peak > self.max_peak_bytes:
            self.max_peak_bytes = peak
        if peak > MAX_PEAK_BYTES:
            raise MemoryError(
                f"process peak {peak / MIB:.1f} MiB exceeds 480 MiB at {where}"
            )

        available = int(psutil.virtual_memory().available)
        if (
            self.min_available_bytes is None
            or available < self.min_available_bytes
        ):
            self.min_available_bytes = available
        if available < MIN_AVAILABLE_BYTES:
            raise MemoryError(
                f"system available {available / MIB:.1f} MiB is below 2200 MiB at {where}"
            )


def load_cases(root):
    path = os.path.join(root, "cases.json")
    with open(path, "r", encoding="utf-8") as f:
        cases = json.load(f)
    if not isinstance(cases, dict):
        raise TypeError("cases.json must contain a JSON object")
    if len(cases) != 37:
        raise ValueError(f"cases.json must contain 37 batches, got {len(cases)}")
    for batch_id, rows in cases.items():
        if not isinstance(rows, list):
            raise TypeError(f"cases.json batch {batch_id} is not a list")
        for row_idx, row in enumerate(rows):
            if not isinstance(row, list) or len(row) != 7:
                raise ValueError(
                    f"cases.json batch {batch_id} row {row_idx} must have 7 fields"
                )
    return cases


def extract_hidden_vector(array, a, b):
    # Convert to float64 before averaging along the row/token axis.
    return array[a:b].astype(np.float64).mean(axis=0)


def cosine_triplet_value(u, v):
    if not np.any(u) or not np.any(v):
        return 0.0, True
    nu = float(np.linalg.norm(u))
    nv = float(np.linalg.norm(v))
    if nu == 0.0 or nv == 0.0:
        return 0.0, True
    value = float(np.dot(u, v) / (nu * nv))
    if not np.isfinite(value):
        raise ValueError(f"non-finite cosine value: {value!r}")
    return value, False


def process_model(root, model, cases, guard):
    train_sums = {}
    train_counts = {}
    test_vectors = {}
    layer_names = None
    train_vector_count = 0
    test_vector_count = 0

    for batch_id in sorted(cases.keys()):
        where = f"{model}/{batch_id}"
        guard.check(f"{where} before load")

        rows = cases[batch_id]
        json_path = os.path.join(root, "new", model, f"{batch_id}.json")
        npz_path = os.path.join(root, "new", model, f"{batch_id}.npz")
        with open(json_path, "r", encoding="utf-8") as f:
            payload = json.load(f)

        if payload.get("key") != model:
            raise ValueError(f"{where}: json key is {payload.get('key')!r}")
        if payload.get("g") != batch_id:
            raise ValueError(f"{where}: json g is {payload.get('g')!r}")

        raw_layers = payload["layers"]
        if not isinstance(raw_layers, list) or not raw_layers:
            raise ValueError(f"{where}: layers must be a non-empty list")
        current_layer_names = [str(layer) for layer in raw_layers]
        if len(set(current_layer_names)) != len(current_layer_names):
            raise ValueError(f"{where}: duplicate layer names")
        if "pos" in current_layer_names:
            raise ValueError(f"{where}: layer name conflicts with extra layer 'pos'")
        expected_layer_names = current_layer_names + ["pos"]
        if layer_names is None:
            layer_names = expected_layer_names
        elif expected_layer_names != layer_names:
            raise ValueError(
                f"{where}: layers {raw_layers!r} differ from previous batches"
            )

        refs = payload["refs"]
        if len(refs) != len(rows):
            raise ValueError(
                f"{where}: refs count {len(refs)} != cases rows {len(rows)}"
            )

        arrays = {}
        with np.load(npz_path, allow_pickle=False) as npz:
            if set(npz.files) != set(current_layer_names):
                raise ValueError(
                    f"{where}: npz keys {npz.files!r} != layers {current_layer_names!r}"
                )
            for layer_name in current_layer_names:
                arr = npz[layer_name]
                if arr.ndim != 2:
                    raise ValueError(
                        f"{where}: npz[{layer_name}] must be 2-D, got shape {arr.shape}"
                    )
                arrays[layer_name] = arr

        guard.check(f"{where} after load")

        for row_idx, (row, ref) in enumerate(zip(rows, refs)):
            month, parent_raw, r, title = row[0], row[1], row[2], row[3]
            if r not in ALLOWED_R or title not in TITLE_TO_INDEX:
                continue

            year = str(month)[:4]
            if year == "2024":
                if r != "B":
                    continue
                is_train = True
            elif year == "2025":
                is_train = False
            else:
                continue

            if not isinstance(ref, list) or len(ref) != 4:
                raise ValueError(f"{where} row {row_idx}: malformed ref {ref!r}")
            l, _w, a, b = ref
            if not isinstance(a, int) or not isinstance(b, int):
                raise ValueError(f"{where} row {row_idx}: non-integer slice in {ref!r}")
            if a < 0 or b <= a:
                raise ValueError(f"{where} row {row_idx}: invalid slice [{a}:{b}]")
            for layer_name in current_layer_names:
                if b > arrays[layer_name].shape[0]:
                    raise ValueError(
                        f"{where} row {row_idx}: slice [{a}:{b}] exceeds "
                        f"npz[{layer_name}] rows {arrays[layer_name].shape[0]}"
                    )

            parent = int(parent_raw)
            title_idx = TITLE_TO_INDEX[title]

            hidden_vectors = {
                layer_name: extract_hidden_vector(arrays[layer_name], a, b)
                for layer_name in current_layer_names
            }
            position_vector = np.array([float(l)], dtype=np.float64)

            if is_train:
                train_vector_count += 1
                for layer_name in current_layer_names:
                    key = (layer_name, title)
                    vec = hidden_vectors[layer_name]
                    if key in train_sums:
                        train_sums[key] += vec
                    else:
                        train_sums[key] = vec
                    train_counts[key] = train_counts.get(key, 0) + 1
                key = ("pos", title)
                if key in train_sums:
                    train_sums[key] += position_vector
                else:
                    train_sums[key] = position_vector
                train_counts[key] = train_counts.get(key, 0) + 1
            else:
                test_vector_count += 1
                group_key = (str(month), parent, r)
                for layer_name in current_layer_names + ["pos"]:
                    vec = (
                        hidden_vectors[layer_name]
                        if layer_name != "pos"
                        else position_vector
                    )
                    groups = test_vectors.setdefault(layer_name, {})
                    group = groups.get(group_key)
                    if group is None:
                        group = [None, None, None, None]
                        groups[group_key] = group
                    if group[title_idx] is not None:
                        raise ValueError(
                            f"{where} row {row_idx}: duplicate title {title!r} "
                            f"in test group {group_key!r}"
                        )
                    group[title_idx] = vec

        # Release the batch arrays before reading the next batch.
        del arrays

    if layer_names is None:
        raise ValueError(f"{model}: no batches processed")
    if test_vector_count % 4 != 0:
        raise ValueError(f"{model}: test vector count is not a multiple of four")

    centers = {}
    train_per_title = {}
    for title_idx, title in enumerate(TITLES):
        count = train_counts.get(("pos", title), 0)
        if count == 0:
            raise ValueError(f"{model}: no training vectors for title {title!r}")
        train_per_title[title] = count
        for layer_name in layer_names:
            key = (layer_name, title)
            if key not in train_sums:
                raise ValueError(
                    f"{model}: missing training vectors for layer {layer_name!r}, "
                    f"title {title!r}"
                )
            if train_counts[key] != count:
                raise ValueError(
                    f"{model}: uneven training counts for layer {layer_name!r}, "
                    f"title {title!r}"
                )
            centers[(layer_name, title_idx)] = train_sums[key] / count

    reference_groups = set(test_vectors["pos"].keys())
    sorted_group_keys = sorted(reference_groups, key=lambda k: (k[0], k[1], k[2]))

    model_output = {}
    layer_stats = {}
    for layer_name in layer_names:
        groups = test_vectors.get(layer_name)
        if groups is None or set(groups.keys()) != reference_groups:
            raise ValueError(
                f"{model}: test groups for layer {layer_name!r} do not match other layers"
            )

        output_rows = []
        zero_cosine_count = 0
        for group_key in sorted_group_keys:
            vectors = groups[group_key]
            if any(vec is None for vec in vectors):
                raise ValueError(
                    f"{model} layer {layer_name!r}: test group {group_key!r} "
                    "does not contain all four distinct titles"
                )
            x = vectors
            c = [centers[(layer_name, idx)] for idx in range(4)]
            triples = []
            for i, j in PAIRS:
                center_diff = c[i] - c[j]
                center_mid = (c[i] + c[j]) / 2.0
                values = []
                for left, right in (
                    (x[i] - x[j], center_diff),
                    (x[i] - center_mid, center_diff),
                    (x[j] - center_mid, center_diff),
                ):
                    value, is_zero = cosine_triplet_value(left, right)
                    if is_zero:
                        zero_cosine_count += 1
                    values.append(value)
                triples.append(values)
            month, parent, r = group_key
            output_rows.append([month, parent, r, triples])

        model_output[layer_name] = output_rows
        layer_stats[layer_name] = {
            "rows": len(output_rows),
            "zero_cosines": zero_cosine_count,
        }

    stats = {
        "train_vectors": train_vector_count,
        "train_per_title": train_per_title,
        "test_vectors": test_vector_count,
        "test_groups": len(sorted_group_keys),
        "layers": layer_stats,
    }
    return model_output, stats


def main():
    root = os.path.dirname(os.path.abspath(__file__))
    guard = ResourceGuard()
    guard.check("start")
    cases = load_cases(root)
    guard.check("cases loaded")

    result = {}
    all_stats = {}
    for model in MODELS:
        model_output, stats = process_model(root, model, cases, guard)
        result[model] = model_output
        all_stats[model] = stats
        guard.check(f"{model} complete")

    output_path = os.path.join(root, "readout.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        f.write("\n")

    guard.check("output written")
    elapsed = time.monotonic() - guard.start_time
    print("=== readout summary ===")
    for model in MODELS:
        stats = all_stats[model]
        layer_rows = ", ".join(
            f"{name}:{info['rows']} rows/{info['zero_cosines']} zero-cos"
            for name, info in stats["layers"].items()
        )
        print(
            f"{model}: train={stats['train_vectors']} "
            f"{stats['train_per_title']}; "
            f"test_groups={stats['test_groups']} test_vectors={stats['test_vectors']}; "
            f"layers=[{layer_rows}]"
        )
    print(
        f"peak_rss={guard.max_peak_bytes / MIB:.1f} MiB; "
        f"min_system_available={guard.min_available_bytes / MIB:.1f} MiB; "
        f"elapsed={elapsed:.2f}s"
    )


if __name__ == "__main__":
    main()
