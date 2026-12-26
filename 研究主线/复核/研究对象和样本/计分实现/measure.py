import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["BLIS_NUM_THREADS"] = "1"

import json
import math
from pathlib import Path

import numpy as np
import psutil

MODELS = ("dec", "qwen", "bloom", "smol")
N_B = 12
N_Q = 9

AVAILABLE_LIMIT = 2200 * 1024 * 1024
WORKING_SET_LIMIT = 500 * 1024 * 1024
PROCESS = psutil.Process()


def check_memory():
    if psutil.virtual_memory().available < AVAILABLE_LIMIT:
        raise MemoryError("available physical memory below 2200 MiB")
    info = PROCESS.memory_info()
    working_set = getattr(info, "wset", info.rss)
    if working_set > WORKING_SET_LIMIT:
        raise MemoryError("working set exceeds 500 MiB")


def u_count(q):
    return 4 if q == 8 else 3


ROW_INDEX = {}
_row = 0
for _f in range(2):
    for _m in range(2):
        for _q in range(N_Q):
            for _u in range(u_count(_q)):
                ROW_INDEX[(_f, _m, _q, _u)] = _row
                _row += 1


def find_base():
    cwd = Path.cwd()
    script = Path(__file__).resolve().parent
    for base in (cwd, script):
        if all((base / model).is_dir() for model in MODELS):
            return base
    return cwd


BASE = find_base()


def batch_paths(model_dir, batch):
    for stem in (f"{batch:03d}", f"{batch}", f"batch_{batch:03d}"):
        json_path = model_dir / f"{stem}.json"
        npz_path = model_dir / f"{stem}.npz"
        if json_path.is_file() and npz_path.is_file():
            return json_path, npz_path
    stem = f"{batch:03d}"
    return model_dir / f"{stem}.json", model_dir / f"{stem}.npz"


def load_batch(json_path):
    with open(json_path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    layers = data["layers"]
    refs = data["refs"]
    if len(refs) != 112:
        raise ValueError("refs must have 112 rows")
    lp = np.asarray(data["lp"], dtype=np.float64)
    segments = []
    lp_scores = []
    for q in range(N_Q):
        seg_q = []
        score_q = []
        for f in range(2):
            seg_f = []
            score_f = []
            for m in range(2):
                ref0 = refs[ROW_INDEX[(f, m, q, 0)]]
                seg_f.append((int(ref0[2]), int(ref0[3])))
                vals = []
                for u in range(1, u_count(q)):
                    ref = refs[ROW_INDEX[(f, m, q, u)]]
                    a = int(ref[2])
                    e = int(ref[3])
                    value = float(np.sum(lp[a:e], dtype=np.float64))
                    if not math.isfinite(value):
                        raise ValueError("non-finite lp sum")
                    vals.append(value)
                score_f.append(vals)
            seg_q.append(seg_f)
            score_q.append(score_f)
        segments.append(seg_q)
        lp_scores.append(score_q)
    return layers, segments, lp_scores


def compute_means(npz_file, segments, layer_key):
    matrix = npz_file[layer_key]
    check_memory()
    means = []
    for q in range(N_Q):
        means_q = []
        for f in range(2):
            means_f = []
            for m in range(2):
                a, e = segments[q][f][m]
                vec = np.mean(matrix[a:e], axis=0, dtype=np.float64)
                means_f.append(vec)
            means_q.append(means_f)
        means.append(means_q)
    return means


def average(values):
    total = 0.0
    for value in values:
        total += value
    result = total / len(values)
    if not math.isfinite(result):
        raise ValueError("non-finite average")
    return float(result)


def stats_from_values(values, scalar):
    def diff(a, b):
        delta = a - b
        if scalar:
            value = delta * delta
        else:
            value = float(np.sum(delta * delta, dtype=np.float64))
        if not math.isfinite(value):
            raise ValueError("non-finite squared difference")
        return float(value)

    pairs_f = [
        diff(values[0][0][0], values[1][0][0]),
        diff(values[0][0][1], values[1][0][1]),
        diff(values[0][1][0], values[1][1][0]),
        diff(values[0][1][1], values[1][1][1]),
    ]
    pairs_m = [
        diff(values[0][0][0], values[0][1][0]),
        diff(values[0][0][1], values[0][1][1]),
        diff(values[1][0][0], values[1][1][0]),
        diff(values[1][0][1], values[1][1][1]),
    ]
    pairs_r = [
        diff(values[0][0][0], values[0][0][1]),
        diff(values[0][1][0], values[0][1][1]),
        diff(values[1][0][0], values[1][0][1]),
        diff(values[1][1][0], values[1][1][1]),
    ]

    e = [
        [average(pairs_f), average(pairs_m), average(pairs_r)],
        [average((pairs_f[0], pairs_f[1])), 0.0, average((pairs_r[0], pairs_r[2]))],
        [average((pairs_f[2], pairs_f[3])), 0.0, average((pairs_r[1], pairs_r[3]))],
    ]
    return e, [pairs_f, pairs_m, pairs_r]


def process_b(model_dir, b):
    json0, npz0_path = batch_paths(model_dir, 2 * b)
    json1, npz1_path = batch_paths(model_dir, 2 * b + 1)
    layers0, segments0, scores0 = load_batch(json0)
    _, segments1, scores1 = load_batch(json1)
    lp_scores = (scores0, scores1)

    q_results = []
    for q in range(N_Q):
        rows = []
        for f in range(2):
            for m in range(2):
                for r in range(2):
                    rows.append(list(lp_scores[r][q][f][m]))
        q_results.append({"scores": rows, "e": {}, "pairs": {}})

    p_values = []
    for q in range(8):
        vals = [[[0.0, 0.0] for _ in range(2)] for _ in range(2)]
        for f in range(2):
            for m in range(2):
                for r in range(2):
                    row = lp_scores[r][q][f][m]
                    value = row[0] - row[1]
                    if not math.isfinite(value):
                        raise ValueError("non-finite p value")
                    vals[f][m][r] = float(value)
        p_values.append(vals)

    with np.load(npz0_path, allow_pickle=False) as npz0, np.load(
        npz1_path, allow_pickle=False
    ) as npz1:
        for layer in layers0:
            check_memory()
            layer_key = str(layer)
            means0 = compute_means(npz0, segments0, layer_key)
            check_memory()
            means1 = compute_means(npz1, segments1, layer_key)
            check_memory()
            for q in range(N_Q):
                vals = [
                    [[means0[q][f][m], means1[q][f][m]] for m in range(2)]
                    for f in range(2)
                ]
                e_value, pairs_value = stats_from_values(vals, False)
                q_results[q]["e"][layer_key] = e_value
                q_results[q]["pairs"][layer_key] = pairs_value
            del means0
            del means1
            check_memory()

    for q in range(8):
        e_value, pairs_value = stats_from_values(p_values[q], True)
        q_results[q]["e"]["p"] = e_value
        q_results[q]["pairs"]["p"] = pairs_value
    check_memory()
    return q_results


def main():
    check_memory()
    output_path = BASE / "summary.json"
    if output_path.exists():
        raise FileExistsError(str(output_path))
    result = {}
    for model in MODELS:
        check_memory()
        model_dir = BASE / model
        batches = []
        for b in range(N_B):
            check_memory()
            batches.append(process_b(model_dir, b))
            check_memory()
        result[model] = batches
    check_memory()
    with open(output_path, "x", encoding="utf-8") as handle:
        json.dump(
            result,
            handle,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        )


if __name__ == "__main__":
    main()
