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
import time

import psutil
import numpy as np
from scipy.optimize import linprog


MODELS = ("dec", "qwen", "bloom", "smol")
KINDS = ("raw", "linear")
WORDINGS = ("0", "1", "both")

AVAILABLE_MIN = 2500 * 1024 * 1024
RSS_MAX = 400 * 1024 * 1024
TIME_LIMIT = 20 * 60.0
SCALE = 1e4


def available_memory_ok():
    return psutil.virtual_memory().available >= AVAILABLE_MIN


def solve_group(names, scores_map, c, deadline):
    score_arrays = []
    for key in names:
        raw_scores = scores_map[key]
        if len(raw_scores) != c.size:
            raise ValueError(f"score length mismatch for {key}")
        score_arrays.append(np.asarray(raw_scores, dtype=np.float64))

    all_scores = (
        np.concatenate(score_arrays) if score_arrays else np.empty(0, dtype=np.float64)
    )
    grid = np.unique(all_scores)
    m = grid.size
    if m < 2:
        raise ValueError("fewer than two distinct score values")

    h = np.diff(grid)
    if not np.all(np.isfinite(h)) or np.any(h <= 0.0):
        raise ValueError("invalid score spacing")

    n = h.size
    row_count = len(names)
    grid_index = {float(value): idx for idx, value in enumerate(grid)}
    A = np.zeros((row_count, n), dtype=np.float64)

    for row_idx, scores in enumerate(score_arrays):
        cell_coeffs = np.zeros(m, dtype=np.float64)
        for j in range(c.size):
            cell_coeffs[grid_index[float(scores[j])]] += c[j]
        A[row_idx, :] = -np.cumsum(cell_coeffs, dtype=np.float64)[:-1]

    h_scaled = h * SCALE
    n_vars = n + 1

    objective = np.zeros(n_vars, dtype=np.float64)
    objective[n] = 1.0

    A_eq = np.zeros((row_count, n_vars), dtype=np.float64)
    A_eq[:, :n] = A
    b_eq = np.zeros(row_count, dtype=np.float64)

    A_ub = np.zeros((n, n_vars), dtype=np.float64)
    row_indices = np.arange(n)
    A_ub[row_indices, row_indices] = 1.0
    A_ub[:, n] = -h_scaled
    b_ub = np.zeros(n, dtype=np.float64)

    bounds = [(float(h_scaled[i]), None) for i in range(n)]
    bounds.append((1.0, None))

    remaining = deadline - time.monotonic()
    if remaining <= 0.0:
        raise TimeoutError("time limit exceeded")

    res = linprog(
        objective,
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=bounds,
        method="highs",
        options={"time_limit": float(remaining)},
    )

    if not res.success or res.x is None:
        raise RuntimeError(f"linprog failed (status {res.status}): {res.message}")
    if res.eqlin is None or res.eqlin.marginals is None:
        raise RuntimeError("linprog returned no equality marginals")

    x = np.asarray(res.x, dtype=np.float64)
    if x.size != n_vars:
        raise RuntimeError("unexpected solution length")

    d = x[:n] / SCALE
    K = float(x[n])
    alpha_raw = np.asarray(res.eqlin.marginals, dtype=np.float64)
    if alpha_raw.size != row_count:
        raise RuntimeError("equality marginal length mismatch")
    alpha = alpha_raw * SCALE

    if (
        not np.all(np.isfinite(d))
        or not math.isfinite(K)
        or not np.all(np.isfinite(alpha))
    ):
        raise RuntimeError("non-finite solution")

    return d.tolist(), K, alpha.tolist()


def main():
    begin = time.monotonic()
    deadline = begin + TIME_LIMIT
    base_dir = os.path.dirname(os.path.abspath(__file__))
    obs_path = os.path.join(base_dir, "obs.json")
    contrast_path = os.path.join(base_dir, "contrast.json")
    output_path = os.path.join(base_dir, "slope.jsonl")

    with open(obs_path, "r", encoding="utf-8") as handle:
        obs = json.load(handle)
    scores_map = obs["scores"]

    with open(contrast_path, "r", encoding="utf-8") as handle:
        contrast_values = json.load(handle)
    c = np.asarray(contrast_values, dtype=np.float64)
    if c.ndim != 1 or c.size != 55 or not np.all(np.isfinite(c)):
        raise ValueError("invalid contrast vector")

    groups = []
    for model in MODELS:
        for kind in KINDS:
            for wording in WORDINGS:
                if wording == "both":
                    names = [
                        f"{model}:{w}:{q}:{kind}"
                        for w in ("0", "1")
                        for q in range(9)
                    ]
                else:
                    names = [f"{model}:{wording}:{q}:{kind}" for q in range(9)]
                groups.append((model, kind, wording, names))

    process = psutil.Process()

    with open(output_path, "w", encoding="utf-8", newline="\n") as out:
        for model, kind, wording, names in groups:
            if (
                not available_memory_ok()
                or time.monotonic() >= deadline
                or process.memory_info().rss > RSS_MAX
            ):
                break

            record = {
                "model": model,
                "kind": kind,
                "w": wording,
                "names": names,
                "d": None,
                "K": None,
                "alpha": None,
                "error": None,
            }
            try:
                d, K, alpha = solve_group(names, scores_map, c, deadline)
                record["d"] = d
                record["K"] = K
                record["alpha"] = alpha
            except Exception as exc:
                record["error"] = f"{type(exc).__name__}: {exc}"

            out.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            out.flush()


if __name__ == "__main__":
    main()
