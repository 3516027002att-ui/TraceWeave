import os

for _env_name in (
    "OPENBLAS_NUM_THREADS",
    "GOTO_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLAS_NUM_THREADS",
    "NPY_NUM_THREADS",
):
    os.environ[_env_name] = "1"

import itertools
import json

import numpy as np


def build_generated_labels():
    combos = list(itertools.combinations(range(1, 8), 3))
    y = np.full((8, len(combos)), -1.0, dtype=np.float64)
    for col, combo in enumerate(combos):
        y[0, col] = 1.0
        for row in combo:
            y[row, col] = 1.0
    return y


def fit_min_norm(x_train, y_train):
    x_train = np.asarray(x_train, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)
    x_mean = np.mean(x_train, axis=0)
    y_mean = np.mean(y_train, axis=0)
    x_centered = x_train - x_mean
    y_centered = y_train - y_mean
    u, s, vt = np.linalg.svd(x_centered, full_matrices=False)
    if s.size == 0:
        keep = np.zeros((0,), dtype=bool)
    elif s[0] > 0.0:
        keep = s > (s[0] * 1e-4)
    else:
        keep = np.zeros(s.shape, dtype=bool)
    if not np.any(keep):
        return x_mean, y_mean, None
    u_k = u[:, keep]
    s_k = s[keep]
    vt_k = vt[keep, :]
    w = (vt_k.T / s_k) @ (u_k.T @ y_centered)
    return x_mean, y_mean, w


def predict_min_norm(model, x_test):
    x_mean, y_mean, w = model
    x_test = np.asarray(x_test, dtype=np.float64)
    if x_test.ndim == 1:
        x_test = x_test.reshape(1, -1)
    n_rows = x_test.shape[0]
    if w is None:
        return np.broadcast_to(y_mean, (n_rows, y_mean.shape[0])).copy()
    return (x_test - x_mean) @ w + y_mean


def mean_projection(x_all, generated_labels):
    x_train = x_all[:8]
    x_test = x_all[8:64]
    x_mean = np.mean(x_train, axis=0)
    x_test_centered = x_test - x_mean
    out = np.zeros((56, generated_labels.shape[1]), dtype=np.float64)
    for col in range(generated_labels.shape[1]):
        column = generated_labels[:, col]
        positive_mean = np.mean(x_train[column > 0.0], axis=0)
        negative_mean = np.mean(x_train[column < 0.0], axis=0)
        direction = positive_mean - negative_mean
        direction_sq_norm = float(np.dot(direction, direction))
        if direction_sq_norm <= 1e-12:
            continue
        out[:, col] = (x_test_centered @ direction) / direction_sq_norm
    return out


def compute_feature(x_all, labels, generated_labels, pairs):
    model_first = fit_min_norm(x_all[:8], generated_labels)
    ls_pred = predict_min_norm(model_first, x_all[8:64])
    mean_pred = mean_projection(x_all, generated_labels)

    one = np.empty((8, 7, 5), dtype=np.float64)
    all_rows = np.arange(8, dtype=np.intp)
    for omitted in range(8):
        train_rows = all_rows[all_rows != omitted]
        model = fit_min_norm(x_all[train_rows], labels[train_rows])
        query_rows = np.array(
            [8 * context + omitted for context in range(1, 8)],
            dtype=np.intp,
        )
        one[omitted] = predict_min_norm(model, x_all[query_rows])

    two = np.empty((len(pairs), 7, 2, 5), dtype=np.float64)
    for pair_index, (i, j) in enumerate(pairs):
        train_rows = np.array(
            [row for row in range(8) if row != i and row != j],
            dtype=np.intp,
        )
        model = fit_min_norm(x_all[train_rows], labels[train_rows])
        for context_index, context in enumerate(range(1, 8)):
            query_rows = np.array([8 * context + i, 8 * context + j], dtype=np.intp)
            two[pair_index, context_index] = predict_min_norm(
                model, x_all[query_rows]
            )

    return mean_pred, ls_pred, one, two


def main():
    pairs = list(itertools.combinations(range(8), 2))
    generated_labels = build_generated_labels()

    with np.load("输入.npz", allow_pickle=False) as data:
        keys = list(data.files)
        if "labels" not in keys:
            raise ValueError("missing labels array")
        labels = np.array(data["labels"], dtype=np.float64)
        if labels.shape != (64, 5):
            raise ValueError(f"unexpected labels shape: {labels.shape}")
        feature_keys = [key for key in keys if key != "labels"]

        with open("controls.json", "w", encoding="utf-8") as handle:
            handle.write("{")
            first_feature = True
            for key in feature_keys:
                x_all = np.array(data[key], dtype=np.float64)
                if x_all.ndim == 1:
                    x_all = x_all.reshape(-1, 1)
                if x_all.ndim != 2 or x_all.shape[0] != 64:
                    raise ValueError(
                        f"unexpected shape for {key}: {x_all.shape}"
                    )

                mean_pred, ls_pred, one, two = compute_feature(
                    x_all, labels, generated_labels, pairs
                )

                if not first_feature:
                    handle.write(",")
                first_feature = False
                handle.write(json.dumps(key, ensure_ascii=False))
                handle.write(":{")
                fields = (
                    ("mean", mean_pred),
                    ("ls", ls_pred),
                    ("one", one),
                    ("two", two),
                )
                for field_index, (field_name, value) in enumerate(fields):
                    if field_index:
                        handle.write(",")
                    handle.write(json.dumps(field_name))
                    handle.write(":")
                    json.dump(
                        value.tolist(),
                        handle,
                        ensure_ascii=False,
                        allow_nan=False,
                        separators=(",", ":"),
                    )
                handle.write("}")
            handle.write("}")

    print(f"feature_count={len(feature_keys)}")


if __name__ == "__main__":
    main()
