import os

for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[_var] = "1"

import json
from pathlib import Path

import numpy as np


def build_pairs(lab8):
    pairs_by_target = []
    for t in range(3):
        pairs = []
        for i in range(8):
            if lab8[i, t] != 1:
                continue
            others = [u for u in range(3) if u != t]
            candidates = []
            for j in range(8):
                if lab8[j, t] != -1:
                    continue
                if all(lab8[j, u] == lab8[i, u] for u in others):
                    candidates.append(j)
            if len(candidates) == 1:
                pairs.append((i, candidates[0]))
        pairs.sort(key=lambda ij: ij[0])
        pairs_by_target.append(pairs)
    return pairs_by_target


def add_anomaly(anomalies, text):
    if len(anomalies) < 200:
        anomalies.append(text)


def process_feature(a, lab8, pairs_by_target, block_ok):
    out = np.zeros((3, 4, 2, 3, 7, 2), dtype=np.float64)
    a8 = a[:8]
    dim = a.shape[1]

    # A row-constant feature has zero centered training data in every split.
    if block_ok and np.all(a8 == a8[0]):
        return out, True

    full_rows = tuple(range(8))
    cache = {}

    for t in range(3):
        target_pairs = pairs_by_target[t]
        if len(target_pairs) != 4:
            continue
        for p, (i, j) in enumerate(target_pairs):
            for tr in range(2):
                if tr == 0:
                    train_rows = tuple(r for r in range(8) if r != i and r != j)
                    train_pairs = [
                        pair for q, pair in enumerate(target_pairs) if q != p
                    ]
                else:
                    train_rows = full_rows
                    train_pairs = target_pairs

                entry = cache.get(train_rows)
                if entry is None:
                    rows_arr = a8[list(train_rows)]
                    mu = rows_arr.mean(axis=0)
                    xc = rows_arr - mu
                    entry = [mu, xc, None]
                    cache[train_rows] = entry
                mu, xc, svd_data = entry

                train_labels = lab8[list(train_rows), t].astype(np.float64)
                test_indices = [8 * c + i for c in range(1, 8)] + [
                    8 * c + j for c in range(1, 8)
                ]
                xte = a[test_indices] - mu

                # Method 1: positive-class mean minus negative-class mean.
                pos = train_labels == 1.0
                neg = train_labels == -1.0
                direction = xc[pos].mean(axis=0) - xc[neg].mean(axis=0)
                denom1 = float(np.dot(direction, direction))
                if denom1 <= 1e-12:
                    reading1 = np.zeros(14, dtype=np.float64)
                else:
                    reading1 = (xte @ direction) / denom1
                out[t, p, tr, 0, :, 0] = reading1[:7]
                out[t, p, tr, 0, :, 1] = reading1[7:]

                # Method 3: mean of unitized matched-pair differences.
                row_position = {row: pos_idx for pos_idx, row in enumerate(train_rows)}
                unit_sum = np.zeros(dim, dtype=np.float64)
                raw_sum = np.zeros(dim, dtype=np.float64)
                npairs = len(train_pairs)
                if npairs > 0:
                    for ip, jp in train_pairs:
                        diff = (
                            xc[row_position[ip]]
                            - xc[row_position[jp]]
                        )
                        raw_sum += diff
                        norm = float(np.sqrt(np.dot(diff, diff)))
                        if norm > 1e-12:
                            unit_sum += diff / norm
                    direction3 = unit_sum / npairs
                    avg_diff = raw_sum / npairs
                    denom3 = 0.5 * float(np.dot(avg_diff, direction3))
                    if denom3 <= 1e-12:
                        reading3 = np.zeros(14, dtype=np.float64)
                    else:
                        reading3 = (xte @ direction3) / denom3
                else:
                    reading3 = np.zeros(14, dtype=np.float64)
                out[t, p, tr, 2, :, 0] = reading3[:7]
                out[t, p, tr, 2, :, 1] = reading3[7:]

                # Method 2: truncated-SVD minimum-norm regression.
                if svd_data is None:
                    if not np.any(xc):
                        svd_data = (
                            None,
                            None,
                            None,
                        )
                    else:
                        u, s, vt = np.linalg.svd(xc, full_matrices=False)
                        if s.size:
                            keep = s > (s[0] * 1e-4)
                        else:
                            keep = np.zeros(0, dtype=bool)
                        if np.any(keep):
                            svd_data = (
                                u[:, keep],
                                s[keep],
                                vt[keep, :],
                            )
                        else:
                            svd_data = (
                                None,
                                None,
                                None,
                            )
                    entry[2] = svd_data

                uk, sk, vtk = svd_data
                if uk is None:
                    reading2 = np.zeros(14, dtype=np.float64)
                else:
                    coeff = uk.T @ train_labels
                    proj = (xte @ vtk.T) / sk[None, :]
                    reading2 = proj @ coeff
                out[t, p, tr, 1, :, 0] = reading2[:7]
                out[t, p, tr, 1, :, 1] = reading2[7:]

    return out, False


def main():
    base = Path(__file__).resolve().parent
    input_path = base / "输入.npz"
    output_path = base / "margins.json"

    anomalies = []
    result = {}
    feature_count = 0
    constant_count = 0
    block_anomaly_count = 0
    nonfinite_count = 0

    with np.load(input_path, allow_pickle=False) as data:
        files = list(data.files)
        labels_key = None
        if "labels" in files:
            labels_key = "labels"
        elif "labels.npy" in files:
            labels_key = "labels.npy"
        if labels_key is None:
            add_anomaly(anomalies, "labels.npy: missing")
            raise SystemExit("labels.npy missing")

        labels = np.asarray(data[labels_key])
        if (
            labels.ndim != 2
            or labels.shape[0] != 64
            or labels.shape[1] < 3
        ):
            add_anomaly(
                anomalies,
                f"labels.npy: invalid shape {tuple(labels.shape)}",
            )
        if labels.ndim != 2 or labels.shape[1] < 3:
            raise SystemExit("labels.npy has fewer than 3 columns")

        lab3_all = labels[:, :3]
        if not np.all((lab3_all == 1) | (lab3_all == -1)):
            add_anomaly(anomalies, "labels.npy: first 3 columns not all +1/-1")

        lab8 = labels[:8, :3].astype(np.int64)
        if lab8.shape == (8, 3):
            combos = {tuple(int(x) for x in row) for row in lab8}
            expected = {
                (int(a), int(b), int(c))
                for a in (-1, 1)
                for b in (-1, 1)
                for c in (-1, 1)
            }
            if combos != expected:
                add_anomaly(anomalies, "labels.npy: first 8 rows not exhaustive")
        pairs_by_target = build_pairs(lab8)
        for t in range(3):
            if len(pairs_by_target[t]) != 4:
                add_anomaly(
                    anomalies,
                    f"labels.npy: target {t} pair count {len(pairs_by_target[t])}",
                )

        for name in files:
            if name == labels_key:
                continue
            stem = name[:-4] if name.endswith(".npy") else name
            try:
                arr = np.asarray(data[name], dtype=np.float64)
            except Exception as exc:
                add_anomaly(anomalies, f"{stem}: load failed: {exc}")
                continue

            feature_count += 1

            if arr.ndim != 2 or arr.shape[0] != 64 or arr.shape[1] < 1:
                add_anomaly(
                    anomalies,
                    f"{stem}: invalid shape {tuple(arr.shape)}",
                )
            if arr.ndim == 2 and arr.shape[0] == 64 and arr.shape[1] >= 1:
                finite = bool(np.isfinite(arr).all())
                if not finite:
                    nonfinite_count += 1
                    add_anomaly(anomalies, f"{stem}: non-finite values")

                block_ok = all(
                    np.array_equal(arr[:8], arr[8 * c : 8 * c + 8])
                    for c in range(1, 8)
                )
                if not block_ok:
                    block_anomaly_count += 1
                    add_anomaly(anomalies, f"{stem}: 8-row blocks not repeated")

                out, is_const = process_feature(
                    arr,
                    lab8,
                    pairs_by_target,
                    block_ok,
                )
                if is_const:
                    constant_count += 1
                if not np.isfinite(out).all():
                    add_anomaly(anomalies, f"{stem}: non-finite output")
                result[stem] = out.tolist()
            else:
                result[stem] = np.zeros(
                    (3, 4, 2, 3, 7, 2), dtype=np.float64
                ).tolist()

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(
            result,
            f,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        )

    summary = {
        "feature_count": feature_count,
        "anomalies": anomalies,
        "constant_feature_arrays": constant_count,
        "block_anomaly_count": block_anomaly_count,
        "nonfinite_count": nonfinite_count,
    }
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
