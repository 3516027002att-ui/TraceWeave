import os
import sys
import json
import ctypes
import re

for _name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_name] = "1"


class MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def available_physical_bytes():
    if os.name == "nt":
        status = MEMORYSTATUSEX()
        status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise RuntimeError("GlobalMemoryStatusEx failed")
        return int(status.ullAvailPhys)
    with open("/proc/meminfo", "r", encoding="ascii") as handle:
        for line in handle:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    raise RuntimeError("cannot determine available physical memory")


avail = available_physical_bytes()
if avail <= 2200 * 1024 * 1024:
    print(
        "insufficient available physical memory: %.2f MiB <= 2200 MiB; stop"
        % (avail / (1024.0 * 1024.0))
    )
    sys.exit(1)

import numpy as np


BASE = os.path.dirname(os.path.abspath(__file__))
INPUTS_PATH = os.path.join(BASE, "inputs.json")
EXEC_DIR = os.path.join(BASE, "执行")
MODELS = ("dec", "qwen", "bloom", "smol")
TRAIN_N = 8


def parse_targets(body):
    comps = re.findall(r"\b(less|more)\b", body)
    if len(comps) != 2:
        raise ValueError("expected two less/more comparatives: %r" % (body,))
    a = 1.0 if comps[0] == "less" else -1.0
    b = 1.0 if comps[1] == "less" else -1.0
    first_than = re.search(r"\bthan\b", body)
    if first_than is None:
        raise ValueError("missing than: %r" % (body,))
    o = 1.0 if re.match(r"\s*\$", body[first_than.end():]) else -1.0
    if o > 0.0:
        d = b
        m = a
    else:
        d = a
        m = b
    return [a, b, o, d, m]


def fit_feature(X, labels):
    # X: (64, d) float64; labels: (64, 5) float64
    X_train = X[:TRAIN_N]
    Y_train = labels[:TRAIN_N]
    mu = X_train.mean(axis=0, dtype=np.float64)
    Xc = X - mu
    Xc_train = X_train - mu

    mean_out = np.zeros((X.shape[0], 5), dtype=np.float64)
    for t in range(5):
        y = Y_train[:, t]
        pos = y > 0.0
        neg = y < 0.0
        if not np.any(pos) or not np.any(neg):
            continue
        w = X_train[pos].mean(axis=0) - X_train[neg].mean(axis=0)
        denom = float(np.dot(w, w))
        if denom > 1e-12:
            mean_out[:, t] = (Xc @ w) / denom

    all_same = bool(np.all(X_train == X_train[0]))
    rank = 0
    if all_same:
        ls_out = np.zeros((X.shape[0], 5), dtype=np.float64)
    else:
        K = Xc_train @ Xc_train.T
        eigvals, eigvecs = np.linalg.eigh(K)
        max_eig = float(eigvals[-1])
        mask = (eigvals > max_eig * 1e-8) & (eigvals > 0.0)
        rank = int(np.count_nonzero(mask))
        if rank == 0:
            ls_out = np.zeros((X.shape[0], 5), dtype=np.float64)
        else:
            U = eigvecs[:, mask]
            inv = 1.0 / eigvals[mask]
            coef = U @ (inv[:, None] * (U.T @ Y_train))
            K_all = Xc @ Xc_train.T
            ls_out = K_all @ coef

    return {
        "rank": rank,
        "mean": mean_out.tolist(),
        "ls": ls_out.tolist(),
    }


def main():
    with open(INPUTS_PATH, "r", encoding="utf-8") as handle:
        inputs = json.load(handle)

    row_ids = [item["id"] for item in inputs]
    row_index = {rid: i for i, rid in enumerate(row_ids)}
    if len(row_ids) != 64 or len(row_index) != 64:
        raise ValueError("inputs.json must contain 64 unique rows")

    labels = np.asarray(
        [parse_targets(item["body"]) for item in inputs], dtype=np.float64
    )
    if labels.shape != (64, 5):
        raise ValueError("bad labels shape")
    if not np.all((labels == 1.0) | (labels == -1.0)):
        raise ValueError("labels must be +/-1")

    result_models = {}

    for model in MODELS:
        model_dir = os.path.join(EXEC_DIR, model)
        diffs = np.full((64, 6), np.nan, dtype=np.float64)
        hidden = {}
        layers_ref = None

        for g in range(16):
            tag = "%03d" % g
            json_path = os.path.join(model_dir, tag + ".json")
            npz_path = os.path.join(model_dir, tag + ".npz")
            with open(json_path, "r", encoding="utf-8") as handle:
                batch = json.load(handle)
            meta = batch["meta"]
            layers = tuple(meta["layers"])
            if layers_ref is None:
                layers_ref = layers
            elif layers != layers_ref:
                raise ValueError("inconsistent layers in %s/%s" % (model, tag))

            answers = batch["answers"]
            if len(answers) != 24:
                raise ValueError("expected 24 answers in %s/%s" % (model, tag))
            seen = set()
            for entry in answers:
                rid = entry["row"]
                col = int(entry["col"])
                if rid not in row_index:
                    raise ValueError("unknown row %r" % (rid,))
                if col < 0 or col >= 6 or (rid, col) in seen:
                    raise ValueError("bad answer slot in %s/%s" % (model, tag))
                seen.add((rid, col))
                diffs[row_index[rid], col] = float(entry["difference"])

            batch_rows = ["%03d%d" % (g, r) for r in range(4)]
            batch_global = []
            for rid in batch_rows:
                if rid not in row_index:
                    raise ValueError("missing batch row %r" % (rid,))
                batch_global.append(row_index[rid])

            with np.load(npz_path) as archive:
                for layer in layers:
                    key = str(layer)
                    if key not in archive.files:
                        raise ValueError("missing layer %s in %s/%s" % (key, model, tag))
                    arr = archive[key]
                    if arr.shape[0] != 40:
                        raise ValueError("bad npz rows in %s/%s/%s" % (model, tag, key))
                    arr64 = arr.astype(np.float64)
                    if layer not in hidden:
                        hidden[layer] = np.empty(
                            (64, 10, arr64.shape[1]), dtype=np.float64
                        )
                    elif hidden[layer].shape[2] != arr64.shape[1]:
                        raise ValueError("bad hidden width")
                    hidden[layer][batch_global, :, :] = arr64.reshape(
                        4, 10, arr64.shape[1]
                    )

        if not np.all(np.isfinite(diffs)):
            raise ValueError("incomplete differences for %s" % (model,))
        if not np.all(np.isfinite(labels)):
            raise ValueError("non-finite labels")

        stats = {}
        stats["six"] = fit_feature(diffs, labels)

        three = np.empty((64, 3), dtype=np.float64)
        three[:, 0] = diffs[:, 0] - diffs[:, 1]
        three[:, 1] = diffs[:, 2] - diffs[:, 3]
        three[:, 2] = diffs[:, 4] - diffs[:, 5]
        stats["three"] = fit_feature(three, labels)

        for layer in layers_ref:
            h = hidden[layer]
            first = h[:, 0, :]
            nxt = h[:, 1, :]
            second = h[:, 2, :]
            end = h[:, 3, :]
            q = h[:, 4:10, :]
            delta = np.concatenate(
                [
                    q[:, 0, :] - q[:, 1, :],
                    q[:, 2, :] - q[:, 3, :],
                    q[:, 4, :] - q[:, 5, :],
                ],
                axis=1,
            )
            body = np.concatenate([first, nxt, second, end], axis=1)
            allf = np.concatenate([body, delta], axis=1)

            names_and_values = (
                ("first.%d" % layer, first),
                ("next.%d" % layer, nxt),
                ("second.%d" % layer, second),
                ("end.%d" % layer, end),
                ("delta.%d" % layer, delta),
                ("body.%d" % layer, body),
                ("all.%d" % layer, allf),
            )
            for name, values in names_and_values:
                stats[name] = fit_feature(values, labels)

        result_models[model] = stats

    result = {"labels": labels.tolist(), "models": result_models}
    out_path = os.path.join(BASE, "predictions.json")
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


if __name__ == "__main__":
    main()
