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

import gc
import json
import numpy as np
import psutil

MIB = 1024 * 1024
MIN_AVAILABLE_BYTES = 1700 * MIB
MAX_WORKINGSET_BYTES = 350 * MIB
THRESHOLD = 1e-8
MODELS = ("dec", "qwen", "bloom", "smol")


def _working_set_bytes(proc):
    info = proc.memory_info()
    return int(getattr(info, "wset", info.rss))


def _ensure_resources(proc):
    available = int(psutil.virtual_memory().available)
    if available < MIN_AVAILABLE_BYTES:
        raise MemoryError(
            f"available physical memory {available} bytes is below {MIN_AVAILABLE_BYTES} bytes"
        )
    ws = _working_set_bytes(proc)
    if ws > MAX_WORKINGSET_BYTES:
        raise MemoryError(
            f"process working set {ws} bytes exceeds {MAX_WORKINGSET_BYTES} bytes"
        )


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _last_two_ints(item):
    if isinstance(item, dict):
        for lk, hk in (("l", "h"), ("start", "end")):
            if (
                lk in item
                and hk in item
                and _is_int(item[lk])
                and _is_int(item[hk])
            ):
                return int(item[lk]), int(item[hk])

    values = []

    def walk(value):
        if isinstance(value, bool):
            return
        if isinstance(value, int):
            values.append(value)
        elif isinstance(value, dict):
            for val in value.values():
                walk(val)
        elif isinstance(value, (list, tuple)):
            for val in value:
                walk(val)

    walk(item)
    if len(values) < 2:
        raise ValueError(f"ref item has fewer than two integers: {item!r}")
    return int(values[-2]), int(values[-1])


def _load_batch(model, batch_number):
    stem = os.path.join(model, f"{batch_number:03d}")
    with open(stem + ".json", "r", encoding="utf-8") as fh:
        data = json.load(fh)

    lp = np.asarray(data["lp"], dtype=np.float64)
    if lp.ndim != 1:
        raise ValueError(f"{stem}.json: lp must be one-dimensional")
    n = int(lp.shape[0])

    refs = data["refs"]
    if isinstance(refs, dict):
        refs = list(refs.values())
    if len(refs) != 18:
        raise ValueError(f"{stem}.json: refs must contain 18 items, got {len(refs)}")

    pairs = []
    for item in refs:
        l, h = _last_two_ints(item)
        if l < 0 or h < l or h > n or h < 1:
            raise ValueError(
                f"{stem}.json: invalid slice [{l}, {h}) for len(lp)={n}"
            )
        pairs.append((l, h))

    key = "16" if model == "smol" else "12"
    with np.load(stem + ".npz", allow_pickle=False) as npz:
        mat = npz[key]
        if mat.ndim != 2 or int(mat.shape[0]) != n:
            raise ValueError(
                f"{stem}.npz: matrix shape {mat.shape} incompatible with len(lp)={n}"
            )
        dim = int(mat.shape[1])
        if dim < 1:
            raise ValueError(f"{stem}.npz: matrix has no feature columns")

        row_indices = np.fromiter(
            (h - 1 for _, h in pairs), dtype=np.intp, count=18
        )
        rows = np.asarray(mat[row_indices, :], dtype=np.float64)
        del mat

    del data, refs
    return lp, pairs, rows, dim


def _build_labels():
    labels = np.empty((3, 3, 4), dtype=np.int64)
    for g in range(3):
        for z in range(4):
            a = z // 2
            b = z % 2
            for q in range(3):
                if q == 0:
                    y = a if g == 2 else 1 - a
                elif q == 1:
                    y = (1 - b) if g == 2 else b
                else:
                    y = 1 if a != b else 0
                labels[g, q, z] = y
    return labels


def _compute_metrics(S, Y):
    sign = (2.0 * Y.astype(np.float64) - 1.0)[:, None, :, :]
    correct = sign * S > THRESHOLD

    hit = np.sum(correct, axis=3, dtype=np.int64)
    joint = np.sum(np.all(correct, axis=2), axis=2, dtype=np.int64)

    s0 = S[:, :, 0, :]
    s1 = S[:, :, 1, :]
    valid = (np.abs(s0) > THRESHOLD) & (np.abs(s1) > THRESHOLD)
    prediction = ((s0 > 0.0) == (s1 > 0.0)).astype(np.int64)
    y2 = Y[:, 2, :][:, None, :]
    compose = np.sum(valid & (prediction == y2), axis=2, dtype=np.int64)
    return hit, joint, compose


def _compute_group(E, V, g, vec_g, S):
    x0 = vec_g[:, :, :, 0, :]
    x1 = vec_g[:, :, :, 1, :]
    x2 = vec_g[:, :, :, 2, :]
    x3 = vec_g[:, :, :, 3, :]

    d0 = ((x0 - x2) + (x1 - x3)) / 4.0
    d1 = ((x0 - x1) + (x2 - x3)) / 4.0
    d2 = ((x0 - x1) - (x2 - x3)) / 4.0

    E[g, :, :, :3, 0] = np.sum(d0 * d0, axis=-1)
    E[g, :, :, :3, 1] = np.sum(d1 * d1, axis=-1)
    E[g, :, :, :3, 2] = np.sum(d2 * d2, axis=-1)
    del d0, d1, d2, x0, x1, x2, x3

    mean_vec = vec_g.mean(axis=3, keepdims=True)
    dev_vec = vec_g - mean_vec
    sq_norm = np.sum(dev_vec * dev_vec, axis=-1)
    V[g, :, :, :3] = sq_norm.mean(axis=-1)
    del mean_vec, dev_vec, sq_norm

    sg = S[g]
    s0 = sg[:, :, 0]
    s1 = sg[:, :, 1]
    s2 = sg[:, :, 2]
    s3 = sg[:, :, 3]

    d0 = ((s0 - s2) + (s1 - s3)) / 4.0
    d1 = ((s0 - s1) + (s2 - s3)) / 4.0
    d2 = ((s0 - s1) - (s2 - s3)) / 4.0
    E[g, :, :, 3, 0] = d0 * d0
    E[g, :, :, 3, 1] = d1 * d1
    E[g, :, :, 3, 2] = d2 * d2

    dev_scalar = sg - sg.mean(axis=-1, keepdims=True)
    V[g, :, :, 3] = (dev_scalar * dev_scalar).mean(axis=-1)

    e_sum = E[g].sum(axis=-1)
    vmax = max(abs(float(vec_g.max())), abs(float(vec_g.min())))
    smax = max(abs(float(sg.max())), abs(float(sg.min())))
    scale = max(1.0, vmax * vmax * int(vec_g.shape[-1]), smax * smax)
    error = float(np.max(np.abs(e_sum - V[g])))
    if error > 1e-9 * scale:
        raise FloatingPointError(
            f"E/V precision check failed at g={g}: error={error}, scale={scale}"
        )


def _process_model(model, proc):
    S = np.empty((3, 2, 3, 4), dtype=np.float64)
    E = np.empty((3, 2, 3, 4, 3), dtype=np.float64)
    V = np.empty((3, 2, 3, 4), dtype=np.float64)

    for g in range(3):
        vec_g = None
        for z in range(4):
            batch_number = 4 * g + z
            _ensure_resources(proc)
            lp, pairs, rows, dim = _load_batch(model, batch_number)

            for w in range(2):
                for q in range(3):
                    base = (w * 3 + q) * 3
                    l1, h1 = pairs[base + 1]
                    l2, h2 = pairs[base + 2]
                    S[g, w, q, z] = np.sum(
                        lp[l1:h1], dtype=np.float64
                    ) - np.sum(lp[l2:h2], dtype=np.float64)

            if vec_g is None:
                vec_g = np.empty((2, 3, 3, 4, dim), dtype=np.float64)
            elif int(vec_g.shape[-1]) != dim:
                raise ValueError(f"{model}: inconsistent feature dimension")

            for w in range(2):
                for q in range(3):
                    base = (w * 3 + q) * 3
                    vec_g[w, q, 0, z, :] = rows[base + 0]
                    vec_g[w, q, 1, z, :] = rows[base + 1]
                    vec_g[w, q, 2, z, :] = rows[base + 2]

            del lp, pairs, rows

        _ensure_resources(proc)
        _compute_group(E, V, g, vec_g, S)
        del vec_g

    Y = _build_labels()
    for name, arr in (("S", S), ("E", E), ("V", V)):
        if not np.all(np.isfinite(arr)):
            raise FloatingPointError(f"{model}: non-finite values in {name}")

    hit, joint, compose = _compute_metrics(S, Y)
    return {
        "S": S.tolist(),
        "E": E.tolist(),
        "V": V.tolist(),
        "Y": Y.tolist(),
        "hit": hit.tolist(),
        "joint": joint.tolist(),
        "compose": compose.tolist(),
    }


def main():
    if os.path.exists("result.json"):
        raise FileExistsError("result.json already exists")

    proc = psutil.Process()
    _ensure_resources(proc)
    results = {}

    for model in MODELS:
        _ensure_resources(proc)
        results[model] = _process_model(model, proc)
        gc.collect()
        _ensure_resources(proc)

    _ensure_resources(proc)
    payload = json.dumps(
        results,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )
    with open("result.json", "x", encoding="utf-8") as fh:
        fh.write(payload)


if __name__ == "__main__":
    main()
