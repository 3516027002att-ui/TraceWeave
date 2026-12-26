import os

for _thread_env in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[_thread_env] = "1"

import json
import psutil
import numpy as np

MODELS = ("dec", "qwen", "bloom", "smol")
OUTPUT_NAME = "summary.json"
MIN_AVAILABLE_BYTES = 2.1 * (1024 ** 3)
MAX_CACHE_BYTES = 256 * (1024 ** 2)


def check_memory():
    available = psutil.virtual_memory().available
    if available < MIN_AVAILABLE_BYTES:
        raise RuntimeError(
            "available physical memory is below 2.1 GiB "
            f"({available} bytes available)"
        )


def make_hadamard():
    h = np.empty((8, 8), dtype=np.float64)
    for t in range(8):
        for c in range(8):
            if bin(t & c).count("1") & 1:
                h[t, c] = -1.0
            else:
                h[t, c] = 1.0
    return h


H8 = make_hadamard()


def resolve_layer(l_value, layers, files):
    try:
        layer = int(l_value)
    except (TypeError, ValueError) as exc:
        raise KeyError(f"invalid layer reference {l_value!r}") from exc

    layers_list = layers if isinstance(layers, list) else []
    layers_set = set()
    for item in layers_list:
        try:
            layers_set.add(int(item))
        except (TypeError, ValueError):
            pass

    if layers_set and layer not in layers_set and 0 <= layer < len(layers_list):
        alt = int(layers_list[layer])
        if str(alt) in files:
            return alt

    if str(layer) in files:
        return layer

    if 0 <= layer < len(layers_list):
        alt = int(layers_list[layer])
        if str(alt) in files:
            return alt

    raise KeyError(f"layer {l_value!r} not found in npz")


def empty_slot():
    return [None] * 16


def first_vector(slots):
    for slot in slots:
        if slot is None:
            continue
        for vector in slot:
            if vector is not None:
                return vector
    return None


def process_batch(model_dir, j, x):
    batch_id = f"{4 * j + x:03d}"
    json_path = os.path.join(model_dir, batch_id + ".json")
    npz_path = os.path.join(model_dir, batch_id + ".npz")

    with open(json_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    layers_meta = meta.get("layers", [])
    lp = meta["lp"]
    refs = meta["refs"]

    s_raw = np.empty((2, 8), dtype=np.float64)
    for o in range(2):
        base = o * 32
        for c in range(8):
            r2 = refs[base + c * 4 + 2]
            r3 = refs[base + c * 4 + 3]
            a2 = int(r2[2])
            b2 = int(r2[3])
            a3 = int(r3[2])
            b3 = int(r3[3])
            s_raw[o, c] = float(sum(lp[a2:b2]) - sum(lp[a3:b3]))

    s_all = np.empty((3, 8), dtype=np.float64)
    s_all[0, :] = s_raw[0, :]
    s_all[1, :] = s_raw[1, :]
    s_all[2, :] = 0.5 * (s_raw[0, :] + s_raw[1, :])
    s_coeffs = (s_all @ H8.T) / 8.0

    raw = [{}, {}]
    with np.load(npz_path, allow_pickle=False) as archive:
        files = set(archive.files)
        cache = {}
        cache_bytes = 0

        for o in range(2):
            base = o * 32
            layer_map = raw[o]
            for c in range(8):
                for u in range(2):
                    ref = refs[base + c * 4 + u]
                    layer = resolve_layer(ref[0], layers_meta, files)
                    a = int(ref[2])
                    b = int(ref[3])

                    arr = cache.get(layer)
                    if arr is None:
                        arr = archive[str(layer)]
                        if cache_bytes + int(arr.nbytes) <= MAX_CACHE_BYTES:
                            cache[layer] = arr
                            cache_bytes += int(arr.nbytes)

                    matrix = arr
                    if matrix.ndim > 2:
                        try:
                            w_index = int(ref[1])
                        except (TypeError, ValueError):
                            w_index = -1
                        if 0 <= w_index < matrix.shape[0]:
                            matrix = matrix[w_index]

                    vector = np.asarray(matrix[a:b], dtype=np.float64).mean(axis=0)
                    arr = None

                    slot = layer_map.get(layer)
                    if slot is None:
                        slot = empty_slot()
                        layer_map[layer] = slot
                    slot[u * 8 + c] = vector

        cache.clear()
        del cache, files

    all_layers = sorted(set(raw[0].keys()) | set(raw[1].keys()))
    o2_slots = {}

    for layer in all_layers:
        slot0 = raw[0].get(layer)
        slot1 = raw[1].get(layer)
        if first_vector((slot0, slot1)) is None:
            continue
        slot2 = empty_slot()
        for idx in range(16):
            v0 = slot0[idx] if slot0 is not None else None
            v1 = slot1[idx] if slot1 is not None else None
            if v0 is not None and v1 is not None:
                slot2[idx] = 0.5 * (v0 + v1)
            elif v0 is not None:
                slot2[idx] = 0.5 * v0
            elif v1 is not None:
                slot2[idx] = 0.5 * v1
        o2_slots[layer] = slot2

    results = []
    for o in range(3):
        layer_map = raw[o] if o < 2 else o2_slots
        norms_by_layer = {}
        v4_by_layer = {}
        v7_by_layer = {}

        for layer in sorted(layer_map.keys()):
            slot = layer_map[layer]
            ref_vec = first_vector((slot,))
            if ref_vec is None:
                continue
            dim = int(ref_vec.shape[0])
            stack = np.zeros((2, 8, dim), dtype=np.float64)
            for idx in range(16):
                vec = slot[idx]
                if vec is not None:
                    stack[idx // 8, idx % 8, :] = vec

            transformed = np.tensordot(H8, stack, axes=([1], [1])) / 8.0
            norms = np.linalg.norm(transformed, axis=2)

            norms_by_layer[str(layer)] = [
                [float(v) for v in norms[:, 0]],
                [float(v) for v in norms[:, 1]],
            ]
            v4_by_layer[layer] = transformed[4].copy()
            v7_by_layer[layer] = transformed[7].copy()

        results.append(
            {
                "s_coeffs": [float(v) for v in s_coeffs[o]],
                "norms": norms_by_layer,
                "v4": v4_by_layer,
                "v7": v7_by_layer,
            }
        )

    del raw, o2_slots
    return results


def cosine(a, b):
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def pair_cosines(left, right):
    out = []
    for o in range(3):
        row = {}
        common = sorted(set(left[o].keys()) & set(right[o].keys()))
        for layer in common:
            va = left[o][layer]
            vb = right[o][layer]
            row[layer] = [
                cosine(va[0], vb[0]),
                cosine(va[1], vb[1]),
            ]
        out.append(row)
    return out


def process_group(model_dir, j):
    fields = []
    cos111 = None
    cos100 = None
    x0_v = None
    x2_v = None

    for x in range(4):
        res = process_batch(model_dir, j, x)

        for o in range(3):
            fields.append(
                [
                    x,
                    o,
                    res[o]["s_coeffs"],
                    res[o]["norms"],
                ]
            )

        if x == 0:
            x0_v = [res[o]["v7"] for o in range(3)]
        elif x == 1:
            x1_v = [res[o]["v7"] for o in range(3)]
            cos111 = pair_cosines(x0_v, x1_v)
            x0_v = None
            x1_v = None
        elif x == 2:
            x2_v = [res[o]["v4"] for o in range(3)]
        else:
            x3_v = [res[o]["v4"] for o in range(3)]
            cos100 = pair_cosines(x2_v, x3_v)
            x2_v = None
            x3_v = None

        del res

    cos_rows = []
    for o in range(3):
        d111 = cos111[o]
        d100 = cos100[o]
        layers = sorted(set(d111.keys()) | set(d100.keys()))
        row = {}
        for layer in layers:
            c111 = d111.get(layer, [0.0, 0.0])
            c100 = d100.get(layer, [0.0, 0.0])
            row[str(layer)] = [
                [float(c111[0]), float(c100[0])],
                [float(c111[1]), float(c100[1])],
            ]
        cos_rows.append(row)

    return {"fields": fields, "cos": cos_rows}


def main():
    check_memory()

    if os.path.lexists(OUTPUT_NAME):
        raise FileExistsError(f"{OUTPUT_NAME} already exists; refusing to overwrite")

    summary = {}
    for model in MODELS:
        check_memory()
        items = []
        for j in range(12):
            check_memory()
            items.append(process_group(model, j))
        summary[model] = items

    text = json.dumps(
        summary,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )
    with open(OUTPUT_NAME, "x", encoding="utf-8", newline="") as f:
        f.write(text)


if __name__ == "__main__":
    main()
