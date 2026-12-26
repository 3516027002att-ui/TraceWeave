import os

for _name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[_name] = "1"

import json
import sys

import numpy as np
import psutil


CAP = "Capital goods"
CON = "Consumer goods"
WS_LIMIT = 500 * 1024 * 1024
AVAIL_LIMIT = 2100 * 1024 * 1024
PROC = psutil.Process()


def check_mem():
    if PROC.memory_info().rss > WS_LIMIT:
        raise MemoryError("working set exceeds 500 MiB")
    if psutil.virtual_memory().available < AVAIL_LIMIT:
        raise MemoryError("available memory below 2100 MiB")


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def batch_key(value):
    try:
        return (0, int(value))
    except Exception:
        return (1, str(value))


def slice_mean(array, a, b):
    part = np.asarray(array[a:b], dtype=np.float64)
    return part.mean(axis=0)


def cosine(a, b):
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def tag_digits(raw):
    if isinstance(raw, int):
        s = f"{raw:06d}"
    else:
        s = str(raw)
        if s.isdigit() and len(s) < 6:
            s = s.zfill(6)
    if len(s) != 6 or not s.isdigit():
        raise ValueError("invalid tag")
    return tuple(int(ch) for ch in s)


def is_train_month(month):
    s = str(month)
    parts = s.split("-")
    if len(parts) >= 2:
        try:
            return parts[0] == "2025" and 1 <= int(parts[1]) <= 3
        except Exception:
            return False
    if len(s) == 6 and s.isdigit():
        return s[:4] == "2025" and 1 <= int(s[4:6]) <= 3
    return False


def build_old_metadata(model, old_all):
    selected = {}
    layers = set()

    for bid in sorted(old_all.keys(), key=batch_key):
        rows = old_all[bid]
        selected_indices = []
        for idx, row in enumerate(rows):
            if (
                str(row[0]).startswith("2024")
                and str(row[2]) == "B"
                and row[3] in (CAP, CON)
            ):
                selected_indices.append(idx)

        if not selected_indices:
            continue

        meta = load_json(os.path.join("old", model, str(bid) + ".json"))
        for layer in meta.get("layers", []):
            layers.add(int(layer))
        refs = meta["refs"]

        occurrences = []
        for idx in selected_indices:
            row = rows[idx]
            ref = refs[idx]
            occurrences.append(
                (int(ref[2]), int(ref[3]), row[3], str(row[4]))
            )
        selected[bid] = occurrences

    return selected, layers


def build_new_metadata(model, cases_all):
    infos = []
    layers = set()

    for bid in sorted(cases_all.keys(), key=batch_key):
        rows = cases_all[bid]
        meta = load_json(os.path.join("new", model, str(bid) + ".json"))

        for layer in meta.get("layers", []):
            layers.add(int(layer))

        refs = meta["refs"]
        lp = np.asarray(meta["lp"], dtype=np.float64)

        pos = {}
        for idx, row in enumerate(rows):
            digits = tag_digits(row[2])
            ref = refs[idx]
            pos[digits] = (int(ref[2]), int(ref[3]))

        prob_rows = []
        for o in (0, 1):
            for i in (0, 1):
                for f in (0, 1):
                    for n in (0, 1):
                        for a in (0, 1):
                            a2, b2 = pos[(o, i, f, n, a, 2)]
                            a3, b3 = pos[(o, i, f, n, a, 3)]
                            first = float(lp[a2] - lp[a3])
                            total = float(
                                lp[a2:b2].sum() - lp[a3:b3].sum()
                            )
                            prob_rows.append(
                                [o, i, f, n, a, first, total]
                            )

        infos.append(
            {
                "bid": bid,
                "month": rows[0][0],
                "parent": rows[0][1],
                "pos": pos,
                "prob_rows": prob_rows,
            }
        )

    return infos, layers


def compute_v(model, selected, layer):
    sums = {CAP: {}, CON: {}}

    for bid in sorted(selected.keys(), key=batch_key):
        occurrences = selected[bid]
        npz_path = os.path.join("old", model, str(bid) + ".npz")
        with np.load(npz_path, allow_pickle=False) as data:
            arr = data[str(layer)]
            for a, b, p, title in occurrences:
                vec = slice_mean(arr, a, b)
                bucket = sums[p]
                item = bucket.get(title)
                if item is None:
                    bucket[title] = [vec.copy(), 1]
                else:
                    item[0] += vec
                    item[1] += 1
            del arr
        check_mem()

    category_means = {}
    for p in (CAP, CON):
        bucket = sums[p]
        if not bucket:
            raise ValueError("missing old direction data")
        acc = None
        for title in sorted(bucket.keys()):
            total, count = bucket[title]
            title_mean = total / float(count)
            if acc is None:
                acc = title_mean.copy()
            else:
                acc += title_mean
        acc /= float(len(bucket))
        category_means[p] = acc

    return category_means[CAP] - category_means[CON]


def process_model(model, old_all, cases_all):
    check_mem()
    selected, old_layers = build_old_metadata(model, old_all)
    infos, new_layers = build_new_metadata(model, cases_all)

    prob_output = [
        [info["month"], info["parent"], info["prob_rows"]]
        for info in infos
    ]
    layers = sorted(old_layers | new_layers)
    output = {"prob": prob_output}

    for layer in layers:
        check_mem()
        v = compute_v(model, selected, layer)
        dim = int(v.shape[0])

        stored_ds = []
        batch_meta = []

        for info in infos:
            check_mem()
            pos = info["pos"]
            npz_path = os.path.join(
                "new", model, str(info["bid"]) + ".npz"
            )

            with np.load(npz_path, allow_pickle=False) as data:
                arr = data[str(layer)]
                d_list = []
                d_meta = []

                for o in (0, 1):
                    for f in (0, 1):
                        for u in (0, 1):
                            for n in (0, 1):
                                for a in (0, 1):
                                    a0, b0 = pos[(o, 0, f, n, a, u)]
                                    a1, b1 = pos[(o, 1, f, n, a, u)]
                                    x0 = slice_mean(arr, a0, b0)
                                    x1 = slice_mean(arr, a1, b1)
                                    d = x0 - x1
                                    cv = cosine(d, v)
                                    nd = float(np.linalg.norm(d))
                                    d_list.append(d)
                                    d_meta.append(
                                        [o, f, u, n, a, cv, nd]
                                    )
                del arr

            ds = np.stack(d_list, axis=0)
            del d_list

            r_list = []
            comp_meta = []
            for o in (0, 1):
                for f in (0, 1):
                    for u in (0, 1):
                        r_idx = (o * 2 + f) * 2 + u
                        off = r_idx * 4
                        d00 = ds[off]
                        d01 = ds[off + 1]
                        d10 = ds[off + 2]
                        d11 = ds[off + 3]

                        m_vec = (d00 + d01 + d10 + d11) * 0.25
                        n_vec = (d00 + d01 - d10 - d11) * 0.25
                        a_vec = (d00 - d01 + d10 - d11) * 0.25
                        r_vec = (d00 - d01 - d10 + d11) * 0.25

                        r_list.append(r_vec)
                        comp_meta.append(
                            [
                                o,
                                f,
                                u,
                                float(np.linalg.norm(m_vec)),
                                float(np.linalg.norm(n_vec)),
                                float(np.linalg.norm(a_vec)),
                                float(np.linalg.norm(r_vec)),
                            ]
                        )

            for r_idx in range(8):
                c_other_f = cosine(r_list[r_idx], r_list[r_idx ^ 2])
                c_other_o = cosine(r_list[r_idx], r_list[r_idx ^ 4])
                comp_meta[r_idx].extend([c_other_f, c_other_o])
            del r_list

            stored_ds.append(ds)
            batch_meta.append(
                {
                    "month": info["month"],
                    "parent": info["parent"],
                    "d_meta": d_meta,
                    "comp_meta": comp_meta,
                }
            )
            check_mem()

        sum_w = np.zeros((2, 2, dim), dtype=np.float64)
        cnt_w = np.zeros((2, 2), dtype=np.int64)
        for info, ds in zip(infos, stored_ds):
            if not is_train_month(info["month"]):
                continue
            for o in (0, 1):
                for f in (0, 1):
                    for u in (0, 1):
                        off = ((o * 2 + f) * 2 + u) * 4
                        r_vec = (
                            ds[off]
                            - ds[off + 1]
                            - ds[off + 2]
                            + ds[off + 3]
                        ) * 0.25
                        sum_w[u, f] += r_vec
                        cnt_w[u, f] += 1

        w = np.zeros((2, 2, dim), dtype=np.float64)
        for u in (0, 1):
            for f in (0, 1):
                count = int(cnt_w[u, f])
                if count > 0:
                    w[u, f] = sum_w[u, f] / float(count)
        del sum_w, cnt_w

        layer_batches = []
        for ds, meta in zip(stored_ds, batch_meta):
            d_meta = meta["d_meta"]
            comp_meta = meta["comp_meta"]

            d_rows = []
            for row_idx in range(32):
                o, f, u, n, a, cv, nd = d_meta[row_idx]
                d = ds[row_idx]
                c0 = cosine(d, w[u, 0])
                c1 = cosine(d, w[u, 1])
                d_rows.append([o, f, u, n, a, cv, c0, c1, nd])

            comp_rows = []
            for r_idx in range(8):
                o, f, u, nm, nn, na, nr, c_f, c_o = comp_meta[r_idx]
                off = r_idx * 4
                r_vec = (
                    ds[off]
                    - ds[off + 1]
                    - ds[off + 2]
                    + ds[off + 3]
                ) * 0.25
                c0 = cosine(r_vec, w[u, 0])
                c1 = cosine(r_vec, w[u, 1])
                comp_rows.append(
                    [o, f, u, nm, nn, na, nr, c_f, c_o, c0, c1]
                )

            layer_batches.append(
                [meta["month"], meta["parent"], d_rows, comp_rows]
            )

        output[str(layer)] = layer_batches
        del stored_ds, batch_meta, w, v
        check_mem()

    return output


def write_output(model, output):
    text = json.dumps(
        output,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )
    payload = text.encode("utf-8")
    with open(model + ".json", "wb") as f:
        f.write(payload)


def main():
    args = sys.argv[1:]
    if not args:
        raise ValueError("missing model")

    existing = [
        arg
        for arg in args
        if os.path.isdir(os.path.join("old", arg))
        or os.path.isdir(os.path.join("new", arg))
    ]
    models = existing if existing else args

    for model in models:
        check_mem()
        old_all = load_json("old.json")
        cases_all = load_json("cases.json")
        output = process_model(model, old_all, cases_all)
        del old_all, cases_all
        write_output(model, output)
        del output
        check_mem()


if __name__ == "__main__":
    main()
