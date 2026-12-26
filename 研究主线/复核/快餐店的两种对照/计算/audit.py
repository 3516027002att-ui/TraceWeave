import os

for _name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "BLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLAS",
    "OMP",
):
    os.environ[_name] = "1"

import json
import math
import sys
import traceback
import zipfile

import numpy as np


def field(line, start, end):
    return line[start - 1:end].strip()


def pnum(text):
    if text == "" or text == ".":
        return None
    return float(text)


def pint(text):
    return int(text)


def load_records():
    with zipfile.ZipFile("njmin.zip", "r") as zf:
        raw = zf.read("public.dat").decode("utf-8")
    lines = raw.splitlines()
    records = []
    for ln, line in enumerate(lines, 1):
        rec = {
            "line": ln,
            "sheet": field(line, 1, 3),
            "chain": pint(field(line, 5, 5)),
            "co_owned": pint(field(line, 7, 7)),
            "state": pint(field(line, 9, 9)),
            "southj": pint(field(line, 11, 11)),
            "centralj": pint(field(line, 13, 13)),
            "pa1": pint(field(line, 17, 17)),
            "pa2": pint(field(line, 19, 19)),
            "empft": pnum(field(line, 26, 30)),
            "emppt": pnum(field(line, 32, 36)),
            "nmgrs": pnum(field(line, 38, 42)),
            "wage1": pnum(field(line, 44, 48)),
            "status2": pint(field(line, 110, 110)),
            "empft2": pnum(field(line, 122, 126)),
            "emppt2": pnum(field(line, 128, 132)),
            "nmgrs2": pnum(field(line, 134, 138)),
            "wage2": pnum(field(line, 140, 144)),
        }
        if (
            rec["empft"] is not None
            and rec["emppt"] is not None
            and rec["nmgrs"] is not None
        ):
            rec["fte1"] = rec["empft"] + rec["nmgrs"] + 0.5 * rec["emppt"]
        else:
            rec["fte1"] = None
        if rec["status2"] == 3:
            rec["fte2"] = 0.0
        elif rec["status2"] == 1:
            if (
                rec["empft2"] is not None
                and rec["emppt2"] is not None
                and rec["nmgrs2"] is not None
            ):
                rec["fte2"] = (
                    rec["empft2"] + rec["nmgrs2"] + 0.5 * rec["emppt2"]
                )
            else:
                rec["fte2"] = None
        else:
            rec["fte2"] = None
        if rec["status2"] in (2, 3, 4, 5):
            rec["fte2_r5"] = 0.0
        elif rec["status2"] == 1:
            rec["fte2_r5"] = rec["fte2"]
        else:
            rec["fte2_r5"] = None
        records.append(rec)
    return records


def write_json(path, obj):
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(
            obj,
            fh,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        )


def build_result(records, models):
    nrec = len(records)
    state = np.array([r["state"] for r in records], dtype=np.int64)
    wage1 = np.array(
        [np.nan if r["wage1"] is None else r["wage1"] for r in records],
        dtype=np.float64,
    )
    fte1 = np.array(
        [np.nan if r["fte1"] is None else r["fte1"] for r in records],
        dtype=np.float64,
    )
    fte2 = np.array(
        [np.nan if r["fte2"] is None else r["fte2"] for r in records],
        dtype=np.float64,
    )
    fte2_r5 = np.array(
        [np.nan if r["fte2_r5"] is None else r["fte2_r5"] for r in records],
        dtype=np.float64,
    )
    fte1_ok = ~np.isnan(fte1)
    fte2_ok = ~np.isnan(fte2)
    fte2_r5_ok = ~np.isnan(fte2_r5)
    fte1_fill = np.where(fte1_ok, fte1, 0.0)
    fte2_fill = np.where(fte2_ok, fte2, 0.0)
    fte2_r5_fill = np.where(fte2_r5_ok, fte2_r5, 0.0)

    state0 = state == 0
    state1 = state == 1
    masks = [
        state0,  # PA
        state1,  # NJ
        state1 & np.isfinite(wage1) & (wage1 == 4.25),  # L
        state1
        & np.isfinite(wage1)
        & (wage1 >= 4.26)
        & (wage1 <= 4.99),  # M
        state1 & np.isfinite(wage1) & (wage1 >= 5.00),  # H
    ]
    group_names = ["PA", "NJ", "L", "M", "H"]

    def row_group_stats(row_id, mask):
        if row_id == 1:
            sel = mask & fte1_ok
            n = int(sel.sum())
            if n == 0:
                raise RuntimeError("empty sample for row 1")
            w1 = np.zeros(nrec, dtype=np.float64)
            w2 = np.zeros(nrec, dtype=np.float64)
            w1[sel] = 1.0 / n
        elif row_id == 2:
            sel = mask & fte2_ok
            n = int(sel.sum())
            if n == 0:
                raise RuntimeError("empty sample for row 2")
            w1 = np.zeros(nrec, dtype=np.float64)
            w2 = np.zeros(nrec, dtype=np.float64)
            w2[sel] = 1.0 / n
        elif row_id == 4:
            sel = mask & fte1_ok & fte2_ok
            n = int(sel.sum())
            if n == 0:
                raise RuntimeError("empty sample for row 4")
            w1 = np.zeros(nrec, dtype=np.float64)
            w2 = np.zeros(nrec, dtype=np.float64)
            w1[sel] = -1.0 / n
            w2[sel] = 1.0 / n
        elif row_id == 5:
            sel = mask & fte1_ok & fte2_r5_ok
            n = int(sel.sum())
            if n == 0:
                raise RuntimeError("empty sample for row 5")
            w1 = np.zeros(nrec, dtype=np.float64)
            w2 = np.zeros(nrec, dtype=np.float64)
            w1[sel] = -1.0 / n
            w2[sel] = 1.0 / n
        else:
            raise RuntimeError("unknown row")
        return w1, w2, n

    def expand_groups(group_pairs):
        w1s = [p[0] for p in group_pairs]
        w2s = [p[1] for p in group_pairs]
        w1s.append(w1s[1] - w1s[0])  # NJ - PA
        w1s.append(w1s[2] - w1s[4])  # L - H
        w1s.append(w1s[3] - w1s[4])  # M - H
        w2s.append(w2s[1] - w2s[0])
        w2s.append(w2s[2] - w2s[4])
        w2s.append(w2s[3] - w2s[4])
        return np.stack(w1s, axis=0), np.stack(w2s, axis=0)

    weights1 = {}
    weights2 = {}
    group_samples = {}
    for row_id in (1, 2, 4, 5):
        pairs = []
        counts = []
        for mask in masks:
            w1, w2, n = row_group_stats(row_id, mask)
            pairs.append((w1, w2))
            counts.append(n)
        a1, a2 = expand_groups(pairs)
        weights1[row_id] = a1
        weights2[row_id] = a2
        group_samples[row_id] = counts

    weights1[3] = weights1[2] - weights1[1]
    weights2[3] = weights2[2] - weights2[1]

    second_for_row = {
        1: fte2_fill,
        2: fte2_fill,
        3: fte2_fill,
        4: fte2_fill,
        5: fte2_r5_fill,
    }
    means_arr = np.zeros((5, 8), dtype=np.float64)
    weights_arr = np.zeros((5, 8, 2 * nrec), dtype=np.float64)
    for row_id in (1, 2, 3, 4, 5):
        a1 = weights1[row_id]
        a2 = weights2[row_id]
        weights_arr[row_id - 1, :, :nrec] = a1
        weights_arr[row_id - 1, :, nrec:] = a2
        means_arr[row_id - 1, :] = a1 @ fte1_fill + a2 @ second_for_row[row_id]

    samples = [
        group_samples[1],
        group_samples[2],
        group_samples[4],
        group_samples[5],
    ]

    sheet_lines = {}
    for rec in records:
        sheet_lines.setdefault(rec["sheet"], []).append(rec["line"])
    duplicates = {
        k: v for k, v in sorted(sheet_lines.items(), key=lambda kv: int(kv[0])) if len(v) > 1
    }

    status_counter = {}
    for rec in records:
        key = str(rec["status2"])
        status_counter[key] = status_counter.get(key, 0) + 1
    status = {k: status_counter[k] for k in sorted(status_counter, key=lambda x: int(x))}

    keep = fte1_ok & fte2_ok & np.isfinite(wage1)
    wage2 = np.array(
        [np.nan if r["wage2"] is None else r["wage2"] for r in records],
        dtype=np.float64,
    )
    keep = keep & np.isfinite(wage2)
    idx = np.flatnonzero(keep)
    n = int(idx.size)
    y = fte2[idx] - fte1[idx]
    g = np.where(
        state[idx] == 0,
        0.0,
        np.maximum(0.0, (5.05 - wage1[idx]) / wage1[idx]),
    )
    Ncol = state[idx].astype(np.float64)
    chain = np.array([records[i]["chain"] for i in idx], dtype=np.int64)
    co = np.array([records[i]["co_owned"] for i in idx], dtype=np.float64)
    c2 = (chain == 2).astype(np.float64)
    c3 = (chain == 3).astype(np.float64)
    c4 = (chain == 4).astype(np.float64)
    southj = np.array([records[i]["southj"] for i in idx], dtype=np.float64)
    centralj = np.array([records[i]["centralj"] for i in idx], dtype=np.float64)
    pa1 = np.array([records[i]["pa1"] for i in idx], dtype=np.float64)
    pa2 = np.array([records[i]["pa2"] for i in idx], dtype=np.float64)

    gbar = float(g[state[idx] == 1].mean())
    ybar = float(y.mean())
    ysd = float(np.std(y, ddof=1))

    result = {
        "count": nrec,
        "duplicates": duplicates,
        "status": status,
        "samples": samples,
        "means": means_arr.tolist(),
        "weights": weights_arr.tolist(),
        "indices": [int(i + 1) for i in idx],
        "gbar": gbar,
        "ybar": ybar,
        "ysd": ysd,
        "models": models,
    }
    return result, (g, Ncol, c2, c3, c4, co, southj, centralj, pa1, pa2), y, idx


def fit_models(design, y, idx, nrec):
    g, Ncol, c2, c3, c4, co, southj, centralj, pa1, pa2 = design
    C = [("c2", c2), ("c3", c3), ("c4", c4), ("CO_OWNED", co)]
    R = [
        ("SOUTHJ", southj),
        ("CENTRALJ", centralj),
        ("PA1", pa1),
        ("PA2", pa2),
    ]
    specs = [
        ("N", [("N", Ncol)]),
        ("N+C", [("N", Ncol)] + C),
        ("G", [("G", g)]),
        ("G+C", [("G", g)] + C),
        ("G+C+R", [("G", g)] + C + R),
        ("G+N", [("G", g), ("N", Ncol)]),
        ("G+N+C", [("G", g), ("N", Ncol)] + C),
        ("G+N+C+R", [("G", g), ("N", Ncol)] + C + R),
    ]
    n = int(y.size)
    ones = np.ones(n, dtype=np.float64)
    models = []
    rank_error = None
    for model_no, (name, cols) in enumerate(specs, 1):
        names = ["intercept"] + [nm for nm, _ in cols]
        X = np.column_stack([ones] + [v for _, v in cols])
        p = X.shape[1]
        rank = int(np.linalg.matrix_rank(X))
        if rank < p:
            rank_error = {
                "error": "rank_deficient",
                "model_index": model_no,
                "model": name,
                "n": n,
                "rank": rank,
                "params": p,
                "parameter_names": names,
                "stopped": True,
                "models_retained": len(models),
            }
            break
        gram = X.T @ X
        gram_inv = np.linalg.inv(gram)
        b = gram_inv @ (X.T @ y)
        resid = y - X @ b
        rss = float(resid @ resid)
        dof = n - p
        sigma = math.sqrt(rss / dof)
        se = np.sqrt(np.maximum(0.0, np.diag(gram_inv) * (rss / dof)))
        sample_inf = gram_inv @ X.T
        influence = np.zeros((p, nrec), dtype=np.float64)
        influence[:, idx] = sample_inf
        models.append(
            {
                "b": b.tolist(),
                "se": se.tolist(),
                "sigma": float(sigma),
                "dof": int(dof),
                "influence": influence.tolist(),
            }
        )
    return models, rank_error


def main():
    records = load_records()
    # Model fitting is sequential.  The model results depend only on the
    # regression sample; the remaining statistics do not depend on the models.
    # Build all non-model output first so that it is retained if a rank stop
    # occurs while fitting the ordered models.
    dummy_models = []
    result, design, y, idx = build_result(records, dummy_models)
    models, rank_error = fit_models(design, y, idx, len(records))
    result["models"] = models
    write_json("result.json", result)
    if rank_error is not None:
        with open("error.json", "w", encoding="utf-8", newline="\n") as fh:
            json.dump(rank_error, fh, ensure_ascii=False, indent=2, allow_nan=False)
            fh.write("\n")
        print(
            "RANK_DEFICIENT model {model_index} ({model}): rank {rank} < params {params}; "
            "stopped with {models_retained} models retained".format(**rank_error),
            file=sys.stderr,
        )
        return 3
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        receipt = {"error": "exception", "traceback": traceback.format_exc()}
        with open("error.json", "w", encoding="utf-8", newline="\n") as fh:
            json.dump(receipt, fh, ensure_ascii=False, indent=2, allow_nan=False)
            fh.write("\n")
        traceback.print_exc()
        sys.exit(1)
