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
import numpy as np
import psutil

MODELS = (
    ("dec", ("0", "1", "12", "24")),
    ("qwen", ("0", "1", "12", "24")),
    ("bloom", ("0", "1", "12", "24")),
    ("smol", ("0", "1", "16", "32")),
)

LAYOUTS = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8),
    (4, 0, 6, 1, 8, 3, 7, 5, 2),
)

AVAIL_MIN = 1700 * 1024 * 1024
RSS_MAX = 520 * 1024 * 1024
PROCESS = psutil.Process()


def check_memory():
    if psutil.virtual_memory().available < AVAIL_MIN:
        raise MemoryError("available physical memory below 1700 MiB")
    if PROCESS.memory_info().rss > RSS_MAX:
        raise MemoryError("working set exceeds 520 MiB")


def build_A(e):
    A = np.zeros((12, 9), dtype=np.float64)
    layout = LAYOUTS[e]
    for i in range(9):
        x, y = divmod(layout[i], 3)
        p = (x, y, (x + y) % 3, (x - y) % 3)
        for t in range(4):
            l = 3 * t + p[t]
            A[l, i] = 1.0
    return A


def build_pos_inv(e):
    inv = {}
    layout = LAYOUTS[e]
    for i in range(9):
        x, y = divmod(layout[i], 3)
        inv[(x, y)] = i
    return inv


A_MATS = (build_A(0), build_A(1))
POS_INV = (build_pos_inv(0), build_pos_inv(1))


def demean_inplace(a, axis, ref_index=0):
    ref = np.take(a, [ref_index], axis=axis)
    a -= ref
    mean = a.mean(axis=axis, keepdims=True)
    a -= mean
    return a


def read_json_info(path, need_L):
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    lp = obj["lp"]
    refs = obj["refs"]
    s = np.empty((2, 9), dtype=np.float64)
    colon = np.empty((2, 9), dtype=np.int64)
    L = None
    if need_L:
        L = [[[None, None, None] for _ in range(9)] for _ in range(2)]
    for w in range(2):
        for q in range(9):
            base = 9 + w * 36 + q * 4
            r0 = refs[base]
            colon[w, q] = int(r0[-1]) - 1
            r1 = refs[base + 1]
            l1 = int(r1[-2])
            h1 = int(r1[-1])
            sum1 = sum(lp[l1:h1])
            r2 = refs[base + 2]
            l2 = int(r2[-2])
            h2 = int(r2[-1])
            sum2 = sum(lp[l2:h2])
            r3 = refs[base + 3]
            l3 = int(r3[-2])
            h3 = int(r3[-1])
            sum3 = sum(lp[l3:h3])
            s[w, q] = float(sum3 - sum1)
            if need_L:
                L[w][q][0] = sum1
                L[w][q][1] = sum2
                L[w][q][2] = sum3
    return s, colon, L


def load_old_Y(model, layer_keys):
    D = np.empty((2, 9, 9), dtype=np.float64)
    U = {}
    for i in range(9):
        check_memory()
        low_num = 20 + 2 * i
        high_num = 21 + 2 * i
        low_json = os.path.join("old", model, f"{low_num:03d}.json")
        high_json = os.path.join("old", model, f"{high_num:03d}.json")
        low_s, low_colon, _ = read_json_info(low_json, False)
        high_s, high_colon, _ = read_json_info(high_json, False)
        D[:, :, i] = high_s - low_s
        low_npz = os.path.join("old", model, f"{low_num:03d}.npz")
        high_npz = os.path.join("old", model, f"{high_num:03d}.npz")
        low_idx = low_colon.reshape(-1)
        high_idx = high_colon.reshape(-1)
        with np.load(low_npz) as zl, np.load(high_npz) as zh:
            for key in layer_keys:
                check_memory()
                arr_l = zl[key]
                low_vec = arr_l[low_idx, :].astype(np.float64)
                del arr_l
                arr_h = zh[key]
                high_vec = arr_h[high_idx, :].astype(np.float64)
                del arr_h
                d = low_vec.shape[1]
                low_vec = low_vec.reshape(2, 9, d)
                high_vec = high_vec.reshape(2, 9, d)
                diff = high_vec - low_vec
                del low_vec, high_vec
                if i == 0:
                    U[key] = np.empty((2, 9, 9, d), dtype=np.float64)
                U[key][:, :, i, :] = diff
                del diff
        check_memory()
    demean_inplace(D, axis=2, ref_index=0)
    for key in layer_keys:
        demean_inplace(U[key], axis=2, ref_index=0)
    return D, U


def compute_xc_xbar(X):
    d = X.shape[2]
    Xr = X.reshape(4, 3, 9, d)
    ref = Xr[:, 0:1, :, :].copy()
    Xr -= ref
    mean_d = Xr.mean(axis=1, keepdims=True)
    Xbar = ref + mean_d
    Xr -= mean_d
    Xbar = Xbar[:, 0, :, :]
    return X, Xbar


def compute_G(Xbar):
    ref = Xbar[0:1, :, :].copy()
    Xbar -= ref
    mean = Xbar.mean(axis=0, keepdims=True)
    Xbar -= mean
    return Xbar


def compute_first(S, e):
    inv = POS_INV[e]
    out = []
    for q in range(9):
        g1 = S[0:3, q]
        g2 = S[3:6, q]
        s1 = np.sort(g1)[::-1]
        s2 = np.sort(g2)[::-1]
        if (s1[0] - s1[1] <= 1e-8) or (s2[0] - s2[1] <= 1e-8):
            out.append(-1)
        else:
            x = int(np.argmax(g1))
            y = int(np.argmax(g2))
            out.append(int(inv[(x, y)]))
    return out


def compute_full(B):
    out = []
    for q in range(9):
        vals = B[q, :]
        sv = np.sort(vals)[::-1]
        if sv[0] - sv[1] <= 1e-8:
            out.append(-1)
        else:
            out.append(int(np.argmax(vals)))
    return out


def process_p(Xp, Yp, b, e, A):
    X = np.array(Xp, dtype=np.float64, copy=True)
    if b == 1:
        X = -X
    S = X.copy()
    X3 = X[:, :, None]
    Y3 = Yp[:, :, None]
    Xc, Xbar = compute_xc_xbar(X3)
    B = np.einsum("li,lqd->qid", A, Xc) / 3.0
    AY = np.einsum("li,qid->lqd", A, Y3)
    R = Xc - AY
    G = compute_G(Xbar)
    B_out = B[:, :, 0]
    return {
        "S": S.tolist(),
        "Y": Yp.tolist(),
        "B": B_out.tolist(),
        "R": R[:, :, 0].tolist(),
        "G": G[:, :, 0].tolist(),
        "first": compute_first(S, e),
        "full": compute_full(B_out),
    }


def process_layer(X, Y, A):
    Xc, Xbar = compute_xc_xbar(X)
    B = np.einsum("li,lqd->qid", A, Xc) / 3.0
    Y_norm = np.sum(Y * Y, axis=-1)
    B_norm = np.sum(B * B, axis=-1)
    AY = np.einsum("li,qid->lqd", A, Y)
    Xc -= AY
    del AY
    R = Xc
    R_norm = np.sum(R * R, axis=-1)
    G = compute_G(Xbar)
    G_norm = np.sum(G * G, axis=-1)
    Yc_vec = Y.copy()
    demean_inplace(Yc_vec, axis=0, ref_index=0)
    Yc_norm = np.sum(Yc_vec * Yc_vec, axis=-1)
    del Yc_vec
    demean_inplace(B, axis=0, ref_index=0)
    Bc_norm = np.sum(B * B, axis=-1)
    return {
        "Y": Y_norm.tolist(),
        "B": B_norm.tolist(),
        "R": R_norm.tolist(),
        "G": G_norm.tolist(),
        "Yc": Yc_norm.tolist(),
        "Bc": Bc_norm.tolist(),
    }


def process_model(model, layer_keys):
    check_memory()
    Y_p, Y_layers = load_old_Y(model, layer_keys)
    model_result = {}
    for e in range(2):
        A = A_MATS[e]
        e_key = str(e)
        model_result[e_key] = {}
        for b in range(2):
            check_memory()
            b_key = str(b)
            model_result[e_key][b_key] = {}
            L_all = [
                [[[None, None, None] for _ in range(9)] for _ in range(12)],
                [[[None, None, None] for _ in range(9)] for _ in range(12)],
            ]
            X_p = [
                np.empty((12, 9), dtype=np.float64),
                np.empty((12, 9), dtype=np.float64),
            ]
            X_layers = {}
            for l in range(12):
                check_memory()
                t = l // 3
                g = l % 3
                batch_num = e * 24 + b * 12 + t * 3 + g
                json_path = os.path.join("new", model, f"{batch_num:03d}.json")
                npz_path = os.path.join("new", model, f"{batch_num:03d}.npz")
                s_batch, colon, L_batch = read_json_info(json_path, True)
                for w in range(2):
                    X_p[w][l, :] = s_batch[w, :]
                    for q in range(9):
                        L_all[w][l][q] = L_batch[w][q]
                idx = colon.reshape(-1)
                with np.load(npz_path) as zn:
                    for key in layer_keys:
                        check_memory()
                        arr = zn[key]
                        vec = arr[idx, :].astype(np.float64)
                        del arr
                        d = vec.shape[1]
                        vec = vec.reshape(2, 9, d)
                        if l == 0:
                            X_layers[key] = [
                                np.empty((12, 9, d), dtype=np.float64),
                                np.empty((12, 9, d), dtype=np.float64),
                            ]
                        for w in range(2):
                            X_layers[key][w][l, :, :] = vec[w]
                        del vec
                check_memory()
            for w in range(2):
                entry = {}
                entry["L"] = L_all[w]
                entry["p"] = process_p(X_p[w], Y_p[w], b, e, A)
                X_p[w] = None
                for key in layer_keys:
                    X = X_layers[key][w]
                    if b == 1:
                        X *= -1.0
                    Y = Y_layers[key][w]
                    entry[key] = process_layer(X, Y, A)
                    X_layers[key][w] = None
                model_result[e_key][b_key][str(w)] = entry
            del L_all, X_p, X_layers
            check_memory()
    return model_result


def main():
    check_memory()
    result = {}
    for model, layer_keys in MODELS:
        check_memory()
        result[model] = process_model(model, layer_keys)
        check_memory()
    text = json.dumps(result, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    check_memory()
    with open("result.json", "x", encoding="utf-8") as f:
        f.write(text)


if __name__ == "__main__":
    main()
