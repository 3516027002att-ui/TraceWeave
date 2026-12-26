import time

_START = time.perf_counter()

import itertools
import json
import math
import os

# Keep numerical libraries single-threaded.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import numpy as np
import psutil

INPUT_NPZ_PREFIXES = ("text", "qwen", "dec", "bloom", "smol")
CUTS = (6, 12, 24)
MAX_PERMUTATIONS = 10000
PEAK_LIMIT = 350 * 1024 * 1024
MIN_AVAILABLE = 1700 * 1024 * 1024

_PROC = psutil.Process()
_PEAK_RSS = 0


def check_resources():
    global _PEAK_RSS
    mi = _PROC.memory_info()
    cur = int(mi.rss)
    peak_now = int(getattr(mi, "peak_wset", cur))
    if cur > _PEAK_RSS:
        _PEAK_RSS = cur
    if peak_now > _PEAK_RSS:
        _PEAK_RSS = peak_now
    if _PEAK_RSS > PEAK_LIMIT:
        raise MemoryError("peak memory exceeds 350 MiB")
    if int(psutil.virtual_memory().available) < MIN_AVAILABLE:
        raise MemoryError("available memory is below 1700 MiB")


def load_pack():
    with open("pack.json", "r", encoding="utf-8") as fh:
        raw = json.load(fh)
    if not isinstance(raw, dict):
        raise ValueError("pack.json must contain an object")

    pack_order = []
    pack_meta = {}
    for pk, val in raw.items():
        if not isinstance(pk, str) or len(pk) < 2 or pk[0] not in ("v", "d"):
            raise ValueError("invalid pack key")
        if not isinstance(val, dict) or "p" not in val or "f" not in val:
            raise ValueError("invalid pack entry")
        p = val["p"]
        f = val["f"]
        if not isinstance(p, list) or len(p) != 24:
            raise ValueError("pack p must contain 24 arrays")
        for seg in p:
            if not isinstance(seg, list):
                raise ValueError("pack p elements must be arrays")
        if not isinstance(f, list) or not all(isinstance(s, str) for s in f):
            raise ValueError("pack f must be an array of strings")

        pack_order.append(pk)
        pack_meta[pk] = {
            "f": f,
            "tail": pk[1:],
            "rows": 24,
        }
    return pack_order, pack_meta


def load_truth(used_tails):
    with open("truth.json", "r", encoding="utf-8") as fh:
        raw = json.load(fh)
    if not isinstance(raw, dict):
        raise ValueError("truth.json must contain an object")

    truth = {}
    for key, pairs in raw.items():
        if key not in used_tails:
            continue
        if not isinstance(key, str) or not isinstance(pairs, list):
            raise ValueError("invalid truth entry")
        n = len(pairs)
        arr = np.empty((n, 2), dtype=np.int64)
        seen = set()
        for i, pair in enumerate(pairs):
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError("truth pairs must have two integers")
            r, c = pair
            if (
                isinstance(r, bool)
                or isinstance(c, bool)
                or not isinstance(r, int)
                or not isinstance(c, int)
            ):
                raise ValueError("truth pairs must have integers")
            if r < 0 or c < 0:
                raise ValueError("truth indices must be non-negative")
            pair_key = (r, c)
            if pair_key in seen:
                raise ValueError("truth pairs must be deduplicated")
            seen.add(pair_key)
            arr[i, 0] = r
            arr[i, 1] = c
        truth[key] = arr
    return truth


def build_npz_index(pack_meta, pack_order):
    npz_files = {}
    entries_by_pack = {pk: [] for pk in pack_order}
    try:
        for prefix in INPUT_NPZ_PREFIXES:
            z = np.load(prefix + ".npz", allow_pickle=False)
            npz_files[prefix] = z
            for key in list(z.files):
                if not isinstance(key, str) or "_" not in key:
                    raise ValueError("invalid npz key")
                pack_key, method = key.split("_", 1)
                if pack_key not in pack_meta:
                    raise ValueError("npz key refers to an unknown pack")
                if method == "":
                    raise ValueError("empty method name")
                entries_by_pack[pack_key].append((prefix, method, key))
    except BaseException:
        for z in npz_files.values():
            try:
                z.close()
            except Exception:
                pass
        raise
    return npz_files, entries_by_pack


def load_matrix(npz_file, key, rows, cols):
    check_resources()
    arr = npz_file[key]
    check_resources()
    if not isinstance(arr, np.ndarray):
        raise ValueError("npz value is not an array")
    if arr.dtype != np.float64:
        raise ValueError("npz matrix must have dtype float64")
    if arr.shape != (rows, cols):
        raise ValueError("npz matrix shape mismatch")
    if arr.size and not np.isfinite(arr).all():
        raise ValueError("npz matrix contains non-finite values")
    if not arr.flags.c_contiguous:
        arr = np.ascontiguousarray(arr, dtype=np.float64)
    return arr


def build_pack_context(f, truth_arr, rows):
    C = len(f)
    T = int(truth_arr.shape[0])

    if T:
        tr_r = truth_arr[:, 0]
        tr_c = truth_arr[:, 1]
        if (
            np.any(tr_r < 0)
            or np.any(tr_r >= rows)
            or np.any(tr_c < 0)
            or np.any(tr_c >= C)
        ):
            raise ValueError("truth pair out of range")
        tr_flat = (tr_r * C + tr_c).astype(np.int64, copy=False)
    else:
        tr_r = np.empty(0, dtype=np.int64)
        tr_c = np.empty(0, dtype=np.int64)
        tr_flat = np.empty(0, dtype=np.int64)

    truth_flat_set = set(tr_flat.tolist())
    row_has_truth = np.zeros(rows, dtype=bool)
    if T:
        row_has_truth[tr_r] = True
    row_has_truth_list = row_has_truth.tolist()
    unique_truth_rows = np.unique(tr_r) if T else np.empty(0, dtype=np.int64)

    truth_cols_by_row = {}
    if T:
        for rv, cv in zip(tr_r.tolist(), tr_c.tolist()):
            if rv in truth_cols_by_row:
                truth_cols_by_row[rv].add(cv)
            else:
                truth_cols_by_row[rv] = {cv}

    class_id_by_str = {}
    col_to_class = []
    for c, s in enumerate(f):
        cid = class_id_by_str.get(s)
        if cid is None:
            cid = len(class_id_by_str)
            class_id_by_str[s] = cid
        col_to_class.append(cid)
    num_classes = len(class_id_by_str)

    groups = [[] for _ in range(num_classes)]
    for c, cid in enumerate(col_to_class):
        groups[cid].append(c)

    truth_class_set = set()
    if T:
        for rv, cv in zip(tr_r.tolist(), tr_c.tolist()):
            truth_class_set.add(rv * num_classes + col_to_class[cv])

    nontriv_cols = []
    col_group = [-1] * C
    col_pos = [-1] * C
    perms_total = 1
    for g in groups:
        d = len(g)
        if d > 1:
            if d >= 8:
                raise ValueError("identity permutations exceed 10000")
            perms_total *= math.factorial(d)
            if perms_total > MAX_PERMUTATIONS:
                raise ValueError("identity permutations exceed 10000")
            gid = len(nontriv_cols)
            gt = tuple(g)
            nontriv_cols.append(gt)
            for pos, col in enumerate(gt):
                col_group[col] = gid
                col_pos[col] = pos

    perm_positions = []
    for gt in nontriv_cols:
        d = len(gt)
        perm_positions.append(
            np.array(list(itertools.permutations(range(d))), dtype=np.int32)
        )

    return {
        "C": C,
        "rows": rows,
        "T": T,
        "tr_r": tr_r,
        "tr_c": tr_c,
        "tr_flat": tr_flat,
        "truth_flat_set": truth_flat_set,
        "row_has_truth_list": row_has_truth_list,
        "unique_truth_rows": unique_truth_rows,
        "truth_cols_by_row": truth_cols_by_row,
        "col_to_class": col_to_class,
        "num_classes": num_classes,
        "truth_class_set": truth_class_set,
        "col_group": col_group,
        "col_pos": col_pos,
        "identity_group_cols": nontriv_cols,
        "identity_perm_positions": perm_positions,
    }


def make_votes_inplace(mat):
    if mat.dtype != np.float64:
        mat = mat.astype(np.float64, copy=True)
    if not mat.flags.c_contiguous:
        mat = np.ascontiguousarray(mat, dtype=np.float64)
    flat = mat.reshape(-1)
    n = flat.size
    if n == 0:
        return mat

    sorted_vals = np.sort(flat)
    check_resources()
    chunk = 131072
    for start in range(0, n, chunk):
        end = start + chunk
        if end > n:
            end = n
        seg = flat[start:end]
        idx = np.searchsorted(sorted_vals, seg - 1e-8, side="left")
        counts = n - idx
        flat[start:end] = 1.0 / (12.0 + counts)
    del sorted_vals
    return mat


def compute_identity_stats(ctx, top_r_list, top_c_list, C):
    if ctx["T"] == 0:
        return {k: [0, 0, 0.0] for k in CUTS}

    col_group = ctx["col_group"]
    col_pos = ctx["col_pos"]
    truth_flat_set = ctx["truth_flat_set"]
    top_limit = len(top_r_list)

    det = [0, 0, 0]
    group_pairs = {}
    for i in range(top_limit):
        c = top_c_list[i]
        gid = col_group[c]
        base = top_r_list[i] * C
        if gid < 0:
            if base + c in truth_flat_set:
                if i < 6:
                    det[0] += 1
                if i < 12:
                    det[1] += 1
                if i < 24:
                    det[2] += 1
        else:
            group_pairs.setdefault(gid, []).append((i, base, col_pos[c]))

    mins = det[:]
    maxs = det[:]
    means = [float(x) for x in det]

    for gid, pairs in group_pairs.items():
        gcols = ctx["identity_group_cols"][gid]
        d = len(gcols)
        P = ctx["identity_perm_positions"][gid]
        gain = np.zeros((3, d, d), dtype=np.int64)

        for i, base, pos in pairs:
            targets = []
            for b in range(d):
                if base + gcols[b] in truth_flat_set:
                    targets.append(b)
            if not targets:
                continue
            if i < 6:
                for b in targets:
                    gain[0, pos, b] += 1
            if i < 12:
                for b in targets:
                    gain[1, pos, b] += 1
            if i < 24:
                for b in targets:
                    gain[2, pos, b] += 1

        src = np.arange(d, dtype=np.int32)
        for j in range(3):
            vals = gain[j][src[None, :], P].sum(axis=1)
            mins[j] += int(vals.min())
            maxs[j] += int(vals.max())
            means[j] += float(vals.mean())

    return {
        6: [int(mins[0]), int(maxs[0]), float(means[0])],
        12: [int(mins[1]), int(maxs[1]), float(means[1])],
        24: [int(mins[2]), int(maxs[2]), float(means[2])],
    }


def compute_metrics(scores, ctx):
    check_resources()
    R, C = scores.shape
    if R != ctx["rows"] or C != ctx["C"]:
        raise ValueError("matrix shape mismatch")
    N = R * C
    if N and not np.isfinite(scores).all():
        raise ValueError("matrix contains non-finite values")

    flat = scores.reshape(-1)
    order = np.argsort(-flat, kind="stable")
    sorted_scores = flat[order]
    check_resources()

    top_limit = min(24, N)
    top_flat = order[:top_limit]
    if top_limit:
        top_rows_np = top_flat // C
        top_cols_np = top_flat - top_rows_np * C
        top_r_list = top_rows_np.tolist()
        top_c_list = top_cols_np.tolist()
        top_pairs = [[int(r), int(c)] for r, c in zip(top_r_list, top_c_list)]
    else:
        top_r_list = []
        top_c_list = []
        top_pairs = []

    first_hit_segments = 0
    top3_hits = 0
    for r, true_cols in ctx["truth_cols_by_row"].items():
        if C == 0:
            continue
        row_order = np.argsort(-scores[r], kind="stable")
        if int(row_order[0]) in true_cols:
            first_hit_segments += 1
        lim3 = 3 if C >= 3 else C
        for c in row_order[:lim3].tolist():
            if c in true_cols:
                top3_hits += 1
    conditional = [int(first_hit_segments), int(top3_hits)]

    T = ctx["T"]
    tr_r = ctx["tr_r"]
    tr_flat = ctx["tr_flat"]
    unique_truth_rows = ctx["unique_truth_rows"]

    if T:
        rank_of = np.empty(N, dtype=np.int64)
        rank_of[order] = np.arange(1, N + 1, dtype=np.int64)
        check_resources()
        ranks_1 = rank_of[tr_flat]
        del rank_of
        sorted_ranks = np.sort(ranks_1)
        ap = float(
            np.sum(np.arange(1, T + 1, dtype=np.float64) / sorted_ranks) / T
        )
        ranks_list = ranks_1.tolist()

        hits_map = {}
        for k in CUTS:
            hits_map[k] = int(np.count_nonzero(ranks_1 <= k))

        max_by_row = np.zeros(ctx["rows"], dtype=np.int64)
        np.maximum.at(max_by_row, tr_r, ranks_1)
        complete_map = {}
        for k in CUTS:
            complete_map[k] = int(
                np.count_nonzero(max_by_row[unique_truth_rows] <= k)
            )
    else:
        ranks_1 = None
        ap = None
        ranks_list = []
        hits_map = {k: 0 for k in CUTS}
        complete_map = {k: 0 for k in CUTS}

    identity_stats = compute_identity_stats(ctx, top_r_list, top_c_list, C)
    col_to_class = ctx["col_to_class"]
    num_classes = ctx["num_classes"]
    truth_class_set = ctx["truth_class_set"]
    row_has_truth_list = ctx["row_has_truth_list"]

    def tie_for(k):
        if T == 0:
            return [0, 0, 0.0]
        if k >= N:
            return [T, T, float(T)]

        cutoff = float(sorted_scores[k - 1])

        lo = 0
        hi = N
        while lo < hi:
            mid = (lo + hi) // 2
            if sorted_scores[mid] > cutoff:
                lo = mid + 1
            else:
                hi = mid
        before = lo

        lo = before
        hi = N
        while lo < hi:
            mid = (lo + hi) // 2
            if sorted_scores[mid] >= cutoff:
                lo = mid + 1
            else:
                hi = mid
        after = lo

        g = after - before
        m = k - before
        fixed = int(np.count_nonzero(ranks_1 <= before))
        t = int(
            np.count_nonzero((ranks_1 > before) & (ranks_1 <= after))
        )
        min_h = fixed + max(0, m - (g - t))
        max_h = fixed + min(m, t)
        mean_h = fixed + (m * t) / g
        return [int(min_h), int(max_h), float(mean_h)]

    cuts_result = {}
    for k in CUTS:
        n = k if k < top_limit else top_limit

        no_ref = 0
        for i in range(n):
            if not row_has_truth_list[top_r_list[i]]:
                no_ref += 1

        prop_classes = set()
        for i in range(n):
            r = top_r_list[i]
            c = top_c_list[i]
            prop_classes.add(r * num_classes + col_to_class[c])
        classes_stat = [
            int(len(prop_classes & truth_class_set)),
            int(len(prop_classes)),
            int(len(truth_class_set)),
        ]

        cuts_result[str(k)] = {
            "hits": int(hits_map[k]),
            "no_ref": int(no_ref),
            "complete": int(complete_map[k]),
            "tie": tie_for(k),
            "identity": identity_stats[k],
            "classes": classes_stat,
        }

    result = {
        "ap": ap,
        "ranks": ranks_list,
        "top": top_pairs,
        "conditional": conditional,
        "cut": cuts_result,
    }
    check_resources()
    return result


def process_pack(pk, meta, truth, entries, npz_files, method_names):
    f = meta["f"]
    rows = meta["rows"]
    C = len(f)
    tail = meta["tail"]
    if tail not in truth:
        raise ValueError("missing truth for pack")

    ctx = build_pack_context(f, truth[tail], rows)
    pack_result = {}

    def store(label, res):
        if label in pack_result:
            raise ValueError("duplicate method label: " + label)
        pack_result[label] = res
        method_names.add(label)

    text_entries = []
    other_entries = []
    for prefix, method, key in entries:
        if prefix == "text":
            text_entries.append((method, key))
        else:
            other_entries.append((prefix, method, key))

    for prefix, method, key in other_entries:
        check_resources()
        arr = load_matrix(npz_files[prefix], key, rows, C)
        res = compute_metrics(arr, ctx)
        del arr
        store(prefix + "/" + method, res)
        check_resources()

    special = {}
    for method, key in text_entries:
        if method in ("Sym", "Chr", "BM"):
            if method in special:
                raise ValueError("duplicate text special method")
            special[method] = key
        else:
            check_resources()
            arr = load_matrix(npz_files["text"], key, rows, C)
            res = compute_metrics(arr, ctx)
            del arr
            store("text/" + method, res)
            check_resources()

    if special:
        if len(special) != 3:
            raise ValueError("text.npz must provide Sym, Chr, and BM")

        arr = load_matrix(npz_files["text"], special["Sym"], rows, C)
        res = compute_metrics(arr, ctx)
        store("text/Sym", res)
        sym_vote = make_votes_inplace(arr)
        arr = None
        check_resources()

        arr = load_matrix(npz_files["text"], special["Chr"], rows, C)
        res = compute_metrics(arr, ctx)
        store("text/Chr", res)
        chr_vote = make_votes_inplace(arr)
        arr = None
        check_resources()

        sym_vote += chr_vote
        res = compute_metrics(sym_vote, ctx)
        store("text/SymChr", res)
        del sym_vote
        check_resources()

        arr = load_matrix(npz_files["text"], special["BM"], rows, C)
        res = compute_metrics(arr, ctx)
        store("text/BM", res)
        bm_vote = make_votes_inplace(arr)
        arr = None
        check_resources()

        bm_vote += chr_vote
        res = compute_metrics(bm_vote, ctx)
        store("text/BMChr", res)
        del bm_vote
        del chr_vote
        check_resources()

    return pack_result


def main():
    check_resources()

    pack_order, pack_meta = load_pack()
    check_resources()

    used_tails = {meta["tail"] for meta in pack_meta.values()}
    truth = load_truth(used_tails)
    check_resources()

    npz_files = {}
    out = None
    created = False
    ok = False
    try:
        npz_files, entries_by_pack = build_npz_index(pack_meta, pack_order)
        check_resources()

        out = open("result.json", "x", encoding="utf-8")
        created = True
        out.write("{")

        first_pack = True
        method_names = set()
        for pk in pack_order:
            check_resources()
            pack_result = process_pack(
                pk,
                pack_meta[pk],
                truth,
                entries_by_pack.get(pk, ()),
                npz_files,
                method_names,
            )
            if not first_pack:
                out.write(",")
            out.write(json.dumps(pk, ensure_ascii=False))
            out.write(":")
            json.dump(
                pack_result,
                out,
                ensure_ascii=False,
                separators=(",", ":"),
                allow_nan=False,
            )
            first_pack = False
            del pack_result
            check_resources()

        out.write("}")
        out.flush()
        out.close()
        out = None
        check_resources()
        ok = True

        elapsed = time.perf_counter() - _START
        mem_mib = _PEAK_RSS / (1024.0 * 1024.0)
        print(
            f"文数: {len(pack_order)} 方法数: {len(method_names)} "
            f"耗时: {elapsed:.3f}s 内存: {mem_mib:.2f}MiB"
        )
    finally:
        if out is not None:
            try:
                out.close()
            except Exception:
                pass
        for z in npz_files.values():
            try:
                z.close()
            except Exception:
                pass
        if created and not ok:
            try:
                os.remove("result.json")
            except OSError:
                pass


if __name__ == "__main__":
    main()
