import os

for _thread_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
    "GOTO_NUM_THREADS",
):
    os.environ[_thread_var] = "1"

import sys
import json
import numpy as np
import psutil
from scipy.optimize import linear_sum_assignment

MIN_AVAILABLE_BYTES = 1700 * 1024 * 1024


def ensure_memory():
    if psutil.virtual_memory().available < MIN_AVAILABLE_BYTES:
        sys.stderr.write("available physical memory below 1700 MiB\n")
        raise SystemExit(2)


class ListWriter:
    __slots__ = ("f", "buf", "count", "chars", "first", "max_items", "max_chars")

    def __init__(self, f, max_items=2048, max_chars=1 << 20):
        self.f = f
        self.buf = []
        self.count = 0
        self.chars = 0
        self.first = True
        self.max_items = max_items
        self.max_chars = max_chars

    def start(self):
        self.f.write("[")
        self.buf = []
        self.count = 0
        self.chars = 0
        self.first = True

    def item(self, s):
        if self.first:
            self.buf.append(s)
            self.first = False
        else:
            self.buf.append("," + s)
        self.count += 1
        self.chars += len(s) + 1
        if self.count >= self.max_items or self.chars >= self.max_chars:
            self.flush()

    def flush(self):
        if self.buf:
            self.f.write("".join(self.buf))
            self.buf = []
            self.count = 0
            self.chars = 0

    def end(self):
        self.flush()
        self.f.write("]")


def extract_article(raw):
    slots = raw["slots"]
    n = len(slots)
    m = int(raw["m"])
    p_arr = np.empty(n, dtype=np.int64)
    j_arr = np.empty(n, dtype=np.int64)
    risk_arr = np.empty(n, dtype=np.bool_)
    kind_code = np.empty(n, dtype=np.uint8)
    at_arr = np.empty(n, dtype=np.int64)

    for idx, slot in enumerate(slots):
        p_arr[idx] = slot["p"]
        j_arr[idx] = slot["j"]
        risk_arr[idx] = bool(slot["risk"])
        kind_code[idx] = 0 if slot["kind"] == "fig" else 1
        at_arr[idx] = slot["at"]

    valid = j_arr >= 0
    valid_indices = np.flatnonzero(valid)

    if n:
        order = np.argsort(p_arr, kind="stable")
        rank = np.empty(n, dtype=np.int64)
        rank[order] = np.arange(n, dtype=np.int64)

        sorted_p = p_arr[order]
        if n > 1:
            changes = np.flatnonzero(sorted_p[1:] != sorted_p[:-1]) + 1
        else:
            changes = np.empty(0, dtype=np.int64)

        starts = np.empty(changes.size + 1, dtype=np.int64)
        starts[0] = 0
        if changes.size:
            starts[1:] = changes

        ends = np.empty_like(starts)
        if changes.size:
            ends[:-1] = changes
        ends[-1] = n

        group_end_sorted = np.repeat(ends, ends - starts)
        sec_end = np.empty(n, dtype=np.int64)
        sec_end[order] = group_end_sorted

        assign_ranges = []
        for g in range(starts.size):
            s = int(starts[g])
            e = int(ends[g])
            if e - s < 2:
                continue
            idxs = order[s:e]
            if not bool(valid[idxs].all()):
                continue
            jv = j_arr[idxs]
            if int(jv.min()) == int(jv.max()):
                continue
            pval = int(sorted_p[s])
            assign_ranges.append((pval, s, e))

        del sorted_p, group_end_sorted, changes, starts, ends
    else:
        order = np.empty(0, dtype=np.int64)
        rank = np.empty(0, dtype=np.int64)
        sec_end = np.empty(0, dtype=np.int64)
        assign_ranges = []

    return {
        "N": n,
        "m": m,
        "p": p_arr,
        "j": j_arr,
        "risk": risk_arr,
        "kind": kind_code,
        "at": at_arr,
        "valid": valid,
        "valid_indices": valid_indices,
        "order": order,
        "rank": rank,
        "sec_end": sec_end,
        "assign_ranges": assign_ranges,
    }


def write_ranks(out, s, j_arr, n):
    out.write("[")
    if n:
        m = s.shape[1]
        max_elems = 2_000_000
        chunk = max(1, min(2048, max_elems // max(1, m)))
        col_idx = np.arange(m, dtype=np.int64)
        first = True

        for start in range(0, n, chunk):
            end = min(n, start + chunk)
            length = end - start
            t = s[start:end]
            jc = j_arr[start:end]
            safe_j = np.where(jc >= 0, jc, 0)
            target = t[np.arange(length), safe_j]

            gt_count = np.count_nonzero(t > target[:, None], axis=1)
            eq = t == target[:, None]
            eq &= col_idx[None, :] < safe_j[:, None]
            eq_count = np.count_nonzero(eq, axis=1)

            r = gt_count + eq_count + 1
            r[jc < 0] = 0
            text = ",".join(map(str, r.tolist()))
            if first:
                out.write(text)
                first = False
            else:
                out.write(",")
                out.write(text)
    out.write("]")


def write_swaps(out, s, meta, pair_strict):
    p_arr = meta["p"]
    j_arr = meta["j"]
    risk_arr = meta["risk"]
    kind_code = meta["kind"]
    at_arr = meta["at"]
    valid = meta["valid"]
    valid_indices = meta["valid_indices"]
    order = meta["order"]
    rank = meta["rank"]
    sec_end = meta["sec_end"]

    lw = ListWriter(out)
    lw.start()
    chunk = 4096

    for i_np in valid_indices:
        i = int(i_np)
        pos = int(rank[i])
        end = int(sec_end[i])
        if pos + 1 >= end:
            continue

        ji = int(j_arr[i])
        si_ji = s[i, ji]
        risk_i = bool(risk_arr[i])
        kind_i = int(kind_code[i])
        at_i = int(at_arr[i])
        p_i = int(p_arr[i])

        strict_alive = bool(pair_strict.get(p_i, False))
        cstart = pos + 1
        while cstart < end:
            cend = min(end, cstart + chunk)
            ks = order[cstart:cend]
            cstart = cend

            mask = valid[ks] & (j_arr[ks] != ji)
            ksel = ks[mask]
            if ksel.size == 0:
                continue

            jk = j_arr[ksel]
            delta = si_ji + s[ksel, jk] - s[i, jk] - s[ksel, ji]

            verdict = np.zeros(delta.size, dtype=np.int8)
            verdict[delta > 1e-8] = 1
            verdict[delta < -1e-8] = -1

            if strict_alive and bool(np.any(verdict != 1)):
                pair_strict[p_i] = False
                strict_alive = False

            if risk_i:
                main = np.zeros(delta.size, dtype=np.bool_)
            else:
                main = (~risk_arr[ksel]) & (np.abs(at_arr[ksel] - at_i) >= 8)

            sametype = kind_code[ksel] == kind_i

            for k, d, v, mn, st in zip(
                ksel.tolist(),
                delta.tolist(),
                verdict.tolist(),
                main.tolist(),
                sametype.tolist(),
            ):
                lw.item(
                    f"[{i},{k},{repr(d)},{v},"
                    f"{'true' if mn else 'false'},"
                    f"{'true' if st else 'false'}]"
                )

    lw.end()


def write_assignments(out, s, meta, pair_strict):
    j_arr = meta["j"]
    order = meta["order"]
    lw = ListWriter(out, max_items=256, max_chars=1 << 20)
    lw.start()

    for a_idx, (pval, s_pos, e_pos) in enumerate(meta["assign_ranges"]):
        if a_idx % 512 == 0:
            ensure_memory()
        sites = order[s_pos:e_pos]
        k = int(sites.size)
        if k >= 256:
            ensure_memory()

        truth = j_arr[sites]
        b = s[np.ix_(sites, truth)]
        orig_total = float(np.sum(b.diagonal()))

        row_max = np.max(b, axis=1, keepdims=True)
        c_base = row_max - b
        max_c = float(np.max(c_base))
        if max_c > 0.0:
            c_base /= max_c
        penalty = float(k + 2)
        row_idx = np.arange(k, dtype=np.int64)

        best_score = None
        best_seq = None

        for t in range(k):
            c = c_base.copy()
            orig_col = truth[t]
            c[t, truth == orig_col] = penalty
            row_ind, col_ind = linear_sum_assignment(c)

            assign_copy = np.empty(k, dtype=np.int64)
            assign_copy[row_ind] = col_ind
            seq = truth[assign_copy]
            if int(seq[t]) == int(orig_col):
                raise RuntimeError("forbidden assignment selected")

            score = float(np.sum(b[row_idx, assign_copy]))
            if best_score is None or score > best_score:
                best_score = score
                best_seq = seq.copy()

        gap = float(orig_total - best_score)
        if gap > 1e-8:
            verdict = 1
        elif gap < -1e-8:
            verdict = -1
        else:
            verdict = 0

        item = {
            "p": int(pval),
            "sites": sites.tolist(),
            "truth": truth.tolist(),
            "best": best_seq.tolist(),
            "gap": gap,
            "verdict": verdict,
            "pair_strict": bool(pair_strict.get(pval, True)),
        }
        lw.item(
            json.dumps(
                item,
                ensure_ascii=False,
                separators=(",", ":"),
                allow_nan=False,
            )
        )

    lw.end()


def write_method(out, s, meta):
    n = meta["N"]
    if s.ndim != 2 or s.shape[0] != n or s.shape[1] != meta["m"]:
        raise ValueError("scores shape mismatch")

    j_arr = meta["j"]

    out.write('"ranks":')
    write_ranks(out, s, j_arr, n)

    out.write(',"swaps":')
    pair_strict = {pval: True for (pval, _, _) in meta["assign_ranges"]}
    write_swaps(out, s, meta, pair_strict)

    out.write(',"assignments":')
    write_assignments(out, s, meta, pair_strict)


def main():
    ensure_memory()

    with open("answers.json", "r", encoding="utf-8") as f:
        answers = json.load(f)
    ensure_memory()

    with np.load("scores.npz", allow_pickle=False) as npz:
        methods_by_article = {}
        for key in npz.files:
            article, sep, method = key.partition("_")
            if not sep:
                raise ValueError("invalid scores key: " + repr(key))
            methods_by_article.setdefault(article, {})[method] = key

        article_names = sorted(answers.keys())

        with open("judge.json", "w", encoding="utf-8", newline="\n") as out:
            out.write("{")
            for ai, article_name in enumerate(article_names):
                ensure_memory()
                if ai:
                    out.write(",")
                out.write(json.dumps(article_name, ensure_ascii=False))
                out.write(":{")

                raw = answers.pop(article_name)
                method_map = methods_by_article.get(article_name, {})

                if method_map:
                    meta = extract_article(raw)
                    del raw
                    for mi, method in enumerate(sorted(method_map.keys())):
                        ensure_memory()
                        if mi:
                            out.write(",")
                        out.write(json.dumps(method, ensure_ascii=False))
                        out.write(":{")

                        s = npz[method_map[method]]
                        if s.dtype != np.float64:
                            s = s.astype(np.float64, copy=False)
                        write_method(out, s, meta)
                        out.write("}")
                        del s
                    del meta
                else:
                    del raw

                out.write("}")

            out.write("}\n")


if __name__ == "__main__":
    main()
