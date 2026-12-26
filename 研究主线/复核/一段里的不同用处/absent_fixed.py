# -*- coding: utf-8 -*-
"""Build absence certificates in absent.json (single-threaded)."""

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

import bisect
import json
import math
import sys

import numpy as np
import psutil
from scipy.optimize import linear_sum_assignment

METHODS = ("b_T", "b_Tqwen0", "b_Tqwen12")
ANSWERS_PATH = "answers.json"
SCORES_PATH = "scores.npz"
OUTPUT_PATH = "absent.json"

MIB = 1024 * 1024
MAX_RSS_BYTES = 400 * MIB
MIN_AVAILABLE_BYTES = 1750 * MIB


def check_memory(extra_bytes=0):
    try:
        vm = psutil.virtual_memory()
        rss = psutil.Process().memory_info().rss
    except Exception as exc:
        raise RuntimeError("cannot query memory usage") from exc
    if vm.available < MIN_AVAILABLE_BYTES:
        raise MemoryError(
            "available memory is below 1750 MiB: %.1f MiB"
            % (vm.available / MIB)
        )
    if rss >= MAX_RSS_BYTES:
        raise MemoryError("process RSS reached 400 MiB: %.1f MiB" % (rss / MIB))
    if extra_bytes > 0:
        if vm.available - extra_bytes < MIN_AVAILABLE_BYTES:
            raise MemoryError(
                "available memory would fall below 1750 MiB for next allocation"
            )
        if rss + extra_bytes >= MAX_RSS_BYTES:
            raise MemoryError(
                "next allocation would make process RSS reach 400 MiB"
            )


def _is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def _is_real(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def load_inputs():
    check_memory()
    with open(ANSWERS_PATH, "r", encoding="utf-8-sig") as fh:
        answers = json.load(fh)
    if not isinstance(answers, dict):
        raise ValueError("answers.json root must be an object")
    npz = np.load(SCORES_PATH, allow_pickle=False)
    if not hasattr(npz, "files"):
        raise ValueError("scores.npz must be an npz archive")
    return answers, npz


def parse_slots(article, entry):
    if not isinstance(entry, dict):
        raise ValueError("answers entry for %r must be an object" % (article,))
    if "slots" not in entry:
        raise ValueError("answers entry for %r has no slots" % (article,))
    slots = entry["slots"]
    if not isinstance(slots, list):
        raise ValueError("slots for %r must be a list" % (article,))
    ps = []
    js = []
    for idx, item in enumerate(slots):
        if not isinstance(item, dict):
            raise ValueError("slot %d for %r must be an object" % (idx, article))
        if "p" not in item or "j" not in item:
            raise ValueError("slot %d for %r lacks p or j" % (idx, article))
        p = item["p"]
        j = item["j"]
        if not _is_int(p):
            raise ValueError("slot %d for %r has non-integer p" % (idx, article))
        if not _is_int(j):
            raise ValueError("slot %d for %r has non-integer j" % (idx, article))
        ps.append(p)
        js.append(j)
    return ps, js


def prepare_segments(ps, js, ncols):
    groups = {}
    for site, p in enumerate(ps):
        groups.setdefault(p, []).append(site)

    segments = {}
    for p, sites in groups.items():
        cols = tuple(js[site] for site in sites)
        if any((c < 0 or c >= ncols) for c in cols):
            continue
        if len(set(cols)) < 2:
            continue
        sites_t = tuple(sites)
        bvals = tuple(sorted(set(cols)))
        pos_map = {site: pos for pos, site in enumerate(sites_t)}
        sorted_cols = tuple(sorted(cols))
        segments[p] = (sites_t, cols, bvals, pos_map, sorted_cols)
    return segments


def solve_one(arr, sites, sorted_cols, pos, b):
    nseg = len(sites)
    if nseg < 2:
        raise RuntimeError("qualified segment is too short")

    rem_rows = sites[:pos] + sites[pos + 1 :]
    rem_cols = list(sorted_cols)
    at = bisect.bisect_left(rem_cols, b)
    if at >= len(rem_cols) or rem_cols[at] != b:
        raise RuntimeError("candidate b is not in segment true columns")
    del rem_cols[at]

    m = nseg - 1
    if len(rem_rows) != m or len(rem_cols) != m:
        raise RuntimeError("invalid remaining multiset size")

    cost = arr[np.ix_(rem_rows, rem_cols)]
    if cost.shape != (m, m):
        raise RuntimeError("invalid assignment matrix shape")
    if not bool(np.all(np.isfinite(cost))):
        raise ValueError("non-finite score in assignment matrix")

    row_ind, col_ind = linear_sum_assignment(cost, maximize=True)
    if row_ind.shape != (m,) or col_ind.shape != (m,):
        raise RuntimeError("unexpected linear_sum_assignment result shape")

    seq = [None] * nseg
    seq[pos] = int(b)
    seen = [False] * m
    for r_raw, c_raw in zip(row_ind.tolist(), col_ind.tolist()):
        r = int(r_raw)
        c = int(c_raw)
        if r < 0 or r >= m or c < 0 or c >= m:
            raise RuntimeError("assignment index out of bounds")
        if seen[r]:
            raise RuntimeError("duplicate assigned row")
        seen[r] = True
        seq[r + int(r >= pos)] = int(rem_cols[c])
    if not all(seen):
        raise RuntimeError("incomplete assignment")
    if any(x is None for x in seq):
        raise RuntimeError("incomplete sequence")
    if seq[pos] != int(b):
        raise RuntimeError("fixed row is not assigned to b")
    if sorted(seq) != list(sorted_cols):
        raise RuntimeError("sequence multiset mismatch")

    terms = []
    for r in range(nseg):
        if r == pos:
            continue
        value = float(arr[int(sites[r]), int(seq[r])])
        if not math.isfinite(value):
            raise ValueError("non-finite selected score")
        terms.append(value)
    u_value = math.fsum(terms)
    if not math.isfinite(u_value):
        raise ValueError("non-finite U")
    return u_value, seq


def validate_row_certificate(row_obj, arr, sites, sorted_cols, pos, a, bvals, p):
    required_row_keys = {"i", "p", "a", "sites", "alternatives"}
    if not isinstance(row_obj, dict) or set(row_obj.keys()) != required_row_keys:
        raise RuntimeError("invalid row object structure")

    i = int(sites[pos])
    if not _is_int(row_obj["i"]) or row_obj["i"] != i:
        raise RuntimeError("row i mismatch")
    if not _is_int(row_obj["p"]) or row_obj["p"] != p:
        raise RuntimeError("row p mismatch")
    if not _is_int(row_obj["a"]) or row_obj["a"] != a:
        raise RuntimeError("row a mismatch")

    expected_sites = [int(x) for x in sites]
    if row_obj["sites"] != expected_sites:
        raise RuntimeError("row sites mismatch")

    alternatives = row_obj["alternatives"]
    if not isinstance(alternatives, list) or len(alternatives) != len(bvals):
        raise RuntimeError("alternatives length mismatch")

    required_alt_keys = {"b", "U", "seq", "d", "e", "g"}
    seen_b = []
    u_map = {}
    for alt in alternatives:
        if not isinstance(alt, dict) or set(alt.keys()) != required_alt_keys:
            raise RuntimeError("invalid alternative structure")
        b = alt["b"]
        if not _is_int(b):
            raise RuntimeError("alternative b is not an integer")
        seen_b.append(b)
        if b in u_map:
            raise RuntimeError("duplicate alternative b")

        u_raw = alt["U"]
        if not _is_real(u_raw):
            raise RuntimeError("alternative U is not numeric")
        u_value = float(u_raw)
        if not math.isfinite(u_value):
            raise RuntimeError("alternative U is not finite")

        seq = alt["seq"]
        if not isinstance(seq, list) or len(seq) != len(sites):
            raise RuntimeError("alternative seq has wrong length")
        for x in seq:
            if not _is_int(x):
                raise RuntimeError("alternative seq has non-integer column")
        if seq[pos] != b:
            raise RuntimeError("alternative seq does not fix current row at b")
        if sorted(seq) != list(sorted_cols):
            raise RuntimeError("alternative seq multiset mismatch")

        terms = []
        for r in range(len(sites)):
            if r == pos:
                continue
            value = float(arr[int(sites[r]), int(seq[r])])
            if not math.isfinite(value):
                raise RuntimeError("non-finite selected score in certificate")
            terms.append(value)
        expected_u = math.fsum(terms)
        if expected_u != u_value:
            raise RuntimeError("alternative U does not match its sequence")

        s_ia = float(arr[i, int(a)])
        s_ib = float(arr[i, int(b)])
        if not (math.isfinite(s_ia) and math.isfinite(s_ib)):
            raise RuntimeError("non-finite row score")
        d_raw = alt["d"]
        if not _is_real(d_raw):
            raise RuntimeError("alternative d is not numeric")
        d_value = float(d_raw)
        if d_value != s_ia - s_ib:
            raise RuntimeError("alternative d mismatch")
        if not math.isfinite(d_value):
            raise RuntimeError("alternative d is not finite")

        e_raw = alt["e"]
        g_raw = alt["g"]
        if not _is_real(e_raw) or not _is_real(g_raw):
            raise RuntimeError("alternative e or g is not numeric")
        if not (math.isfinite(float(e_raw)) and math.isfinite(float(g_raw))):
            raise RuntimeError("alternative e or g is not finite")
        u_map[b] = u_value

    if tuple(seen_b) != bvals:
        raise RuntimeError("alternatives are not sorted distinct true columns")
    if a not in u_map:
        raise RuntimeError("original column a is missing from alternatives")

    u_a = u_map[a]
    for alt in alternatives:
        b = alt["b"]
        u_value = float(alt["U"])
        expected_e = u_a - u_value
        if float(alt["e"]) != expected_e:
            raise RuntimeError("alternative e mismatch")
        expected_g = math.fsum([float(alt["d"]), float(alt["e"])])
        if float(alt["g"]) != expected_g:
            raise RuntimeError("alternative g mismatch")


def build_row(arr, ps, js, i, info):
    sites, cols, bvals, pos_map, sorted_cols = info
    p = ps[i]
    pos = pos_map[i]
    a = int(cols[pos])
    if int(js[i]) != a:
        raise RuntimeError("original column mismatch for marker")

    s_ia = float(arr[i, a])
    if not math.isfinite(s_ia):
        raise ValueError("non-finite score for current row at a")

    u_a, seq_a = solve_one(arr, sites, sorted_cols, pos, a)

    alternatives = []
    for b in bvals:
        if b == a:
            u_value = u_a
            seq = seq_a
        else:
            u_value, seq = solve_one(arr, sites, sorted_cols, pos, b)

        s_ib = float(arr[i, b])
        if not math.isfinite(s_ib):
            raise ValueError("non-finite score for current row at b")

        d_value = s_ia - s_ib
        e_value = u_a - u_value
        g_value = math.fsum([d_value, e_value])
        if not (
            math.isfinite(d_value)
            and math.isfinite(e_value)
            and math.isfinite(g_value)
        ):
            raise ValueError("non-finite alternative difference")

        alternatives.append(
            {
                "b": int(b),
                "U": float(u_value),
                "seq": [int(x) for x in seq],
                "d": float(d_value),
                "e": float(e_value),
                "g": float(g_value),
            }
        )

    row_obj = {
        "i": int(i),
        "p": int(p),
        "a": int(a),
        "sites": [int(x) for x in sites],
        "alternatives": alternatives,
    }
    validate_row_certificate(row_obj, arr, sites, sorted_cols, pos, a, bvals, p)
    return row_obj


def write_output(answers, npz):
    file_set = set(npz.files)
    with open(OUTPUT_PATH, "x", encoding="utf-8", newline="\n") as out:
        out.write("{")
        first_article = True
        for article, entry in answers.items():
            ps, js = parse_slots(article, entry)
            n_slots = len(ps)

            if not first_article:
                out.write(",")
            first_article = False
            out.write(json.dumps(article, ensure_ascii=False))
            out.write(":{")

            first_method = True
            for method in METHODS:
                if not first_method:
                    out.write(",")
                first_method = False
                out.write(json.dumps(method, ensure_ascii=False))
                out.write(":[")

                key = article + "_" + method
                if key not in file_set:
                    raise KeyError("missing scores key: %r" % (key,))
                arr = npz[key]
                if not isinstance(arr, np.ndarray) or arr.ndim != 2:
                    raise ValueError("scores array %r must be 2-D" % (key,))
                if arr.dtype != np.dtype(np.float64):
                    raise ValueError("scores array %r must be float64" % (key,))
                if arr.shape[0] != n_slots:
                    raise ValueError(
                        "scores array %r has %d rows, expected %d"
                        % (key, arr.shape[0], n_slots)
                    )

                segments = prepare_segments(ps, js, int(arr.shape[1]))
                first_row = True
                for i in range(n_slots):
                    info = segments.get(ps[i])
                    if info is None:
                        continue
                    m = len(info[0]) - 1
                    check_memory(m * m * 8)
                    row_obj = build_row(arr, ps, js, i, info)
                    text = json.dumps(
                        row_obj,
                        ensure_ascii=False,
                        allow_nan=False,
                        separators=(",", ":"),
                    )
                    if not first_row:
                        out.write(",")
                    first_row = False
                    out.write(text)
                    check_memory()

                out.write("]")
                del arr
                check_memory()

            out.write("}")

        out.write("}\n")


def main():
    answers, npz = load_inputs()
    try:
        for article in answers:
            for method in METHODS:
                key = article + "_" + method
                if key not in set(npz.files):
                    raise KeyError("missing scores key: %r" % (key,))
        write_output(answers, npz)
    finally:
        try:
            npz.close()
        except Exception:
            pass


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        try:
            if os.path.exists(OUTPUT_PATH):
                pass  # retain partial output
        except OSError:
            pass
        sys.stderr.write("absent.py error: %s: %s\n" % (type(exc).__name__, exc))
        sys.exit(1)
