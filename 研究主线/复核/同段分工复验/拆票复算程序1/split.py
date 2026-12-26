# split.py
import ast
import hashlib
import json
import math
import os
import struct
import sys
import zipfile
from array import array
from bisect import bisect_left
from fractions import Fraction

MAGIC = b"\x93NUMPY"
TEXT_LABELS = ("Sym", "BM", "Chr", "Mini")
BASE_COMMON = ("Sym", "BM", "Chr", "Mini", "qwen0", "qwen12")
EXTRA_OLD = ("dec12", "bloom12", "smol16")
BASE_OLD = BASE_COMMON + EXTRA_OLD

SIGN_ORDER_COMMON = (
    "Sym", "BM", "Chr", "Mini", "T",
    "qwen0", "qwen12", "Tqwen0", "Tqwen12",
)
SIGN_ORDER_OLD = SIGN_ORDER_COMMON + EXTRA_OLD

HELD = {"h4", "h5", "h7", "i4", "i5", "i7", "t5", "t6"}
STATUSES = ("dominated", "equal", "conflict", "feasible", "skipped")

PAIR_THRESHOLD = Fraction(1, 100000000)
TOLERANCE_DEN = 10 ** 12


class InvCache:
    __slots__ = ("arr",)

    def __init__(self, max_den):
        self.arr = [None] * (max_den + 1)

    def get(self, d):
        a = self.arr
        v = a[d]
        if v is None:
            v = Fraction(1, d)
            a[d] = v
        return v


class JsonListWriter:
    def __init__(self, path):
        self.path = path
        self.f = open(path, "w", encoding="utf-8", newline="\n")
        self.first = True
        self.f.write("[")

    def write(self, obj):
        if self.first:
            self.f.write("\n")
            self.first = False
        else:
            self.f.write(",\n")
        self.f.write(json.dumps(
            obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ))

    def close(self):
        if self.f is not None:
            if not self.first:
                self.f.write("\n")
            self.f.write("]")
            self.f.close()
            self.f = None

    def abort(self):
        if self.f is not None:
            try:
                self.f.close()
            finally:
                self.f = None
        try:
            os.remove(self.path)
        except FileNotFoundError:
            pass


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def load_json_articles(path, expected_articles):
    with open(path, "r", encoding="utf-8-sig") as f:
        obj = json.load(f)
    if not isinstance(obj, dict):
        raise ValueError(f"{path}: top-level JSON value must be an object")
    if len(obj) != expected_articles:
        raise ValueError(
            f"{path}: expected {expected_articles} articles, got {len(obj)}"
        )

    articles = {}
    for key, val in obj.items():
        if not isinstance(key, str):
            raise ValueError(f"{path}: article key must be a string")
        if isinstance(val, list):
            slots = val
            art_meta = None
        elif isinstance(val, dict):
            if "slots" not in val:
                raise ValueError(f"{path}: article {key!r} is missing 'slots'")
            slots = val["slots"]
            art_meta = val
        else:
            raise ValueError(f"{path}: article {key!r} must be an object or list")
        if not isinstance(slots, list):
            raise ValueError(f"{path}: article {key!r} slots must be a list")

        parsed = []
        for idx, s in enumerate(slots):
            if not isinstance(s, dict):
                raise ValueError(f"{path}: article {key!r} slot {idx} is not an object")
            for fld in ("p", "j", "at", "risk"):
                if fld not in s:
                    raise ValueError(
                        f"{path}: article {key!r} slot {idx} missing {fld!r}"
                    )
            p = s["p"]
            j = s["j"]
            at = s["at"]
            risk = s["risk"]
            if isinstance(p, bool) or not isinstance(p, int):
                raise ValueError(f"{path}: article {key!r} slot {idx} p must be an int")
            if p < 0:
                raise ValueError(f"{path}: article {key!r} slot {idx} p must be >= 0")
            if isinstance(j, bool) or not isinstance(j, int):
                raise ValueError(f"{path}: article {key!r} slot {idx} j must be an int")
            if isinstance(at, bool) or not isinstance(at, int):
                raise ValueError(f"{path}: article {key!r} slot {idx} at must be an int")
            if at < 0:
                raise ValueError(f"{path}: article {key!r} slot {idx} at must be >= 0")
            if not isinstance(risk, bool):
                raise ValueError(f"{path}: article {key!r} slot {idx} risk must be a bool")
            parsed.append({"p": p, "j": j, "at": at, "risk": risk})

        expected_m = None
        if art_meta is not None:
            for mk in ("m", "cols", "ncols", "n_cols"):
                if mk in art_meta:
                    mm = art_meta[mk]
                    if isinstance(mm, bool) or not isinstance(mm, int) or mm < 0:
                        raise ValueError(
                            f"{path}: article {key!r} {mk!r} must be a nonnegative int"
                        )
                    expected_m = mm
                    break

        articles[key] = (parsed, expected_m)

    return articles


def parse_npy(data, where):
    if len(data) < 10 or data[:6] != MAGIC:
        raise ValueError(f"{where}: invalid npy magic or truncated file")
    major = data[6]
    minor = data[7]
    if major == 1:
        hlen = struct.unpack_from("<H", data, 8)[0]
        hstart = 10
    elif major in (2, 3):
        if len(data) < 12:
            raise ValueError(f"{where}: truncated npy header")
        hlen = struct.unpack_from("<I", data, 8)[0]
        hstart = 12
    else:
        raise ValueError(f"{where}: unsupported npy version ({major},{minor})")

    hend = hstart + hlen
    if hend > len(data):
        raise ValueError(f"{where}: npy header length exceeds file")
    header_bytes = data[hstart:hend]
    encoding = "utf-8" if major >= 3 else "latin1"
    try:
        header = ast.literal_eval(header_bytes.decode(encoding))
    except Exception as exc:
        raise ValueError(f"{where}: invalid npy header literal") from exc
    if not isinstance(header, dict):
        raise ValueError(f"{where}: npy header is not a dict")
    if header.get("descr") != "<f8":
        raise ValueError(f"{where}: npy dtype must be little-endian float64 (<f8)")
    if header.get("fortran_order") is not False:
        raise ValueError(f"{where}: npy array must be C-order")
    shape = header.get("shape")
    if not isinstance(shape, tuple) or len(shape) != 2:
        raise ValueError(f"{where}: npy shape must be a 2-tuple")
    rows, cols = shape
    if (isinstance(rows, bool) or not isinstance(rows, int) or rows < 0 or
            isinstance(cols, bool) or not isinstance(cols, int) or cols < 0):
        raise ValueError(f"{where}: invalid npy shape {shape!r}")

    payload = data[hend:]
    expected = rows * cols * 8
    if len(payload) != expected:
        raise ValueError(
            f"{where}: npy payload size {len(payload)} != expected {expected}"
        )

    arr = array("d")
    if arr.itemsize != 8:
        raise RuntimeError("this Python build does not support 8-byte doubles in array('d')")
    arr.frombytes(payload)
    if sys.byteorder != "little":
        arr.byteswap()
    return arr, (rows, cols)


def read_npy(zf, npz_path, code, label):
    name = f"{code}_b_{label}.npy"
    try:
        data = zf.read(name)
    except KeyError as exc:
        raise ValueError(f"{npz_path}: missing npy member {name!r}") from exc
    return parse_npy(data, f"{npz_path}:{name}")


def check_finite(arr, where):
    for idx, x in enumerate(arr):
        if not math.isfinite(x):
            raise ValueError(f"{where}: non-finite value at flat index {idx}")


def compute_denoms(arr, where):
    check_finite(arr, where)
    n = len(arr)
    if n == 0:
        return array("I")
    sorted_vals = sorted(arr)
    out = array("I", [0]) * n
    bl = bisect_left
    for k, x in enumerate(arr):
        r = n - bl(sorted_vals, x - 1e-8)
        out[k] = 12 + r
    return out


def compare_votes_exact(frac, actual):
    p, q = actual.as_integer_ratio()
    fn = frac.numerator
    fd = frac.denominator
    num = abs(fn * q - p * fd)
    den = fd * q
    diff = num / den
    return diff, (num * TOLERANCE_DEN <= den)


def raise_mismatch(npz_path, group, doc, m, idx, target, frac, actual, diff):
    row, col = divmod(idx, m)
    msg = (
        f"fusion mismatch in {npz_path}: group={group} doc={doc} "
        f"row={row} col={col} target={target} "
        f"computed_votes={float(frac)!r} matrix_value={actual!r} "
        f"diff={diff!r} tolerance=1e-12"
    )
    print(msg, file=sys.stderr)
    raise ValueError(msg)


def sign_of(gap):
    if gap > PAIR_THRESHOLD:
        return 1
    if gap < -PAIR_THRESHOLD:
        return -1
    return 0


def emit_pairs(slots, m, denoms, inv, is_old, label_order,
               group, doc, writer, gstats):
    base_labels = BASE_OLD if is_old else BASE_COMMON
    segments = {}
    for idx, s in enumerate(slots):
        segments.setdefault(s["p"], []).append(idx)

    get_inv = inv.get
    for p in sorted(segments):
        inds = segments[p]
        ln = len(inds)
        for x in range(ln):
            i = inds[x]
            si = slots[i]
            a = si["j"]
            ati = si["at"]
            risk_i = si["risk"]
            ri = i * m
            for y in range(x + 1, ln):
                j = inds[y]
                sj = slots[j]
                if risk_i or sj["risk"]:
                    continue
                if sj["at"] - ati < 8:
                    continue
                b = sj["j"]
                if not (0 <= a < m and 0 <= b < m):
                    continue
                if a == b:
                    continue

                rj = j * m
                ia = ri + a
                ib = ri + b
                ja = rj + a
                jb = rj + b

                base_gaps = {}
                for lbl in base_labels:
                    d = denoms[lbl]
                    base_gaps[lbl] = (
                        get_inv(d[ia]) + get_inv(d[jb])
                        - get_inv(d[ib]) - get_inv(d[ja])
                    )

                text_gap = (
                    base_gaps["Sym"] + base_gaps["BM"]
                    + base_gaps["Chr"] + base_gaps["Mini"]
                )
                vals = {
                    "Sym": base_gaps["Sym"],
                    "BM": base_gaps["BM"],
                    "Chr": base_gaps["Chr"],
                    "Mini": base_gaps["Mini"],
                    "T": text_gap,
                    "qwen0": base_gaps["qwen0"],
                    "qwen12": base_gaps["qwen12"],
                    "Tqwen0": text_gap + base_gaps["qwen0"],
                    "Tqwen12": text_gap + base_gaps["qwen12"],
                }
                if is_old:
                    vals["dec12"] = base_gaps["dec12"]
                    vals["bloom12"] = base_gaps["bloom12"]
                    vals["smol16"] = base_gaps["smol16"]

                signs = {}
                gaps = {}
                for lbl in label_order:
                    g = vals[lbl]
                    signs[lbl] = sign_of(g)
                    gaps[lbl] = float(g)

                row = {
                    "group": group,
                    "doc": doc,
                    "p": p,
                    "i": i,
                    "j": j,
                    "a": a,
                    "b": b,
                    "sign": signs,
                    "gap": gaps,
                }
                writer.write(row)

                gstats["pairs"] += 1
                if (signs["T"] == -1 and signs["Tqwen0"] == -1
                        and signs["Tqwen12"] == -1):
                    gstats["neg3"] += 1
                    if signs["qwen0"] == -1 and signs["qwen12"] == -1:
                        gstats["neg5"] += 1
                if (signs["Sym"] == -1 and signs["BM"] == -1
                        and signs["Chr"] == -1 and signs["Mini"] == -1
                        and signs["qwen0"] == -1 and signs["qwen12"] == -1):
                    gstats["neg6"] += 1
                if (is_old and signs["qwen12"] == -1
                        and signs["dec12"] == -1
                        and signs["bloom12"] == -1
                        and signs["smol16"] == -1):
                    gstats["neg4mid"] += 1


def find_feasible_t(diffs):
    lower = None
    upper = None
    for dx, dy in diffs:
        a = dx - dy
        b = dy
        if a > 0:
            bound = -b / a
            if lower is None or bound > lower:
                lower = bound
        elif a < 0:
            bound = -b / a
            if upper is None or bound < upper:
                upper = bound
        else:
            if b <= 0:
                return False, None

    lo = Fraction(0, 1)
    if lower is not None and lower > lo:
        lo = lower
    hi = Fraction(1, 1)
    if upper is not None and upper < hi:
        hi = upper
    if not (lo < hi):
        return False, None

    t = (lo + hi) / 2
    for dx, dy in diffs:
        if not (t * dx + (1 - t) * dy > 0):
            return False, None
    return True, t


def emit_blocks(slots, m, denoms, inv, is_old, group, doc, writer, gstats):
    segments = {}
    for idx, s in enumerate(slots):
        segments.setdefault(s["p"], []).append(idx)

    get_inv = inv.get
    for p in sorted(segments):
        sites = segments[p]
        actual = [slots[i]["j"] for i in sites]
        if any(c < 0 or c >= m for c in actual):
            continue
        if len(set(actual)) < 2:
            continue

        counts = {}
        for c in actual:
            counts[c] = counts.get(c, 0) + 1
        n = len(actual)
        perm_count = math.factorial(n)
        for v in counts.values():
            perm_count //= math.factorial(v)

        if perm_count > 24:
            row = {
                "group": group,
                "doc": doc,
                "p": p,
                "sites": sites,
                "actual": actual,
                "count": perm_count,
                "status": "skipped",
            }
            writer.write(row)
            gstats["blocks"]["skipped"] += 1
            continue

        keys = sorted(counts.keys())
        alt_seqs = []
        seq = []

        def rec():
            if len(seq) == n:
                if seq != actual:
                    alt_seqs.append(seq.copy())
                return
            for c in keys:
                if counts[c] > 0:
                    counts[c] -= 1
                    seq.append(c)
                    rec()
                    seq.pop()
                    counts[c] += 1

        rec()
        if len(alt_seqs) + 1 != perm_count:
            raise RuntimeError(
                f"internal permutation count mismatch for {doc} segment {p}"
            )

        cell_cache = {}

        def cell_scores(site_i, col):
            key = (site_i, col)
            val = cell_cache.get(key)
            if val is None:
                flat = site_i * m + col
                x = (
                    get_inv(denoms["Sym"][flat])
                    + get_inv(denoms["BM"][flat])
                    + get_inv(denoms["Chr"][flat])
                    + get_inv(denoms["Mini"][flat])
                )
                y = get_inv(denoms["qwen12"][flat])
                val = (x, y)
                cell_cache[key] = val
            return val

        def sequence_scores(sq):
            xs = Fraction(0, 1)
            ys = Fraction(0, 1)
            for k, site_i in enumerate(sites):
                vx, vy = cell_scores(site_i, sq[k])
                xs += vx
                ys += vy
            return xs, ys

        x_actual, y_actual = sequence_scores(actual)
        alt_rows = []
        diffs = []
        for sq in alt_seqs:
            x_alt, y_alt = sequence_scores(sq)
            dx = x_actual - x_alt
            dy = y_actual - y_alt
            diffs.append((dx, dy))
            alt_rows.append({"seq": sq, "dx": str(dx), "dy": str(dy)})

        dominated = any(
            dx <= 0 and dy <= 0 and (dx < 0 or dy < 0)
            for dx, dy in diffs
        )
        if dominated:
            status = "dominated"
            chosen_t = None
        else:
            equal = any(dx == 0 and dy == 0 for dx, dy in diffs)
            if equal:
                status = "equal"
                chosen_t = None
            else:
                feasible, chosen_t = find_feasible_t(diffs)
                status = "feasible" if feasible else "conflict"
                if status == "conflict":
                    chosen_t = None

        row = {
            "group": group,
            "doc": doc,
            "p": p,
            "sites": sites,
            "actual": actual,
            "count": perm_count,
            "status": status,
            "alt": alt_rows,
        }
        if status == "feasible":
            row["t"] = str(chosen_t)
        writer.write(row)
        gstats["blocks"][status] += 1


def process_dataset(npz_path, articles, is_old, pairs_writer, blocks_writer,
                    groups, state):
    base_labels = BASE_OLD if is_old else BASE_COMMON
    label_order = SIGN_ORDER_OLD if is_old else SIGN_ORDER_COMMON

    with zipfile.ZipFile(npz_path, "r") as zf:
        for doc, (slots, expected_m) in articles.items():
            group = ("held" if doc in HELD else "develop") if is_old else "new"
            gstats = groups[group]
            rows_needed = len(slots)

            denoms = {}
            shape0 = None
            m = None
            for label in base_labels:
                arr, shape = read_npy(zf, npz_path, doc, label)
                if shape0 is None:
                    shape0 = shape
                    r_arr, c_arr = shape
                    if r_arr != rows_needed:
                        raise ValueError(
                            f"{npz_path}:{doc}: shape rows {r_arr} != len(slots) {rows_needed}"
                        )
                    if expected_m is not None and c_arr != expected_m:
                        raise ValueError(
                            f"{npz_path}:{doc}: shape cols {c_arr} != json m {expected_m}"
                        )
                    m = c_arr
                elif shape != shape0:
                    raise ValueError(
                        f"{npz_path}:{doc}:{label}: shape {shape} != {shape0}"
                    )
                denoms[label] = compute_denoms(
                    arr, f"{npz_path}:{doc}:{label}"
                )

            fusion_arrays = {}
            for flabel in ("T", "Tqwen0", "Tqwen12"):
                arr, shape = read_npy(zf, npz_path, doc, flabel)
                if shape != shape0:
                    raise ValueError(
                        f"{npz_path}:{doc}:{flabel}: shape {shape} != {shape0}"
                    )
                check_finite(arr, f"{npz_path}:{doc}:{flabel}")
                fusion_arrays[flabel] = arr

            n_cells = rows_needed * m
            inv = InvCache(n_cells + 12)
            get_inv = inv.get

            t_arr = fusion_arrays["T"]
            tq0_arr = fusion_arrays["Tqwen0"]
            tq12_arr = fusion_arrays["Tqwen12"]
            d_sym = denoms["Sym"]
            d_bm = denoms["BM"]
            d_chr = denoms["Chr"]
            d_mini = denoms["Mini"]
            d_q0 = denoms["qwen0"]
            d_q12 = denoms["qwen12"]

            for idx in range(n_cells):
                text_sum = (
                    get_inv(d_sym[idx]) + get_inv(d_bm[idx])
                    + get_inv(d_chr[idx]) + get_inv(d_mini[idx])
                )

                diff, ok = compare_votes_exact(text_sum, t_arr[idx])
                if diff > state["max_diff"]:
                    state["max_diff"] = diff
                if not ok:
                    raise_mismatch(
                        npz_path, group, doc, m, idx, "T",
                        text_sum, t_arr[idx], diff,
                    )

                q0_sum = text_sum + get_inv(d_q0[idx])
                diff, ok = compare_votes_exact(q0_sum, tq0_arr[idx])
                if diff > state["max_diff"]:
                    state["max_diff"] = diff
                if not ok:
                    raise_mismatch(
                        npz_path, group, doc, m, idx, "Tqwen0",
                        q0_sum, tq0_arr[idx], diff,
                    )

                q12_sum = text_sum + get_inv(d_q12[idx])
                diff, ok = compare_votes_exact(q12_sum, tq12_arr[idx])
                if diff > state["max_diff"]:
                    state["max_diff"] = diff
                if not ok:
                    raise_mismatch(
                        npz_path, group, doc, m, idx, "Tqwen12",
                        q12_sum, tq12_arr[idx], diff,
                    )

            state["cells"] += 3 * n_cells
            del fusion_arrays, t_arr, tq0_arr, tq12_arr

            emit_pairs(
                slots, m, denoms, inv, is_old, label_order,
                group, doc, pairs_writer, gstats,
            )
            emit_blocks(
                slots, m, denoms, inv, is_old,
                group, doc, blocks_writer, gstats,
            )


def make_group_stats(is_old):
    d = {
        "pairs": 0,
        "neg3": 0,
        "neg5": 0,
        "neg6": 0,
    }
    if is_old:
        d["neg4mid"] = 0
    d["blocks"] = {s: 0 for s in STATUSES}
    return d


def main():
    if hasattr(sys, "set_int_max_str_digits"):
        sys.set_int_max_str_digits(0)

    old_articles = load_json_articles("old.json", 17)
    new_articles = load_json_articles("new.json", 33)

    hashes = {
        "old.npz": sha256_file("old.npz"),
        "old.json": sha256_file("old.json"),
        "new.npz": sha256_file("new.npz"),
        "new.json": sha256_file("new.json"),
    }

    groups = {
        "develop": make_group_stats(True),
        "held": make_group_stats(True),
        "new": make_group_stats(False),
    }
    state = {"cells": 0, "max_diff": 0.0}

    writers = []
    try:
        pairs_writer = JsonListWriter("pairs.json")
        writers.append(pairs_writer)
        blocks_writer = JsonListWriter("blocks.json")
        writers.append(blocks_writer)

        process_dataset(
            "old.npz", old_articles, True,
            pairs_writer, blocks_writer, groups, state,
        )
        process_dataset(
            "new.npz", new_articles, False,
            pairs_writer, blocks_writer, groups, state,
        )
    except BaseException:
        for w in writers:
            w.abort()
        raise
    else:
        for w in writers:
            w.close()

    test_obj = {
        "sha256": hashes,
        "cells": state["cells"],
        "max_diff": float(state["max_diff"]),
        "groups": groups,
    }
    with open("test.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(
            test_obj, f, ensure_ascii=False,
            allow_nan=False, separators=(",", ":"),
        )
        f.write("\n")


if __name__ == "__main__":
    main()
