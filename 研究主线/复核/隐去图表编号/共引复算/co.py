import os

for _thread_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_thread_var] = "1"

import ctypes
import json
import math
import time
from itertools import combinations

import numpy as np


START_TIME = time.monotonic()
MIN_AVAILABLE_BYTES = 1700 * 1024 * 1024
MAX_PEAK_BYTES = 356 * 1024 * 1024
MAX_ELAPSED_SECONDS = 20 * 60

METHODS = (
    "text/T",
    "qwen/Tm0",
    "qwen/Tm12",
    "dec/Tm0",
    "dec/Tm12",
    "bloom/Tm0",
    "bloom/Tm12",
    "smol/Tm0",
    "smol/Tm16",
)

PAIRS = list(combinations(range(24), 2))
if len(PAIRS) != 276:
    raise RuntimeError("expected 276 unordered segment pairs")


class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_uint32),
        ("dwMemoryLoad", ctypes.c_uint32),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    ]


class _ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_uint32),
        ("PageFaultCount", ctypes.c_uint32),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


_HAVE_WIN = os.name == "nt"
if _HAVE_WIN:
    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _psapi = ctypes.WinDLL("psapi", use_last_error=True)
    _kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    _kernel32.GlobalMemoryStatusEx.argtypes = [
        ctypes.POINTER(_MemoryStatusEx)
    ]
    _kernel32.GlobalMemoryStatusEx.restype = ctypes.c_int
    _psapi.GetProcessMemoryInfo.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_ProcessMemoryCounters),
        ctypes.c_uint32,
    ]
    _psapi.GetProcessMemoryInfo.restype = ctypes.c_int

_min_available = None
_peak_working_set = 0


def _query_memory():
    available = None
    peak = None
    if _HAVE_WIN:
        status = _MemoryStatusEx()
        status.dwLength = ctypes.sizeof(_MemoryStatusEx)
        if _kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            available = int(status.ullAvailPhys)
        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(_ProcessMemoryCounters)
        handle = _kernel32.GetCurrentProcess()
        if _psapi.GetProcessMemoryInfo(
            handle, ctypes.byref(counters), counters.cb
        ):
            peak = int(counters.PeakWorkingSetSize)
    return available, peak


def _check_resources():
    global _min_available, _peak_working_set
    available, peak = _query_memory()
    if available is not None:
        if _min_available is None or available < _min_available:
            _min_available = available
        if available < MIN_AVAILABLE_BYTES:
            raise MemoryError(
                "available physical memory below 1700 MiB: "
                f"{available / (1024 * 1024):.3f} MiB"
            )
    if peak is not None:
        if peak > _peak_working_set:
            _peak_working_set = peak
        if peak >= MAX_PEAK_BYTES:
            raise MemoryError(
                "peak working set at or above 356 MiB: "
                f"{peak / (1024 * 1024):.3f} MiB"
            )
    elapsed = time.monotonic() - START_TIME
    if elapsed >= MAX_ELAPSED_SECONDS:
        raise TimeoutError(f"time limit exceeded: {elapsed:.3f} s")


def _expected_common_probability(h, a, b, m):
    if h <= 0 or a <= 0 or b <= 0:
        return 0.0
    total = 0.0
    for r in range(1, min(h, a, b) + 1):
        denominator = math.comb(m, r)
        term = (
            math.comb(h, r)
            * math.comb(a, r)
            * math.comb(b, r)
        ) / (denominator * denominator)
        if r & 1:
            total += term
        else:
            total -= term
    return total


def _top_pairs(top, m):
    result = []
    if not isinstance(top, list):
        return result
    for item in top[:12]:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            continue
        p, f = item
        if type(p) is not int or type(f) is not int:
            continue
        if 0 <= p < 24 and 0 <= f < m:
            result.append((p, f))
    return result


def _segment_sets(pairs, m):
    sets = [set() for _ in range(24)]
    for p, f in pairs:
        if 0 <= p < 24 and 0 <= f < m:
            sets[p].add(f)
    return sets


def _reader_pairs(pack_entry, suffix):
    path = os.path.join("reader", suffix + ".json")
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    p_texts = pack_entry["p"]
    f_texts = pack_entry["f"]
    m = len(f_texts)
    seen = set()
    free = set()
    strict = set()
    for item in data[:12]:
        if not isinstance(item, dict):
            continue
        p = item.get("p")
        f = item.get("f")
        if type(p) is not int or type(f) is not int:
            continue
        if p < 0 or p >= 24 or f < 0 or f >= m:
            continue
        pair = (p, f)
        if pair in seen:
            continue
        seen.add(pair)
        free.add(pair)
        quote = item.get("quote")
        caption = item.get("caption")
        if not isinstance(quote, str) or not isinstance(caption, str):
            continue
        quote_len = len(quote)
        caption_len = len(caption)
        if not (1 <= quote_len <= 180 and 1 <= caption_len <= 180):
            continue
        if quote not in p_texts[p] or caption not in f_texts[f]:
            continue
        strict.add(pair)
    return free, strict


def _projected_metrics(
    segment_sets,
    class_ids,
    true_flags,
    true_shared,
    true_h,
    true_total,
    m,
):
    class_sets = [set() for _ in range(24)]
    for i in range(24):
        if segment_sets[i]:
            class_sets[i] = {class_ids[c] for c in segment_sets[i]}

    submitted_pairs = 0
    intersection_pairs = 0
    shared_true_column_pairs = 0
    class_only_extra_pairs = 0
    expectations = []

    for k, (i, j) in enumerate(PAIRS):
        si = segment_sets[i]
        sj = segment_sets[j]
        shared = (si & sj) if (si and sj) else None
        is_true = bool(true_flags[k])

        if shared:
            submitted_pairs += 1
            if is_true:
                intersection_pairs += 1

        if is_true:
            if shared and (shared & true_shared[k]):
                shared_true_column_pairs += 1
            if si and sj:
                expectations.append(
                    _expected_common_probability(
                        int(true_h[k]), len(si), len(sj), m
                    )
                )
        else:
            ci = class_sets[i]
            cj = class_sets[j]
            if ci and cj and (ci & cj):
                class_only_extra_pairs += 1

    return [
        int(true_total),
        int(submitted_pairs),
        int(intersection_pairs),
        int(shared_true_column_pairs),
        int(class_only_extra_pairs),
        float(math.fsum(expectations)),
    ]


def _direct_entries(npz, key, true_flags, true_total):
    prefix = key + "_"
    selected = []
    for name in sorted(npz.files):
        if not name.startswith(prefix):
            continue
        base = name[len(prefix):]
        if base.endswith(".npy"):
            base = base[:-4]
        included = (
            base in ("Mini", "Chr", "Distance", "Trace")
            or base.endswith(("_same", "_any", "_row"))
        )
        if not included:
            continue
        array = npz[name]
        if getattr(array, "ndim", None) != 1:
            continue
        if array.shape[0] != 276:
            raise ValueError(
                f"{key}/{base}: expected 276 scores, got {array.shape}"
            )
        selected.append((base, name))

    indices = np.arange(276, dtype=np.int64)
    direct = {}
    for base, name in selected:
        scores = np.asarray(npz[name], dtype=np.float64)
        order = np.lexsort((indices, -scores))
        ordered_true = true_flags[order]
        cumulative = np.cumsum(ordered_true, dtype=np.int64)
        hits = [
            int(cumulative[2]),
            int(cumulative[5]),
            int(cumulative[11]),
        ]
        if true_total > 0:
            hit_positions = np.flatnonzero(ordered_true) + 1
            precision_sum = 0.0
            for rank, position in enumerate(hit_positions, start=1):
                precision_sum += rank / int(position)
            ap = precision_sum / true_total
        else:
            ap = None
        top = [int(value) for value in order[:12]]
        direct[base] = {"hits": hits, "ap": ap, "top": top}
    return direct


def main():
    _check_resources()

    with open("pack.json", "r", encoding="utf-8") as handle:
        pack = json.load(handle)
    with open("truth.json", "r", encoding="utf-8") as handle:
        truth = json.load(handle)
    with open("result.json", "r", encoding="utf-8") as handle:
        results = json.load(handle)

    _check_resources()

    truth_cache = {}

    def truth_for(suffix):
        cached = truth_cache.get(suffix)
        if cached is not None:
            return cached
        by_segment = [set() for _ in range(24)]
        for pair in truth[suffix]:
            segment = int(pair[0])
            column = int(pair[1])
            by_segment[segment].add(column)
        shared_by_pair = []
        flags = np.zeros(276, dtype=np.bool_)
        h_values = np.zeros(276, dtype=np.int64)
        total = 0
        for k, (i, j) in enumerate(PAIRS):
            shared = by_segment[i] & by_segment[j]
            shared_by_pair.append(shared)
            h = len(shared)
            h_values[k] = h
            if h > 0:
                flags[k] = True
                total += 1
        cached = (flags, shared_by_pair, h_values, total)
        truth_cache[suffix] = cached
        return cached

    output = {}
    with np.load("joint.npz", allow_pickle=False) as npz:
        for key, pack_entry in pack.items():
            _check_resources()
            suffix = key[1:]
            true_flags, true_shared, true_h, true_total = truth_for(suffix)

            direct = _direct_entries(
                npz, key, true_flags, true_total
            )

            f_texts = pack_entry["f"]
            m = len(f_texts)
            class_map = {}
            class_ids = []
            for text in f_texts:
                if text not in class_map:
                    class_map[text] = len(class_map)
                class_ids.append(class_map[text])

            projected = {}
            key_results = results[key]
            for method in METHODS:
                submitted = _top_pairs(
                    key_results[method]["top"], m
                )
                segment_sets = _segment_sets(submitted, m)
                projected[method] = _projected_metrics(
                    segment_sets,
                    class_ids,
                    true_flags,
                    true_shared,
                    true_h,
                    true_total,
                    m,
                )

            if key.startswith("v"):
                free_pairs, strict_pairs = _reader_pairs(
                    pack_entry, suffix
                )
                projected["free"] = _projected_metrics(
                    _segment_sets(free_pairs, m),
                    class_ids,
                    true_flags,
                    true_shared,
                    true_h,
                    true_total,
                    m,
                )
                projected["strict"] = _projected_metrics(
                    _segment_sets(strict_pairs, m),
                    class_ids,
                    true_flags,
                    true_shared,
                    true_h,
                    true_total,
                    m,
                )

            output[key] = {
                "direct": direct,
                "projected": projected,
            }
            _check_resources()

    _check_resources()
    with open("co.json", "x", encoding="utf-8", newline="\n") as handle:
        json.dump(
            output,
            handle,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        )

    _check_resources()
    elapsed = time.monotonic() - START_TIME
    available_text = (
        "unknown"
        if _min_available is None
        else f"{_min_available / (1024 * 1024):.3f}"
    )
    peak_text = (
        "unknown"
        if not _peak_working_set
        else f"{_peak_working_set / (1024 * 1024):.3f}"
    )
    print(
        f"entries={len(output)} "
        f"elapsed_sec={elapsed:.6f} "
        f"peak_working_set_mib={peak_text} "
        f"min_available_physical_mib={available_text}"
    )


if __name__ == "__main__":
    main()
