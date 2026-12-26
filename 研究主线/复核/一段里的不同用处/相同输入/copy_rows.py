#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Copy identical-description columns and window-a paragraph rows.

Reads only pack.json and scores.npz from the current directory, writes
fixed.npz (exclusive create) and delta.json.
"""

import ctypes
import json
import os
import sys
import time

# Keep NumPy/BLAS single-threaded; must be set before importing numpy.
for _name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_name] = "1"

import numpy as np

TIME_LIMIT_SECONDS = 15 * 60
MAX_PEAK_MIB = 250
MIN_AVAILABLE_MIB = 1750
WINDOWS = ("b", "l", "r", "a")
TOLERANCE = 1e-12
START_TIME = time.monotonic()


def fail(message):
    print("ERROR: " + message, file=sys.stderr, flush=True)
    raise SystemExit(1)


def available_memory_mib():
    if os.name == "nt":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = MEMORYSTATUSEX()
        status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        try:
            ok = ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
        except Exception:
            return None
        if not ok:
            return None
        return status.ullAvailPhys / (1024.0 * 1024.0)

    try:
        with open("/proc/meminfo", "r", encoding="ascii") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    return float(line.split()[1]) / 1024.0
    except OSError:
        pass
    return None


def check_limits():
    if time.monotonic() - START_TIME > TIME_LIMIT_SECONDS:
        fail("time limit of 15 minutes exceeded")
    avail = available_memory_mib()
    if avail is not None and avail < MIN_AVAILABLE_MIB:
        fail(
            "available physical memory %.1f MiB is below %d MiB"
            % (avail, MIN_AVAILABLE_MIB)
        )


def load_pack(path="pack.json"):
    with open(path, "r", encoding="utf-8") as handle:
        raw = json.load(handle)
    if not isinstance(raw, dict) or not raw:
        fail("pack.json must be a non-empty object")

    pack = {}
    for doc, item in raw.items():
        if not isinstance(doc, str) or not doc:
            fail("invalid document key in pack.json")
        if not isinstance(item, dict) or "p" not in item or "f" not in item:
            fail("document %r must contain p and f" % doc)
        paragraphs = item["p"]
        descriptions = item["f"]
        if not isinstance(paragraphs, list) or not all(
            isinstance(x, str) for x in paragraphs
        ):
            fail("document %r: p must be a list of strings" % doc)
        if not isinstance(descriptions, list) or not all(
            isinstance(x, str) for x in descriptions
        ):
            fail("document %r: f must be a list of strings" % doc)

        row_paragraphs = []
        row_is_first = []
        for paragraph_index, text in enumerate(paragraphs):
            count = text.count("[REF]")
            for occurrence_index in range(count):
                row_paragraphs.append(paragraph_index)
                row_is_first.append(occurrence_index == 0)

        groups_by_text = {}
        for column_index, text in enumerate(descriptions):
            groups_by_text.setdefault(text, []).append(column_index)
        duplicate_groups = [
            indices for indices in groups_by_text.values() if len(indices) > 1
        ]

        pack[doc] = {
            "p": paragraphs,
            "f": descriptions,
            "ref_count": len(row_paragraphs),
            "row_paragraphs": row_paragraphs,
            "row_is_first": row_is_first,
            "duplicate_groups": duplicate_groups,
        }
    return pack


def parse_key(key, pack):
    parts = key.rsplit("_", 2)
    if len(parts) != 3:
        fail("invalid matrix key format: %r" % key)
    doc, window, method = parts
    if doc not in pack:
        fail("matrix key %r refers to unknown document %r" % (key, doc))
    if window not in WINDOWS:
        fail("matrix key %r has invalid window %r" % (key, window))
    if not method:
        fail("matrix key %r has empty method" % key)
    return doc, window, method


def row_order(matrix):
    """Descending by value, ties by ascending column index."""
    n_rows, n_cols = matrix.shape
    if n_cols <= 1:
        return np.zeros(matrix.shape, dtype=np.intp)
    if matrix.dtype.kind == "f":
        return np.argsort(-matrix, axis=1, kind="stable")
    column_indices = np.arange(n_cols, dtype=np.intp)
    order = np.empty((n_rows, n_cols), dtype=np.intp)
    for row in range(n_rows):
        order[row] = np.lexsort(
            (column_indices, -matrix[row].astype(np.float64))
        )
    return order


def main():
    check_limits()

    pack = load_pack()

    # Inspect archive metadata and validate all shapes, counts, and finiteness.
    with np.load("scores.npz", allow_pickle=False) as archive:
        keys = list(archive.files)
        if not keys:
            fail("scores.npz contains no arrays")
        if len(set(keys)) != len(keys):
            fail("duplicate keys in scores.npz")

        parsed = {}
        methods_by_doc_window = {}
        docs_seen = set()

        for index, key in enumerate(keys):
            if index % 64 == 0:
                check_limits()
            doc, window, method = parse_key(key, pack)
            parsed[key] = (doc, window, method)
            docs_seen.add(doc)
            methods_by_doc_window.setdefault(doc, {}).setdefault(window, []).append(
                method
            )

            array = archive[key]
            if not isinstance(array, np.ndarray):
                fail("entry %r is not an ndarray" % key)
            if array.ndim != 2:
                fail("entry %r has ndim %d, expected 2" % (key, array.ndim))
            expected_shape = (
                pack[doc]["ref_count"],
                len(pack[doc]["f"]),
            )
            if array.shape != expected_shape:
                fail(
                    "entry %r has shape %r, expected %r"
                    % (key, array.shape, expected_shape)
                )
            if array.dtype.kind not in "fiu":
                fail("entry %r has non-real-numeric dtype %s" % (key, array.dtype))
            if not np.isfinite(array).all():
                fail("entry %r contains non-finite values" % key)

        if docs_seen != set(pack):
            missing = sorted(set(pack) - docs_seen)
            extra = sorted(docs_seen - set(pack))
            fail("document count mismatch; missing=%r extra=%r" % (missing, extra))

        for doc in pack:
            windows = methods_by_doc_window.get(doc, {})
            if set(windows) != set(WINDOWS):
                fail("document %r is missing windows" % doc)
            method_sets = [sorted(windows[w]) for w in WINDOWS]
            if any(len(ms) != len(set(ms)) for ms in method_sets):
                fail("document %r has duplicate methods in a window" % doc)
            first = method_sets[0]
            if len(first) == 0:
                fail("document %r has no methods" % doc)
            if any(ms != first for ms in method_sets[1:]):
                fail("document %r has inconsistent method sets across windows" % doc)
            expected_count = len(WINDOWS) * len(first)
            actual_count = sum(
                len(windows[w]) for w in WINDOWS
            )
            if actual_count != expected_count:
                fail("document %r matrix count mismatch" % doc)

        # Transform each matrix independently.
        fixed_arrays = {}
        delta = {}
        total_changed = 0
        overall_max_diff = 0.0

        for index, key in enumerate(keys):
            if index % 64 == 0:
                check_limits()
            doc, window, method = parsed[key]
            info = pack[doc]
            original = archive[key]
            result = original.copy()

            # 1) Copy first column of each identical-description group to all
            #    remaining columns in that group.
            for group in info["duplicate_groups"]:
                first_col = group[0]
                source = result[:, first_col]
                for col in group[1:]:
                    result[:, col] = source

            # 2) For window a only, copy the first row of each paragraph to
            #    every other row belonging to that same paragraph.
            if window == "a":
                first_row_for_paragraph = {}
                row_paragraphs = info["row_paragraphs"]
                row_is_first = info["row_is_first"]
                if len(row_paragraphs) != result.shape[0]:
                    fail("row count mismatch for %r" % key)
                for row in range(result.shape[0]):
                    paragraph = row_paragraphs[row]
                    if row_is_first[row]:
                        first_row_for_paragraph[paragraph] = row
                    else:
                        result[row, :] = result[
                            first_row_for_paragraph[paragraph], :
                        ]

            difference = np.abs(result - original)
            changed_mask = result != original
            changed_count = int(np.count_nonzero(changed_mask))
            max_abs_diff = (
                float(np.max(difference)) if difference.size else 0.0
            )

            # Integrity guards.
            if not np.isfinite(result).all():
                fail("transformation produced non-finite values for %r" % key)
            if max_abs_diff > TOLERANCE:
                position = np.unravel_index(
                    np.argmax(difference), difference.shape
                )
                fail(
                    "entry %r changed by %.17g at %r, exceeding %.1g"
                    % (key, max_abs_diff, position, TOLERANCE)
                )
            if method.startswith("T") and changed_count:
                position = tuple(int(x) for x in np.argwhere(changed_mask)[0])
                fail(
                    "T-method entry %r was modified at %r" % (key, position)
                )

            old_order = row_order(original)
            new_order = row_order(result)
            if result.shape[1]:
                row_order_changed = int(
                    np.count_nonzero(np.any(old_order != new_order, axis=1))
                )
            else:
                row_order_changed = 0

            fixed_arrays[key] = result
            delta[key] = {
                "changed_cells": changed_count,
                "max_abs_diff": max_abs_diff,
                "sort_changed_rows": row_order_changed,
            }
            total_changed += changed_count
            if max_abs_diff > overall_max_diff:
                overall_max_diff = max_abs_diff

    check_limits()

    if os.path.exists("fixed.npz"):
        fail("fixed.npz already exists; refusing to overwrite")
    if os.path.exists("delta.json"):
        fail("delta.json already exists; refusing to overwrite")

    # Exclusive create and write all original keys in their original order.
    with open("fixed.npz", "xb") as handle:
        np.savez(handle, **fixed_arrays)
    with open("delta.json", "x", encoding="utf-8") as handle:
        json.dump(delta, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")

    elapsed = time.monotonic() - START_TIME
    print(
        "wrote fixed.npz and delta.json: matrices=%d changed_cells=%d "
        "max_abs_diff=%.17g elapsed=%.3fs peak_limit=%dMiB"
        % (
            len(fixed_arrays),
            total_changed,
            overall_max_diff,
            elapsed,
            MAX_PEAK_MIB,
        ),
        flush=True,
    )


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as exc:
        print("ERROR: %s: %s" % (type(exc).__name__, exc), file=sys.stderr, flush=True)
        raise SystemExit(1)
