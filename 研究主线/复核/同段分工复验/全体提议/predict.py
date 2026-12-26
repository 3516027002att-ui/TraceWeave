# -*- coding: utf-8 -*-
import io
import json
import time
import zipfile

import numpy as np
import psutil


WINDOWS = ("u", "w")
LAYERS = ("0", "12")
QSPECS = (("u", "0"), ("u", "12"), ("w", "0"), ("w", "12"))
OFFER_METHODS = ("u_qwen0", "u_qwen12", "w_qwen0", "w_qwen12")


def fail(msg):
    raise ValueError(msg)


def _reject_json_constant(value):
    fail("invalid JSON numeric constant: %s" % (value,))


def _object_without_duplicates(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            fail("duplicate JSON key: %r" % (key,))
        result[key] = value
    return result


def load_pack(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(
            handle,
            object_pairs_hook=_object_without_duplicates,
            parse_constant=_reject_json_constant,
        )


def prepare_pack(pack):
    if not isinstance(pack, dict):
        fail("pack.json top level must be an object")
    if not pack:
        fail("pack.json contains no articles")

    order = []
    metas = {}
    for article, obj in pack.items():
        if not isinstance(article, str) or not article:
            fail("article code must be a nonempty string")
        if not isinstance(obj, dict):
            fail("article %r must map to an object" % (article,))
        if "p" not in obj or "f" not in obj:
            fail("article %r must contain p and f" % (article,))

        paragraphs = obj["p"]
        candidates = obj["f"]
        if not isinstance(paragraphs, list) or not paragraphs:
            fail("article %r p must be a nonempty string array" % (article,))
        if not isinstance(candidates, list):
            fail("article %r f must be a string array" % (article,))
        if len(candidates) < 2:
            fail("article %r needs at least two candidate columns" % (article,))
        for value in candidates:
            if not isinstance(value, str):
                fail("article %r f must contain only strings" % (article,))

        segments = []
        row_pos = 0
        for seg_index, paragraph in enumerate(paragraphs):
            if not isinstance(paragraph, str):
                fail("article %r p must contain only strings" % (article,))
            marker_count = 0
            for token in paragraph.split():
                if token == "[REF]":
                    marker_count += 1
            if marker_count < 1:
                fail(
                    "article %r segment %d contains no [REF] marker"
                    % (article, seg_index)
                )
            segments.append((row_pos, row_pos + marker_count))
            row_pos += marker_count

        metas[article] = {
            "rows": row_pos,
            "cols": len(candidates),
            "f": candidates,
            "segments": segments,
            "markers": row_pos,
        }
        order.append(article)

    return order, metas


def assign_score_keys(score_files, order):
    if len(score_files) != len(set(score_files)):
        fail("scores.npz contains duplicate keys")

    by_article = {article: [] for article in order}
    for key in score_files:
        if not isinstance(key, str) or not key:
            fail("scores.npz contains an invalid key")
        matches = [article for article in order if key.startswith(article + "_")]
        if not matches:
            fail("scores key %r is not assigned to any article" % (key,))
        owner = max(matches, key=len)
        remainder = key[len(owner) + 1 :]
        if "_" not in remainder:
            fail("scores key %r does not follow k_window_method" % (key,))
        window, method = remainder.split("_", 1)
        if not window or not method:
            fail("scores key %r does not follow k_window_method" % (key,))
        by_article[owner].append(key)

    base_keys = {}
    for article in order:
        keys = by_article[article]
        if len(keys) != 70:
            fail(
                "article %r has %d scores matrices, expected 70"
                % (article, len(keys))
            )
        keyset = set(keys)
        for window in WINDOWS:
            for layer in LAYERS:
                qkey = "%s_%s_qwen%s" % (article, window, layer)
                tkey = "%s_%s_Tqwen%s" % (article, window, layer)
                if qkey in keyset:
                    fail("scores.npz already contains %r" % (qkey,))
                if tkey in keyset:
                    fail("scores.npz already contains %r" % (tkey,))

        literal_base = "%s_b_T" % (article,)
        same_window_keys = {
            window: "%s_%s_T" % (article, window) for window in WINDOWS
        }
        if literal_base in keyset:
            selected = {window: literal_base for window in WINDOWS}
        elif all(key in keyset for key in same_window_keys.values()):
            selected = same_window_keys
        else:
            missing = [
                key
                for key in [literal_base]
                + list(same_window_keys.values())
                if key not in keyset
            ]
            fail(
                "article %r is missing base score keys: %s"
                % (article, ", ".join(missing))
            )
        base_keys[article] = selected

    return by_article, base_keys


def check_distance_keys(dist_npz, order):
    files = set(dist_npz.files)
    for article in order:
        for window in WINDOWS:
            for layer in LAYERS:
                key = "%s_%s_%s" % (article, window, layer)
                if key not in files:
                    fail("distance.npz is missing key %r" % (key,))


def ensure_finite(array, name):
    rows, cols = array.shape
    step = max(1, 500000 // max(1, cols))
    for start in range(0, rows, step):
        block = array[start : start + step]
        if not np.isfinite(block).all():
            fail("%s contains NaN or infinity" % (name,))


def adopt_array(raw, name, rows, cols, writable):
    if not isinstance(raw, np.ndarray):
        fail("%s is not an array" % (name,))
    if raw.dtype != np.dtype(np.float64):
        fail("%s is not float64" % (name,))
    if raw.ndim != 2:
        fail("%s is not two-dimensional" % (name,))
    if raw.shape != (rows, cols):
        fail(
            "%s has shape %r, expected (%d, %d)"
            % (name, raw.shape, rows, cols)
        )
    ensure_finite(raw, name)
    need_copy = (not raw.flags.c_contiguous) or (
        writable and not raw.flags.writeable
    )
    if need_copy:
        return np.array(raw, dtype=np.float64, order="C", copy=True)
    return raw


def normalize_duplicate_columns(array, candidates, name):
    groups = {}
    for index, text in enumerate(candidates):
        groups.setdefault(text, []).append(index)

    for indices in groups.values():
        if len(indices) <= 1:
            continue
        reference = indices[0]
        col_min = array[:, reference].copy()
        col_max = array[:, reference].copy()
        for index in indices[1:]:
            column = array[:, index]
            np.minimum(col_min, column, out=col_min)
            np.maximum(col_max, column, out=col_max)
        if np.any((col_max - col_min) > 1e-12):
            fail(
                "%s: duplicate candidate text columns differ by more than 1e-12"
                % (name,)
            )
        for index in indices[1:]:
            array[:, index] = array[:, reference]


def make_tqwen(base, score, name):
    sorted_values = np.sort(score, axis=None)
    total = sorted_values.size
    result = np.empty(base.shape, dtype=np.float64)
    flat_score = score.reshape(-1)
    flat_base = base.reshape(-1)
    flat_result = result.reshape(-1)
    chunk = min(max(1, total), 1000000)
    for start in range(0, total, chunk):
        end = min(total, start + chunk)
        thresholds = flat_score[start:end] - 1e-8
        lower = np.searchsorted(sorted_values, thresholds, side="left")
        ranks = (total - lower).astype(np.float64)
        flat_result[start:end] = flat_base[start:end] + (
            1.0 / (12.0 + ranks)
        )
    ensure_finite(result, name)
    return result


class NpzStreamWriter:
    def __init__(self, path):
        self._zip = zipfile.ZipFile(
            path,
            mode="w",
            compression=zipfile.ZIP_STORED,
            allowZip64=True,
        )
        self._keys = set()

    def add(self, key, array):
        if not isinstance(key, str) or not key:
            fail("invalid output npz key")
        if key in self._keys:
            fail("duplicate output npz key %r" % (key,))
        if not isinstance(array, np.ndarray):
            fail("%s output is not an array" % (key,))
        if array.dtype != np.dtype(np.float64):
            fail("%s output is not float64" % (key,))
        if array.ndim != 2:
            fail("%s output is not two-dimensional" % (key,))
        ensure_finite(array, key)
        if not array.flags.c_contiguous:
            array = np.ascontiguousarray(array, dtype=np.float64)

        header_buffer = io.BytesIO()
        header = {
            "descr": np.lib.format.dtype_to_descr(array.dtype),
            "fortran_order": False,
            "shape": tuple(int(size) for size in array.shape),
        }
        np.lib.format.write_array_header_1_0(header_buffer, header)

        entry_name = key + ".npy"
        with self._zip.open(entry_name, mode="w", force_zip64=True) as handle:
            handle.write(header_buffer.getvalue())
            byte_view = memoryview(
                array.reshape(-1).view(np.uint8)
            )
            chunk_size = 8 * 1024 * 1024
            for start in range(0, len(byte_view), chunk_size):
                handle.write(byte_view[start : start + chunk_size])

        self._keys.add(key)

    def close(self):
        if self._zip is not None:
            self._zip.close()
            self._zip = None


def write_rank_entry(handle, key, array, first_entry):
    if not first_entry:
        handle.write(",")
    handle.write(json.dumps(key, ensure_ascii=False))
    handle.write(":[")
    rows, cols = array.shape
    row_chunk = max(1, min(rows, 131072 // max(1, cols)))
    wrote_row = False
    for start in range(0, rows, row_chunk):
        block = array[start : start + row_chunk]
        order = np.argsort(-block, axis=1, kind="stable")
        for row in range(order.shape[0]):
            if wrote_row:
                handle.write(",")
            handle.write("[")
            handle.write(",".join(map(str, order[row].tolist())))
            handle.write("]")
            wrote_row = True
    handle.write("]")


def emit_offers(handle, score, segments):
    rows, cols = score.shape
    if cols < 2:
        fail("at least two candidate columns are required for offers")

    row_ids = np.arange(rows)
    top1 = np.argmax(score, axis=1)
    top_value = score[row_ids, top1].copy()
    score[row_ids, top1] = -np.inf
    second = np.argmax(score, axis=1)
    second_value = score[row_ids, second].copy()

    top1_list = top1.tolist()
    top_value_list = top_value.tolist()
    second_list = second.tolist()
    second_value_list = second_value.tolist()

    total = 0
    first_entry = True
    buffer = []

    def flush_buffer():
        nonlocal first_entry
        if not buffer:
            return
        if first_entry:
            handle.write(",".join(buffer))
            first_entry = False
        else:
            handle.write("," + ",".join(buffer))
        buffer.clear()

    for seg_index, (seg_start, seg_end) in enumerate(segments):
        if seg_end - seg_start < 2:
            continue
        for i in range(seg_start, seg_end - 1):
            ci = top1_list[i]
            vi = top_value_list[i]
            si = second_list[i]
            svi = second_value_list[i]
            for j in range(i + 1, seg_end):
                cj = top1_list[j]
                if ci != cj:
                    a = ci
                    b = cj
                else:
                    common = ci
                    first_total = vi + second_value_list[j]
                    second_total = svi + top_value_list[j]
                    if first_total > second_total:
                        a = common
                        b = second_list[j]
                    elif second_total > first_total:
                        a = si
                        b = common
                    else:
                        sj = second_list[j]
                        if si < common:
                            a = si
                            b = common
                        else:
                            a = common
                            b = sj
                buffer.append("[%d,%d,%d,%d,%d]" % (seg_index, i, j, a, b))
                total += 1
                if len(buffer) >= 8192:
                    flush_buffer()
    flush_buffer()
    return total


class Meter:
    def __init__(self):
        self.start = time.perf_counter()
        self.process = psutil.Process()
        self.peak_bytes = 0
        self.min_available = None
        self.sample()

    def sample(self):
        info = self.process.memory_info()
        rss = int(getattr(info, "rss", 0) or 0)
        peak_wset = getattr(info, "peak_wset", None)
        peak_wset = int(peak_wset) if peak_wset is not None else 0
        candidate = max(rss, peak_wset)
        if candidate > self.peak_bytes:
            self.peak_bytes = candidate
        available = int(psutil.virtual_memory().available)
        if self.min_available is None or available < self.min_available:
            self.min_available = available


def main():
    meter = Meter()
    pack = load_pack("pack.json")
    order, metas = prepare_pack(pack)
    total_markers = sum(metas[article]["markers"] for article in order)

    with np.load("scores.npz", allow_pickle=False) as scores_npz, np.load(
        "distance.npz", allow_pickle=False
    ) as distance_npz:
        if not hasattr(scores_npz, "files") or not hasattr(
            distance_npz, "files"
        ):
            fail("scores.npz and distance.npz must be npz archives")

        score_files = list(scores_npz.files)
        score_keys_by, base_keys_by = assign_score_keys(score_files, order)
        check_distance_keys(distance_npz, order)
        meter.sample()

        writer = NpzStreamWriter("combined.npz")
        ranks_handle = None
        offers_handle = None
        try:
            ranks_handle = open(
                "ranks.json", "w", encoding="utf-8", newline="\n"
            )
            offers_handle = open(
                "offers.json", "w", encoding="utf-8", newline="\n"
            )
            ranks_handle.write("{")
            offers_handle.write("{")

            ranks_first = True
            offers_article_first = True
            total_matrices = 0
            total_cells = 0
            proposal_counts = {
                "%s_qwen%s" % (window, layer): 0
                for window, layer in QSPECS
            }

            for article in order:
                meta = metas[article]
                rows = meta["rows"]
                cols = meta["cols"]
                candidates = meta["f"]
                segments = meta["segments"]
                needed_bases = set(base_keys_by[article].values())
                base_arrays = {}

                for score_key in score_keys_by[article]:
                    raw = scores_npz[score_key]
                    array = adopt_array(
                        raw, score_key, rows, cols, writable=False
                    )
                    if score_key in needed_bases:
                        base_arrays[score_key] = array

                    writer.add(score_key, array)
                    total_matrices += 1
                    total_cells += rows * cols
                    write_rank_entry(
                        ranks_handle, score_key, array, ranks_first
                    )
                    ranks_first = False
                    meter.sample()
                    del raw
                    del array

                bases = {}
                for window in WINDOWS:
                    base_key = base_keys_by[article][window]
                    if base_key not in base_arrays:
                        fail(
                            "internal error: base key %r was not loaded"
                            % (base_key,)
                        )
                    bases[window] = base_arrays[base_key]

                if not offers_article_first:
                    offers_handle.write(",")
                offers_handle.write(
                    json.dumps(article, ensure_ascii=False)
                )
                offers_handle.write(":{")
                offers_article_first = False
                offers_method_first = True

                for window, layer in QSPECS:
                    method = "%s_qwen%s" % (window, layer)
                    distance_key = "%s_%s_%s" % (
                        article,
                        window,
                        layer,
                    )
                    raw = distance_npz[distance_key]
                    score = adopt_array(
                        raw, distance_key, rows, cols, writable=True
                    )
                    del raw
                    normalize_duplicate_columns(
                        score, candidates, distance_key
                    )
                    ensure_finite(score, distance_key)

                    qwen_key = "%s_%s_qwen%s" % (
                        article,
                        window,
                        layer,
                    )
                    writer.add(qwen_key, score)
                    total_matrices += 1
                    total_cells += rows * cols
                    write_rank_entry(
                        ranks_handle, qwen_key, score, ranks_first
                    )
                    ranks_first = False
                    meter.sample()

                    tqwen_key = "%s_%s_Tqwen%s" % (
                        article,
                        window,
                        layer,
                    )
                    tqwen = make_tqwen(
                        bases[window], score, tqwen_key
                    )
                    writer.add(tqwen_key, tqwen)
                    total_matrices += 1
                    total_cells += rows * cols
                    write_rank_entry(
                        ranks_handle, tqwen_key, tqwen, ranks_first
                    )
                    ranks_first = False
                    meter.sample()
                    del tqwen

                    if not offers_method_first:
                        offers_handle.write(",")
                    offers_handle.write(
                        json.dumps(method, ensure_ascii=False)
                    )
                    offers_handle.write(":[")
                    offers_method_first = False
                    count = emit_offers(
                        offers_handle, score, segments
                    )
                    offers_handle.write("]")
                    proposal_counts[method] += count
                    meter.sample()
                    del score

                offers_handle.write("}")

            ranks_handle.write("}")
            offers_handle.write("}")
            if total_matrices != 78 * len(order):
                fail("unexpected combined matrix count")
        finally:
            if ranks_handle is not None:
                ranks_handle.close()
            if offers_handle is not None:
                offers_handle.close()
            writer.close()

    meter.sample()
    elapsed = time.perf_counter() - meter.start
    if meter.min_available is None:
        fail("failed to measure available memory")

    stats = {
        "articles": len(order),
        "markers": total_markers,
        "matrices": total_matrices,
        "cells": total_cells,
        "proposals": {
            method: int(proposal_counts[method])
            for method in OFFER_METHODS
        },
        "elapsed_sec": round(float(elapsed), 6),
        "peak_mib": round(meter.peak_bytes / 1048576.0, 3),
        "min_available_mib": round(
            meter.min_available / 1048576.0, 3
        ),
    }
    with open("stats.json", "w", encoding="utf-8", newline="\n") as handle:
        json.dump(
            stats,
            handle,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        handle.write("\n")


if __name__ == "__main__":
    main()
