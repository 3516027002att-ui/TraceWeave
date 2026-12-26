#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import sys
import time
import traceback
from collections import Counter
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

# Keep numerical backends single-threaded before importing numpy.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import numpy as np
import psutil

BASE_DIR = Path(__file__).resolve().parent

INPUT_NAMES = (
    "pack.json",
    "mini.npz",
    "text.npz",
    "qwen.npz",
    "dec.npz",
    "bloom.npz",
    "smol.npz",
)
OUT_NPZ_NAME = "joint.npz"
OUT_JSON_NAME = "joint.json"

MIN_AVAILABLE_BYTES = 1700 * 1024 * 1024
MAX_PEAK_BYTES = 340 * 1024 * 1024

PAIRS = tuple(itertools.combinations(range(24), 2))
PAIR_COUNT = len(PAIRS)

MODEL_SOURCES = (
    ("qwen0", "qwen.npz", "_Tm0"),
    ("qwen12", "qwen.npz", "_Tm12"),
    ("dec0", "dec.npz", "_Tm0"),
    ("dec12", "dec.npz", "_Tm12"),
    ("bloom0", "bloom.npz", "_Tm0"),
    ("bloom12", "bloom.npz", "_Tm12"),
    ("smol0", "smol.npz", "_Tm0"),
    ("smol16", "smol.npz", "_Tm16"),
)


class ResourceLimitExceeded(RuntimeError):
    pass


class ResourceMonitor:
    def __init__(self) -> None:
        self._proc = psutil.Process(os.getpid())
        self.peak_bytes = 0
        self.min_available_bytes: Optional[int] = None
        self.sample(enforce=False)

    @staticmethod
    def _rusage_peak_bytes() -> int:
        try:
            import resource
        except Exception:
            return 0
        try:
            value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        except Exception:
            return 0
        if value < 0:
            return 0
        if sys.platform == "darwin":
            return value
        return value * 1024

    def _process_peak_bytes(self) -> int:
        try:
            info = self._proc.memory_info()
        except Exception:
            return self.peak_bytes
        rss = int(getattr(info, "rss", 0) or 0)
        peak_attr = getattr(info, "peak_wset", None)
        if peak_attr is None:
            peak_attr = getattr(info, "peak_rss", None)
        peak = int(peak_attr or 0)
        peak = max(peak, rss, self._rusage_peak_bytes())
        return peak

    def sample(self, *, enforce: bool = True) -> None:
        peak = self._process_peak_bytes()
        if peak > self.peak_bytes:
            self.peak_bytes = peak

        try:
            available: Optional[int] = int(psutil.virtual_memory().available)
        except Exception:
            available = None
        if available is not None:
            if self.min_available_bytes is None or available < self.min_available_bytes:
                self.min_available_bytes = available

        if enforce:
            if self.peak_bytes > MAX_PEAK_BYTES:
                raise ResourceLimitExceeded(
                    "process peak memory %d bytes exceeds %d bytes"
                    % (self.peak_bytes, MAX_PEAK_BYTES)
                )
            if available is not None and available < MIN_AVAILABLE_BYTES:
                raise ResourceLimitExceeded(
                    "available physical memory %d bytes is below %d bytes"
                    % (available, MIN_AVAILABLE_BYTES)
                )


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def require_matrix(
    arr: Any,
    name: str,
    expected_shape: Optional[tuple] = None,
) -> np.ndarray:
    matrix = np.asarray(arr, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError("%s: expected a 2-D matrix, got shape %r" % (name, matrix.shape))
    if expected_shape is not None and matrix.shape != expected_shape:
        raise ValueError(
            "%s: expected shape %r, got %r" % (name, expected_shape, matrix.shape)
        )
    if not np.isfinite(matrix).all():
        raise ValueError("%s: matrix contains non-finite values" % name)
    return matrix


def validate_pack(pack: Any) -> None:
    if not isinstance(pack, dict) or not pack:
        raise ValueError("pack.json must be a non-empty object")
    for code, entry in pack.items():
        if not isinstance(entry, dict):
            raise ValueError("pack entry %r must be an object" % (code,))
        paragraphs = entry.get("p")
        captions = entry.get("f")
        if (
            not isinstance(paragraphs, list)
            or len(paragraphs) != 24
            or not all(isinstance(s, str) for s in paragraphs)
        ):
            raise ValueError("pack entry %r: p must be an array of 24 strings" % (code,))
        if not isinstance(captions, list):
            raise ValueError("pack entry %r: f must be an array" % (code,))


def put_1d(outputs: Dict[str, np.ndarray], key: str, values: Any) -> None:
    arr = np.asarray(values, dtype=np.float64)
    if arr.shape != (PAIR_COUNT,):
        raise ValueError("%s: expected shape (%d,), got %r" % (key, PAIR_COUNT, arr.shape))
    if not np.isfinite(arr).all():
        raise ValueError("%s: result contains non-finite values" % key)
    if key in outputs:
        raise ValueError("duplicate output key: %s" % key)
    outputs[key] = arr


def put_arg(
    outputs: Dict[str, np.ndarray],
    key: str,
    values: Any,
    m: int,
) -> None:
    arr = np.asarray(values, dtype=np.float64)
    expected_shape = (PAIR_COUNT, m)
    if arr.shape != expected_shape:
        raise ValueError(
            "%s: expected shape %r, got %r" % (key, expected_shape, arr.shape)
        )
    if not np.isfinite(arr).all():
        raise ValueError("%s: arg matrix contains non-finite values" % key)
    if key in outputs:
        raise ValueError("duplicate output key: %s" % key)
    outputs[key] = arr


def trigram_counts(text: str) -> Counter:
    lowered = text.lower()
    if len(lowered) < 3:
        return Counter()
    return Counter(lowered[i : i + 3] for i in range(len(lowered) - 2))


def sparse_cosine(counts_a: Mapping, counts_b: Mapping) -> float:
    if not counts_a or not counts_b:
        return 0.0

    if len(counts_a) > len(counts_b):
        counts_a, counts_b = counts_b, counts_a

    dot = 0
    for token, value in counts_a.items():
        other = counts_b.get(token)
        if other is not None:
            dot += value * other

    norm_a_sq = 0
    for value in counts_a.values():
        norm_a_sq += value * value
    norm_b_sq = 0
    for value in counts_b.values():
        norm_b_sq += value * value

    denominator = math.sqrt(norm_a_sq) * math.sqrt(norm_b_sq)
    if denominator == 0.0:
        return 0.0
    return float(dot) / denominator


def compute_base_metrics(
    paragraphs: list,
    vectors: np.ndarray,
    trace_matrix: np.ndarray,
) -> tuple:
    mini_scores = np.empty(PAIR_COUNT, dtype=np.float64)
    chr_scores = np.empty(PAIR_COUNT, dtype=np.float64)
    distance_scores = np.empty(PAIR_COUNT, dtype=np.float64)
    trace_scores = np.empty(PAIR_COUNT, dtype=np.float64)

    norms = np.linalg.norm(vectors, axis=1)
    trigram_vectors = [trigram_counts(text) for text in paragraphs]
    trace_first = trace_matrix[:, 0]

    for k, (i, j) in enumerate(PAIRS):
        denominator = float(norms[i] * norms[j])
        if denominator == 0.0:
            mini_scores[k] = 0.0
        else:
            mini_scores[k] = float(np.dot(vectors[i], vectors[j]) / denominator)

        chr_scores[k] = sparse_cosine(trigram_vectors[i], trigram_vectors[j])
        distance_scores[k] = -float(j-i)
        trace_scores[k] = float(min(trace_first[i], trace_first[j]))

    return mini_scores, chr_scores, distance_scores, trace_scores


def transform_rows_for_row_method(matrix: np.ndarray) -> np.ndarray:
    n_rows, m_cols = matrix.shape
    transformed = np.empty_like(matrix, dtype=np.float64)

    for r in range(n_rows):
        row = matrix[r]
        sorted_row = np.sort(row)
        thresholds = row - 1e-8
        first_not_less = np.searchsorted(sorted_row, thresholds, side="left")
        counts = m_cols - first_not_less
        transformed[r] = 1.0 / (12.0 + counts)

    return transformed


def compute_matrix_metrics(
    matrix: np.ndarray,
    transformed_rows: np.ndarray,
) -> tuple:
    n_rows, m_cols = matrix.shape
    same_scores = np.empty(PAIR_COUNT, dtype=np.float64)
    any_scores = np.empty(PAIR_COUNT, dtype=np.float64)
    row_scores = np.empty(PAIR_COUNT, dtype=np.float64)
    null_scores = np.empty(PAIR_COUNT, dtype=np.float64)
    arg_matrix = np.empty((PAIR_COUNT, m_cols), dtype=np.float64)

    row_max = np.max(matrix, axis=1)

    for k, (i, j) in enumerate(PAIRS):
        row_i = matrix[i]
        row_j = matrix[j]

        column_mins = np.minimum(row_i, row_j)
        u = np.max(column_mins)
        same_scores[k] = float(u)

        any_scores[k] = float(min(row_max[i], row_max[j]))

        transformed_mins = np.minimum(transformed_rows[i], transformed_rows[j])
        row_scores[k] = float(np.max(transformed_mins))

        a = int(np.count_nonzero(row_i >= u))
        b = int(np.count_nonzero(row_j >= u))
        if b <= m_cols - a:
            numerator = math.comb(m_cols - a, b)
        else:
            # Insufficient combination count: take the combination as zero.
            numerator = 0
        denominator = math.comb(m_cols, b)
        null_scores[k] = 1.0 - (numerator / denominator)

        arg_matrix[k] = (column_mins == u).astype(np.float64)

    return same_scores, any_scores, row_scores, null_scores, arg_matrix


def emit_matrix_results(
    outputs: Dict[str, np.ndarray],
    code: str,
    label: str,
    matrix: np.ndarray,
    m_cols: int,
    monitor: ResourceMonitor,
) -> None:
    monitor.sample()
    transformed = transform_rows_for_row_method(matrix)
    same_scores, any_scores, row_scores, null_scores, arg_matrix = compute_matrix_metrics(
        matrix, transformed
    )
    del transformed
    monitor.sample()

    prefix = code + "_" + label
    put_1d(outputs, prefix + "_same", same_scores)
    put_1d(outputs, prefix + "_any", any_scores)
    put_1d(outputs, prefix + "_row", row_scores)
    put_1d(outputs, prefix + "_null", null_scores)
    put_arg(outputs, prefix + "_arg", arg_matrix, m_cols)
    monitor.sample()


def build_outputs(pack: Dict[str, Any], monitor: ResourceMonitor) -> Dict[str, np.ndarray]:
    validate_pack(pack)
    outputs: Dict[str, np.ndarray] = {}
    archive_names = (
        "mini.npz",
        "text.npz",
        "qwen.npz",
        "dec.npz",
        "bloom.npz",
        "smol.npz",
    )

    with ExitStack() as stack:
        archives = {
            name: stack.enter_context(
                np.load(BASE_DIR / name, allow_pickle=False)
            )
            for name in archive_names
        }

        for code in pack.keys():
            monitor.sample()
            entry = pack[code]
            paragraphs = entry["p"]
            captions = entry["f"]

            vector_matrix = require_matrix(
                archives["mini.npz"][code + "_p"],
                code + "_p",
                (24, 384),
            )
            text_matrix = require_matrix(
                archives["text.npz"][code + "_T"],
                code + "_T",
            )
            if text_matrix.shape[0] != 24:
                raise ValueError("%s_T must have 24 rows" % code)
            m_cols = int(text_matrix.shape[1])
            if m_cols < 1:
                raise ValueError("%s_T must have at least one column" % code)
            if len(captions) != m_cols:
                raise ValueError(
                    "pack entry %r: len(f)=%d does not match matrix columns m=%d"
                    % (code, len(captions), m_cols)
                )
            trace_matrix = require_matrix(
                archives["text.npz"][code + "_Trace"],
                code + "_Trace",
                (24, m_cols),
            )
            monitor.sample()

            mini_scores, chr_scores, distance_scores, trace_scores = compute_base_metrics(
                paragraphs, vector_matrix, trace_matrix
            )
            put_1d(outputs, code + "_Mini", mini_scores)
            put_1d(outputs, code + "_Chr", chr_scores)
            put_1d(outputs, code + "_Distance", distance_scores)
            put_1d(outputs, code + "_Trace", trace_scores)
            monitor.sample()

            emit_matrix_results(outputs, code, "T", text_matrix, m_cols, monitor)
            del text_matrix, trace_matrix, vector_matrix

            for label, filename, suffix in MODEL_SOURCES:
                monitor.sample()
                matrix = require_matrix(
                    archives[filename][code + suffix],
                    code + suffix,
                    (24, m_cols),
                )
                emit_matrix_results(outputs, code, label, matrix, m_cols, monitor)
                del matrix

            monitor.sample()

    return outputs


def write_report(report: Dict[str, Any]) -> None:
    payload = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    with open(BASE_DIR / OUT_JSON_NAME, "x", encoding="utf-8", newline="\n") as fh:
        fh.write(payload)


def main() -> None:
    start_mono = time.perf_counter()
    start_time = utc_now()

    monitor: Optional[ResourceMonitor] = None
    input_hashes: Dict[str, Optional[str]] = {name: None for name in INPUT_NAMES}
    output_hashes: Dict[str, Optional[str]] = {OUT_NPZ_NAME: None}
    error_info: Optional[Dict[str, str]] = None
    status = "ok"
    npz_attempted = False

    try:
        monitor = ResourceMonitor()
        monitor.sample(enforce=True)

        hash_errors: Dict[str, str] = {}
        for name in INPUT_NAMES:
            try:
                input_hashes[name] = sha256_file(BASE_DIR / name)
            except Exception as exc:
                hash_errors[name] = "%s: %s" % (type(exc).__name__, exc)
            monitor.sample(enforce=True)
        if hash_errors:
            detail = "; ".join("%s: %s" % (k, v) for k, v in hash_errors.items())
            raise FileNotFoundError("input file hashing failed: " + detail)

        with open(BASE_DIR / "pack.json", "r", encoding="utf-8") as fh:
            pack = json.load(fh)
        monitor.sample(enforce=True)

        outputs = build_outputs(pack, monitor)
        monitor.sample(enforce=True)

        npz_attempted = True
        with open(BASE_DIR / OUT_NPZ_NAME, "xb") as archive:
            np.savez(archive, **outputs)
        monitor.sample(enforce=True)
        output_hashes[OUT_NPZ_NAME] = sha256_file(BASE_DIR / OUT_NPZ_NAME)
        monitor.sample(enforce=True)

    except BaseException as exc:
        status = "failed"
        error_info = {
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        }
        raise
    finally:
        if monitor is not None:
            try:
                monitor.sample(enforce=False)
            except Exception:
                pass

        if npz_attempted:
            npz_path = BASE_DIR / OUT_NPZ_NAME
            try:
                output_hashes[OUT_NPZ_NAME] = (
                    sha256_file(npz_path) if npz_path.is_file() else None
                )
            except Exception:
                output_hashes[OUT_NPZ_NAME] = None

        end_time = utc_now()
        elapsed_seconds = max(0.0, time.perf_counter() - start_mono)
        peak_bytes = monitor.peak_bytes if monitor is not None else None
        min_available = (
            monitor.min_available_bytes if monitor is not None else None
        )

        report: Dict[str, Any] = {
            "status": status,
            "start_time": start_time,
            "end_time": end_time,
            "elapsed_seconds": elapsed_seconds,
            "input_sha256": input_hashes,
            "output_sha256": output_hashes,
            "peak_memory_bytes": peak_bytes,
            "peak_memory_mib": (
                peak_bytes / (1024 * 1024) if peak_bytes is not None else None
            ),
            "min_available_memory_bytes": min_available,
            "min_available_memory_mib": (
                min_available / (1024 * 1024) if min_available is not None else None
            ),
            "limits": {
                "min_available_memory_bytes": MIN_AVAILABLE_BYTES,
                "min_available_memory_mib": 1700.0,
                "max_peak_memory_bytes": MAX_PEAK_BYTES,
                "max_peak_memory_mib": 340.0,
            },
            "error": error_info,
        }

        try:
            write_report(report)
        except BaseException:
            if error_info is None:
                raise


if __name__ == "__main__":
    main()
