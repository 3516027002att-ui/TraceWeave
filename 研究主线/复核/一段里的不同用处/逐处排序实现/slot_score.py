#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compute slot-level lexical, mini, and pooled-vector score matrices."""

import os

for _thread_env in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
    "GOTO_NUM_THREADS",
    "OMP_THREAD_LIMIT",
    "NUMEXPR_MAX_THREADS",
):
    os.environ[_thread_env] = "1"
os.environ["MKL_DYNAMIC"] = "FALSE"
os.environ["OMP_DYNAMIC"] = "FALSE"

import sys
import time

PROGRAM_START = time.perf_counter()

import hashlib
import json
from pathlib import Path

import numpy as np
import psutil

import retrieval

try:
    import resource as _resource
except ImportError:
    _resource = None


MIB = 1024.0 * 1024.0
MIN_FREE_BYTES = 1750.0 * MIB
MAX_PEAK_BYTES = 480.0 * MIB
TIME_LIMIT_SEC = 25.0 * 60.0

WINDOWS = ("b", "l", "r", "a")
POOL_SPECS = (
    ("qwen", "qwen-pool.npz", (("m0", 0), ("m1", 1), ("m12", 12), ("m24", 24))),
    ("dec", "dec-pool.npz", (("m0", 0), ("m1", 1), ("m12", 12), ("m24", 24))),
    ("bloom", "bloom-pool.npz", (("m0", 0), ("m1", 1), ("m12", 12), ("m24", 24))),
    ("smol", "smol-pool.npz", (("m0", 0), ("m1", 1), ("m16", 16), ("m32", 32))),
)
INPUT_FILENAMES = (
    "local.json",
    "mini.npz",
    "qwen-pool.npz",
    "dec-pool.npz",
    "bloom-pool.npz",
    "smol-pool.npz",
)


class ResourceGuard:
    def __init__(self):
        self.start = PROGRAM_START
        self.proc = psutil.Process()
        self.peak_bytes = 0
        self.min_free_bytes = self._available_bytes()
        self._sample()
        self.check("startup")

    def _available_bytes(self):
        return int(psutil.virtual_memory().available)

    def _process_peak_bytes(self):
        try:
            info = self.proc.memory_info()
        except Exception:
            return 0
        rss = int(getattr(info, "rss", 0) or 0)
        peak = int(getattr(info, "peak_wset", 0) or 0)
        if peak <= 0 and _resource is not None:
            try:
                usage = _resource.getrusage(_resource.RUSAGE_SELF).ru_maxrss
                if sys.platform == "darwin":
                    peak = int(usage)
                else:
                    peak = int(usage) * 1024
            except Exception:
                peak = 0
        return max(rss, peak)

    def _sample(self):
        available = self._available_bytes()
        if available < self.min_free_bytes:
            self.min_free_bytes = available
        peak = self._process_peak_bytes()
        if peak > self.peak_bytes:
            self.peak_bytes = peak

    def check(self, where):
        self._sample()
        elapsed = time.perf_counter() - self.start
        if elapsed > TIME_LIMIT_SEC:
            raise RuntimeError(
                f"time limit exceeded at {where}: "
                f"{elapsed:.3f}s > {TIME_LIMIT_SEC:.0f}s"
            )
        if self.min_free_bytes < MIN_FREE_BYTES:
            raise RuntimeError(
                f"available physical memory below 1750 MiB at {where}: "
                f"{self.min_free_bytes / MIB:.3f} MiB"
            )
        if self.peak_bytes > MAX_PEAK_BYTES:
            raise RuntimeError(
                f"process peak memory above 480 MiB at {where}: "
                f"{self.peak_bytes / MIB:.3f} MiB"
            )

    @property
    def peak_mib(self):
        return self.peak_bytes / MIB

    @property
    def min_free_mib(self):
        return self.min_free_bytes / MIB


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def load_local(path):
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError("local.json must contain a JSON object")
    docs = []
    for code, entry in data.items():
        if not isinstance(code, str) or not code:
            raise ValueError("local.json document codes must be non-empty strings")
        if not isinstance(entry, dict):
            raise ValueError(f"local.json entry {code} must be an object")
        if "p" not in entry or "f" not in entry:
            raise ValueError(f"local.json entry {code} must contain p and f")
        p = entry["p"]
        f = entry["f"]
        if not isinstance(p, list) or not isinstance(f, list):
            raise ValueError(f"local.json entry {code} must have list p and f")
        if any(not isinstance(text, str) for text in p):
            raise ValueError(f"local.json entry {code} p must contain only strings")
        if any(not isinstance(text, str) for text in f):
            raise ValueError(f"local.json entry {code} f must contain only strings")
        if len(p) % 4 != 0:
            raise ValueError(
                f"local.json entry {code} p length must be divisible by 4"
            )
        s = len(p) // 4
        m = len(f)
        p_windows = [p[idx::4] for idx in range(4)]
        missing = [
            np.asarray([text == "missing" for text in p_window], dtype=bool)
            for p_window in p_windows
        ]
        docs.append(
            {
                "code": code,
                "p": p,
                "f": f,
                "s": s,
                "m": m,
                "p_windows": p_windows,
                "missing": missing,
            }
        )
    return docs


def validate_matrix(arr, name, expected_shape=None):
    arr = np.asarray(arr)
    if arr.dtype.kind not in ("i", "u", "f"):
        raise ValueError(f"{name} must be a real numeric array")
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2-D, got shape {arr.shape}")
    if expected_shape is not None and arr.shape != expected_shape:
        raise ValueError(
            f"{name} shape {arr.shape} does not match expected {expected_shape}"
        )
    if arr.dtype != np.float64:
        arr = np.asarray(arr, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    return arr


def store_array(out, key, arr, shape):
    if key in out:
        raise ValueError(f"duplicate output key: {key}")
    arr = np.asarray(arr)
    if arr.dtype.kind not in ("i", "u", "f"):
        raise ValueError(f"output {key} must be a real numeric array")
    arr = np.asarray(arr, dtype=np.float64)
    if arr.shape != shape:
        raise ValueError(
            f"output {key} shape {arr.shape} does not match {shape}"
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"output {key} contains non-finite values")
    out[key] = arr


def homogenize_mini(matrix, p_texts, f_texts):
    row_groups = {}
    for i, text in enumerate(p_texts):
        row_groups.setdefault(text, []).append(i)
    if matrix.shape[1] > 0:
        for idxs in row_groups.values():
            if len(idxs) > 1:
                avg = np.mean(matrix[idxs, :], axis=0, dtype=np.float64)
                matrix[idxs, :] = avg

    col_groups = {}
    for j, text in enumerate(f_texts):
        col_groups.setdefault(text, []).append(j)
    if matrix.shape[0] > 0:
        for idxs in col_groups.values():
            if len(idxs) > 1:
                avg = np.mean(matrix[:, idxs], axis=1, dtype=np.float64)
                matrix[:, idxs] = avg[:, None]
    return matrix


def center_rows(X):
    first = X[0]
    if np.all(X == first):
        return np.zeros_like(X, dtype=np.float64)
    Y = X - first
    mean = np.mean(Y, axis=0, dtype=np.float64)
    return Y - mean


def process_lexical_doc(doc, raw_mini, guard, out, mini_label):
    code = doc["code"]
    s = doc["s"]
    m = doc["m"]
    shape = (s, m)

    matrix = validate_matrix(
        raw_mini,
        f"{mini_label}:{code}_cos",
        expected_shape=(4 * s, m),
    )
    matrix_h = homogenize_mini(
        np.array(matrix, dtype=np.float64, copy=True),
        doc["p"],
        doc["f"],
    )

    T_by_window = {}
    for wi, v in enumerate(WINDOWS):
        guard.check(f"lexical {code} {v}")
        p_texts = doc["p_windows"][wi]
        missing = doc["missing"][wi]

        Sym, BM, Chr, _Trace = retrieval.compute_lexical(p_texts, doc["f"])
        Sym = np.asarray(Sym, dtype=np.float64)
        BM = np.asarray(BM, dtype=np.float64)
        Chr = np.asarray(Chr, dtype=np.float64)
        if Sym.shape != shape or BM.shape != shape or Chr.shape != shape:
            raise RuntimeError(f"lexical shape mismatch for {code} {v}")

        if np.any(missing):
            Sym[missing, :] = 0.0
            BM[missing, :] = 0.0
            Chr[missing, :] = 0.0

        Mini = np.array(matrix_h[wi::4, :], dtype=np.float64, copy=True)
        if Mini.shape != shape:
            raise RuntimeError(f"mini shape mismatch for {code} {v}")
        if np.any(missing):
            Mini[missing, :] = 0.0

        rSym = retrieval.rank_matrix(Sym)
        rBM = retrieval.rank_matrix(BM)
        rChr = retrieval.rank_matrix(Chr)
        rMini = retrieval.rank_matrix(Mini)
        T = rSym + rBM + rChr + rMini
        if np.any(missing):
            T[missing, :] = 0.0

        store_array(out, f"{code}_{v}_Sym", Sym, shape)
        store_array(out, f"{code}_{v}_BM", BM, shape)
        store_array(out, f"{code}_{v}_Chr", Chr, shape)
        store_array(out, f"{code}_{v}_Mini", Mini, shape)
        store_array(out, f"{code}_{v}_T", T, shape)
        T_by_window[v] = T

    doc["T"] = T_by_window


def average_f_vectors(F, f_texts):
    F_work = np.array(F, dtype=np.float64, copy=True)
    groups = {}
    for j, text in enumerate(f_texts):
        groups.setdefault(text, []).append(j)
    for idxs in groups.values():
        if len(idxs) > 1:
            avg = np.mean(F[idxs, :], axis=0, dtype=np.float64)
            F_work[idxs, :] = avg
    return F_work


def process_pool_matrix(matrix, docs, label, guard, out):
    total_rows = int(matrix.shape[0])
    dim = int(matrix.shape[1])
    offset = 0

    for doc in docs:
        guard.check(f"{label} doc start {doc['code']}")
        code = doc["code"]
        s = doc["s"]
        m = doc["m"]
        n_p = 4 * s
        n_f = m
        if offset + n_p + n_f > total_rows:
            raise ValueError(f"pool rows exhausted before {code} in {label}")

        P_all = matrix[offset : offset + n_p, :]
        F_all = matrix[offset + n_p : offset + n_p + n_f, :]
        if P_all.shape[0] != n_p or F_all.shape[0] != n_f:
            raise RuntimeError(f"pool row slice mismatch for {code} in {label}")

        for wi in range(4):
            missing = doc["missing"][wi]
            if np.any(missing):
                p_selected = P_all[wi::4, :]
                if p_selected.shape[0] != s:
                    raise RuntimeError(
                        f"empty-row window shape mismatch for {code} in {label}"
                    )
                if np.any(p_selected[missing, :] != 0.0):
                    raise ValueError(
                        f"empty row is not all zero for {label} {code} "
                        f"{WINDOWS[wi]}"
                    )

        F_work = average_f_vectors(F_all, doc["f"])
        if m == 0:
            F_centered = F_work
        else:
            F_centered = center_rows(F_work)

        for wi, v in enumerate(WINDOWS):
            guard.check(f"{label} {code} {v}")
            shape = (s, m)
            missing = doc["missing"][wi]
            active = ~missing

            if not np.any(active):
                cos_arr = np.zeros(shape, dtype=np.float64)
                tplus = np.zeros(shape, dtype=np.float64)
            else:
                p_selected = P_all[wi::4, :]
                P_centered = np.zeros((s, dim), dtype=np.float64)
                active_rows = p_selected[active, :]
                P_centered[active, :] = center_rows(active_rows)

                cos_arr = retrieval.cosine_matrix(P_centered, F_centered)
                if cos_arr.shape != shape:
                    raise RuntimeError(
                        f"cosine shape mismatch for {label} {code} {v}"
                    )
                cos_arr = np.asarray(cos_arr, dtype=np.float64)
                if np.any(missing):
                    cos_arr[missing, :] = 0.0

                rcos = retrieval.rank_matrix(cos_arr)
                tplus = doc["T"][v] + rcos
                if np.any(missing):
                    tplus[missing, :] = 0.0

            if np.any(missing):
                cos_arr[missing, :] = 0.0

            store_array(out, f"{code}_{v}_{label}", cos_arr, shape)
            store_array(out, f"{code}_{v}_T{label}", tplus, shape)

        offset += n_p + n_f

    if offset != total_rows:
        raise RuntimeError(
            f"pool total row mismatch for {label}: {offset} != {total_rows}"
        )


def process_vectors(docs, base_dir, guard, out):
    total_rows = sum(4 * doc["s"] + doc["m"] for doc in docs)

    for model_name, filename, layers in POOL_SPECS:
        path = base_dir / filename
        guard.check(f"open {filename}")
        with np.load(path, allow_pickle=False) as z:
            expected_keys = [key for key, _layer in layers]
            if set(z.files) != set(expected_keys) or len(z.files) != len(expected_keys):
                raise ValueError(
                    f"{filename} keys mismatch: expected {expected_keys}, "
                    f"got {list(z.files)}"
                )

            expected_dim = None
            for zkey, layer in layers:
                guard.check(f"load {filename}:{zkey}")
                arr = z[zkey]
                arr = validate_matrix(arr, f"{filename}:{zkey}")
                if arr.shape[0] != total_rows:
                    raise ValueError(
                        f"{filename}:{zkey} has {arr.shape[0]} rows, "
                        f"expected {total_rows}"
                    )
                if arr.shape[1] <= 0:
                    raise ValueError(f"{filename}:{zkey} has invalid width")
                if expected_dim is None:
                    expected_dim = int(arr.shape[1])
                elif arr.shape[1] != expected_dim:
                    raise ValueError(
                        f"{filename}:{zkey} width {arr.shape[1]} does not "
                        f"match {expected_dim}"
                    )
                guard.check(f"loaded {filename}:{zkey}")

                label = f"{model_name}{layer}"
                process_pool_matrix(arr, docs, label, guard, out)
                del arr
                guard.check(f"done {filename}:{zkey}")


def main():
    guard = ResourceGuard()
    base_dir = Path.cwd()

    scores_path = base_dir / "scores.npz"
    stats_path = base_dir / "stats.json"
    if scores_path.exists() or stats_path.exists():
        raise FileExistsError("scores.npz or stats.json already exists")

    input_hashes = {}
    for filename in INPUT_FILENAMES:
        input_hashes[filename] = sha256_file(base_dir / filename)

    program_hashes = {
        "retrieval.py": sha256_file(Path(retrieval.__file__).resolve()),
        "slot_score.py": sha256_file(Path(__file__).resolve()),
    }
    guard.check("hashed inputs and programs")

    docs = load_local(base_dir / "local.json")
    guard.check("loaded local.json")

    out = {}
    mini_path = base_dir / "mini.npz"
    expected_mini_keys = {doc["code"] + "_cos" for doc in docs}
    with np.load(mini_path, allow_pickle=False) as zm:
        if set(zm.files) != expected_mini_keys:
            raise ValueError(
                f"{mini_path} keys mismatch: expected "
                f"{sorted(expected_mini_keys)}, got {list(zm.files)}"
            )
        for doc in docs:
            guard.check(f"mini doc start {doc['code']}")
            key = doc["code"] + "_cos"
            raw_mini = zm[key]
            process_lexical_doc(doc, raw_mini, guard, out, mini_path.name)
            del raw_mini
            guard.check(f"mini doc done {doc['code']}")
    guard.check("lexical and mini done")

    process_vectors(docs, base_dir, guard, out)
    guard.check("all scores done")

    model_labels = []
    for model_name, _filename, layers in POOL_SPECS:
        for _zkey, layer in layers:
            model_labels.append(f"{model_name}{layer}")

    expected_count = len(docs) * len(WINDOWS) * 37
    if len(out) != expected_count:
        raise RuntimeError(
            f"output matrix count mismatch: {len(out)} != {expected_count}"
        )

    for doc in docs:
        code = doc["code"]
        shape = (doc["s"], doc["m"])
        for v in WINDOWS:
            for label in ("Sym", "BM", "Chr", "Mini", "T"):
                key = f"{code}_{v}_{label}"
                if key not in out:
                    raise RuntimeError(f"missing output key: {key}")
                arr = out[key]
                if arr.shape != shape or arr.dtype != np.float64:
                    raise RuntimeError(f"invalid output matrix: {key}")
                if not np.all(np.isfinite(arr)):
                    raise ValueError(f"output {key} contains non-finite values")
            for label in model_labels:
                for key in (f"{code}_{v}_{label}", f"{code}_{v}_T{label}"):
                    if key not in out:
                        raise RuntimeError(f"missing output key: {key}")
                    arr = out[key]
                    if arr.shape != shape or arr.dtype != np.float64:
                        raise RuntimeError(f"invalid output matrix: {key}")
                    if not np.all(np.isfinite(arr)):
                        raise ValueError(
                            f"output {key} contains non-finite values"
                        )

    matrix_count = len(out)
    total_cells = int(sum(int(arr.size) for arr in out.values()))
    guard.check("before writing scores.npz")

    with scores_path.open("xb") as fh:
        np.savez(fh, **out)

    output_digest = sha256_file(scores_path)
    guard.check("after writing scores.npz")

    meta = {
        "input_sha256": input_hashes,
        "program_sha256": program_hashes,
        "output_sha256": {"scores.npz": output_digest},
        "seconds": float(time.perf_counter() - PROGRAM_START),
        "peak_mib": float(guard.peak_mib),
        "min_free_mib": float(guard.min_free_mib),
        "matrix_count": int(matrix_count),
        "total_cells": int(total_cells),
    }
    with stats_path.open("x", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    return meta


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
