#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Retrieval feature builder. Run one mode at a time."""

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
import math
import re
import shutil
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import psutil

try:
    import resource as _resource
except ImportError:
    _resource = None


MIB = 1024.0 * 1024.0
MIN_FREE_BYTES = 1700.0 * MIB
MAX_PEAK_BYTES = 450.0 * MIB
TIME_LIMIT_SEC = 15.0 * 60.0
ALLOWED_MODES = {"text", "qwen", "dec", "bloom", "smol"}

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_TRACE_RE_1 = re.compile(
    r"\b(?:in|from|see|to|of|as|and|the)\s*[,.;:)]", re.IGNORECASE
)
_TRACE_RE_2 = re.compile(
    r"^(?:shows?|presents?|illustrates?|indicates?|depicts?|reports?|summari[zs]es?)\b",
    re.IGNORECASE,
)
_TRACE_RE_3 = re.compile(
    r"\b(?:shown|displayed|presented|summari[zs]ed|listed|illustrated|"
    r"plotted|depicted|reported|results|columns?|panels?)\b",
    re.IGNORECASE,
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
                f"available physical memory below 1700 MiB at {where}: "
                f"{self.min_free_bytes / MIB:.3f} MiB"
            )
        if self.peak_bytes > MAX_PEAK_BYTES:
            raise RuntimeError(
                f"process peak memory above 450 MiB at {where}: "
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


def _tokenize(text):
    return _TOKEN_RE.findall(text.lower())


def _u_scale(v, L, L0):
    if L0 <= 0.0:
        return 0.0
    return 2.2 * v / (v + 0.3 + 0.9 * L / L0)


def _char_trigrams(text):
    s = text.lower()
    n = len(s)
    if n < 3:
        return Counter()
    return Counter(s[i : i + 3] for i in range(n - 2))


def compute_lexical(p_texts, f_texts):
    n_p = len(p_texts)
    n_f = len(f_texts)

    p_tokens = [_tokenize(t) for t in p_texts]
    f_tokens = [_tokenize(t) for t in f_texts]
    pool_tokens = p_tokens + f_tokens

    N = len(pool_tokens)
    counts = [Counter(toks) for toks in pool_tokens]
    lengths = [len(toks) for toks in pool_tokens]
    L0 = math.fsum(lengths) / N if N else 0.0

    df_pool = Counter()
    for cnt in counts:
        for word in cnt:
            df_pool[word] += 1
    idf_sym = {
        word: math.log((N + 1) / (df_pool[word] + 0.5)) for word in df_pool
    }
    u_pool = []
    for idx, cnt in enumerate(counts):
        length = lengths[idx]
        u_pool.append(
            {word: _u_scale(v, length, L0) for word, v in cnt.items()}
        )

    Sym = np.zeros((n_p, n_f), dtype=np.float64)
    for i in range(n_p):
        cp = counts[i]
        up = u_pool[i]
        for j in range(n_f):
            idx_f = n_p + j
            cf = counts[idx_f]
            uf = u_pool[idx_f]
            common = cp.keys() & cf.keys()
            if common:
                Sym[i, j] = math.fsum(
                    idf_sym[word] * up[word] * uf[word]
                    for word in sorted(common)
                )

    N_lib = n_p
    lib_counts = counts[:n_p]
    lib_lengths = lengths[:n_p]
    L0_lib = math.fsum(lib_lengths) / N_lib if N_lib else 0.0
    df_lib = Counter()
    for cnt in lib_counts:
        for word in cnt:
            df_lib[word] += 1
    idf_lib = {
        word: math.log((N_lib + 1) / (df_lib[word] + 0.5))
        for word in df_lib
    }
    u_lib = []
    for idx in range(n_p):
        length = lib_lengths[idx]
        u_lib.append(
            {
                word: _u_scale(v, length, L0_lib)
                for word, v in lib_counts[idx].items()
            }
        )

    BM = np.zeros((n_p, n_f), dtype=np.float64)
    for i in range(n_p):
        cp = lib_counts[i]
        up = u_lib[i]
        for j in range(n_f):
            cf = counts[n_p + j]
            common = cp.keys() & cf.keys()
            if common:
                BM[i, j] = math.fsum(
                    idf_lib[word] * up[word] * cf[word]
                    for word in sorted(common)
                )

    p_tri = [_char_trigrams(t) for t in p_texts]
    f_tri = [_char_trigrams(t) for t in f_texts]
    p_norms = [
        math.sqrt(math.fsum(v * v for v in cnt.values())) for cnt in p_tri
    ]
    f_norms = [
        math.sqrt(math.fsum(v * v for v in cnt.values())) for cnt in f_tri
    ]

    Chr = np.zeros((n_p, n_f), dtype=np.float64)
    for i in range(n_p):
        cp = p_tri[i]
        dp = p_norms[i]
        for j in range(n_f):
            cf = f_tri[j]
            df_norm = f_norms[j]
            if dp == 0.0 or df_norm == 0.0:
                continue
            common = cp.keys() & cf.keys()
            num = math.fsum(
                cp[gram] * cf[gram] for gram in sorted(common)
            )
            Chr[i, j] = num / (dp * df_norm)

    Trace = np.zeros((n_p, n_f), dtype=np.float64)
    for i, p_text in enumerate(p_texts):
        b1 = 1 if _TRACE_RE_1.search(p_text) else 0
        b2 = 1 if _TRACE_RE_2.search(p_text) else 0
        b3 = 1 if _TRACE_RE_3.search(p_text) else 0
        score = (
            4.0 * b1
            + 3.0 * b2
            + 2.0 * b3
            + min(1000, len(p_text)) / 1000.0
        )
        if n_f:
            Trace[i, :] = score

    return Sym, BM, Chr, Trace


def rank_matrix(A):
    A = np.asarray(A, dtype=np.float64)
    if A.ndim != 2:
        raise ValueError(f"rank input must be 2-D, got shape {A.shape}")
    if not np.all(np.isfinite(A)):
        raise ValueError("rank input contains non-finite values")
    flat = A.reshape(-1)
    if flat.size == 0:
        return np.zeros(A.shape, dtype=np.float64)
    sorted_vals = np.sort(flat)
    thresholds = flat - 1e-8
    idx = np.searchsorted(sorted_vals, thresholds, side="left")
    counts = flat.size - idx
    out = 1.0 / (12.0 + counts.astype(np.float64))
    return out.reshape(A.shape)


def center_group(X):
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"centering input must be 2-D, got shape {X.shape}")
    if X.shape[0] == 0:
        return X.copy()
    first = X[0]
    if np.all(X == first):
        return np.zeros_like(X, dtype=np.float64)
    Y = X - first
    mean = np.mean(Y, axis=0, dtype=np.float64)
    return Y - mean


def cosine_matrix(P, F):
    P = np.asarray(P, dtype=np.float64)
    F = np.asarray(F, dtype=np.float64)
    if P.ndim != 2 or F.ndim != 2:
        raise ValueError("cosine inputs must be 2-D")
    if P.shape[1] != F.shape[1]:
        raise ValueError("cosine input dimensions differ")
    n_p = P.shape[0]
    n_f = F.shape[0]
    if n_p == 0 or n_f == 0 or P.shape[1] == 0:
        return np.zeros((n_p, n_f), dtype=np.float64)

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        p_sq = np.einsum("ij,ij->i", P, P, dtype=np.float64, optimize=False)
        f_sq = np.einsum("ij,ij->i", F, F, dtype=np.float64, optimize=False)
        p_norm = np.sqrt(p_sq)
        f_norm = np.sqrt(f_sq)
        dot = P @ F.T
        denom = p_norm[:, None] * f_norm[None, :]
        out = np.zeros((n_p, n_f), dtype=np.float64)
        mask = denom > 0.0
        np.divide(dot, denom, out=out, where=mask)
    return out


def load_pack(path):
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError("pack.json must contain a JSON object")
    docs = []
    seen = set()
    for code, entry in data.items():
        if not isinstance(code, str) or not code:
            raise ValueError("pack.json codes must be non-empty strings")
        if code in seen:
            raise ValueError(f"duplicate code in pack.json: {code}")
        seen.add(code)
        if not isinstance(entry, dict):
            raise ValueError(f"pack entry {code} must be an object")
        if "p" not in entry or "f" not in entry:
            raise ValueError(f"pack entry {code} must contain p and f")
        p = entry["p"]
        f = entry["f"]
        if not isinstance(p, list) or len(p) != 24:
            raise ValueError(
                f"pack entry {code} p must be a list of 24 strings"
            )
        if not isinstance(f, list):
            raise ValueError(
                f"pack entry {code} f must be a list of strings"
            )
        if any(not isinstance(x, str) for x in p):
            raise ValueError(
                f"pack entry {code} p must contain only strings"
            )
        if any(not isinstance(x, str) for x in f):
            raise ValueError(
                f"pack entry {code} f must contain only strings"
            )
        docs.append({"code": code, "p": p, "f": f})
    return docs


def _as_float64_matrix(arr, name):
    arr = np.asarray(arr)
    if arr.dtype.kind not in ("i", "u", "f"):
        raise ValueError(f"{name} must be a real numeric array")
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2-D, got shape {arr.shape}")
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


def validate_output_arrays(arrays):
    for key, arr in arrays.items():
        if not isinstance(key, str) or not key:
            raise ValueError("output key must be a non-empty string")
        if not isinstance(arr, np.ndarray):
            raise ValueError(f"output {key} is not an ndarray")
        if arr.dtype != np.float64:
            raise ValueError(f"output {key} dtype is not float64")
        if arr.ndim != 2 or arr.shape[0] != 24:
            raise ValueError(
                f"output {key} must have shape (24, C), got {arr.shape}"
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"output {key} contains non-finite values")


def build_text_mode(docs, guard, mini_path):
    out = {}
    with np.load(mini_path, allow_pickle=False) as zm:
        for doc in docs:
            guard.check("text document start")
            code = doc["code"]
            p_texts = doc["p"]
            f_texts = doc["f"]
            n_f = len(f_texts)
            shape = (24, n_f)

            mini_key = code + "_cos"
            if mini_key not in zm.files:
                raise ValueError(f"{mini_path} missing key {mini_key}")
            Mini = _as_float64_matrix(
                zm[mini_key], f"{mini_path}:{mini_key}"
            )
            if Mini.shape != shape:
                raise ValueError(
                    f"{mini_path}:{mini_key} shape {Mini.shape} "
                    f"does not match {shape}"
                )
            Mini = Mini.copy()

            Sym, BM, Chr, Trace = compute_lexical(p_texts, f_texts)
            T = (
                rank_matrix(Sym)
                + rank_matrix(BM)
                + rank_matrix(Chr)
                + rank_matrix(Mini)
            )

            store_array(out, code + "_Mini", Mini, shape)
            store_array(out, code + "_Sym", Sym, shape)
            store_array(out, code + "_BM", BM, shape)
            store_array(out, code + "_Chr", Chr, shape)
            store_array(out, code + "_T", T, shape)
            store_array(out, code + "_Trace", Trace, shape)
            guard.check("text document done")
    return out


def get_vector_keys(mode):
    if mode == "smol":
        return ["m0", "m1", "m16", "m32", "l0", "l1", "l16", "l32"]
    return ["m0", "m1", "m12", "m24", "l0", "l1", "l12", "l24"]


def build_vector_mode(docs, guard, text_path, vectors_path, vector_keys):
    out = {}
    total_entries = sum(24 + len(doc["f"]) for doc in docs)

    with np.load(text_path, allow_pickle=False) as zt:
        for doc in docs:
            code = doc["code"]
            n_f = len(doc["f"])
            shape = (24, n_f)
            t_key = code + "_T"
            if t_key not in zt.files:
                raise ValueError(f"{text_path} missing key {t_key}")
            T = _as_float64_matrix(zt[t_key], f"{text_path}:{t_key}")
            if T.shape != shape:
                raise ValueError(
                    f"{text_path}:{t_key} shape {T.shape} "
                    f"does not match {shape}"
                )
            T = T.copy()
            doc["T"] = T
            store_array(out, t_key, T, shape)
    guard.check("loaded T matrices")

    with np.load(vectors_path, allow_pickle=False) as zv:
        for vkey in vector_keys:
            guard.check(f"vector key {vkey} start")
            if vkey not in zv.files:
                raise ValueError(f"{vectors_path} missing key {vkey}")
            raw_mat = np.asarray(zv[vkey])
            if raw_mat.dtype.kind not in ("i", "u", "f"):
                raise ValueError(
                    f"{vectors_path}:{vkey} must be a real numeric array"
                )
            if raw_mat.ndim != 2:
                raise ValueError(
                    f"{vectors_path}:{vkey} must be 2-D, "
                    f"got shape {raw_mat.shape}"
                )
            if raw_mat.shape[0] != total_entries:
                raise ValueError(
                    f"{vectors_path}:{vkey} has {raw_mat.shape[0]} rows, "
                    f"expected {total_entries}"
                )

            offset = 0
            for doc in docs:
                code = doc["code"]
                n_f = len(doc["f"])
                shape = (24, n_f)
                X = _as_float64_matrix(
                    raw_mat[offset : offset + 24 + n_f],
                    f"{vectors_path}:{vkey}:{code}",
                )
                offset += 24 + n_f
                P = X[:24]
                F = X[24:]

                raw = cosine_matrix(P, F)
                Pc = center_group(P)
                Fc = center_group(F)
                cen = cosine_matrix(Pc, Fc)

                store_array(out, f"{code}_{vkey}raw", raw, shape)
                store_array(out, f"{code}_{vkey}c", cen, shape)
                Tnew = doc["T"] + rank_matrix(cen)
                store_array(out, f"{code}_T{vkey}", Tnew, shape)

                del X, P, F, raw, Pc, Fc, cen, Tnew
                guard.check("vector document done")

            if offset != total_entries:
                raise RuntimeError("internal row offset mismatch")
            del raw_mat
            guard.check(f"vector key {vkey} done")

    return out, total_entries


def _temp_path(base_dir, prefix):
    fd, name = tempfile.mkstemp(
        prefix=prefix, suffix=".tmp", dir=str(base_dir)
    )
    os.close(fd)
    return Path(name)


def _make_backup(base_dir, target):
    bak = _temp_path(base_dir, f".{target.name}.bak.")
    try:
        bak.unlink()
    except OSError:
        pass
    try:
        os.link(str(target), str(bak))
    except OSError:
        try:
            shutil.copyfile(str(target), str(bak))
        except BaseException:
            try:
                if bak.exists():
                    bak.unlink()
            except OSError:
                pass
            raise
    return bak


def write_outputs(base_dir, mode, arrays, input_hashes, total_entries, guard):
    npz_name = mode + ".npz"
    json_name = mode + ".json"
    npz_path = base_dir / npz_name
    json_path = base_dir / json_name

    temp_paths = []
    backup_paths = {}
    installed = []

    try:
        validate_output_arrays(arrays)

        tmp_npz = _temp_path(base_dir, f".{npz_name}.")
        temp_paths.append(tmp_npz)
        with open(tmp_npz, "wb") as fh:
            np.savez(fh, **arrays)
            fh.flush()
            os.fsync(fh.fileno())

        guard.check("after writing temporary npz")
        npz_hash = sha256_file(tmp_npz)
        guard.check("before metadata")

        meta = {
            "input_sha256": dict(input_hashes),
            "output_sha256": {npz_name: npz_hash},
            "total_entries": int(total_entries),
            "seconds": float(time.perf_counter() - PROGRAM_START),
            "peak_mib": float(guard.peak_mib),
            "min_free_mib": float(guard.min_free_mib),
        }

        tmp_json = _temp_path(base_dir, f".{json_name}.")
        temp_paths.append(tmp_json)
        with open(tmp_json, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(meta, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())

        guard.check("before commit")

        for target in (npz_path, json_path):
            if target.exists():
                backup_paths[target] = _make_backup(base_dir, target)
            else:
                backup_paths[target] = None

        guard.check("after backups")

        os.replace(str(tmp_npz), str(npz_path))
        installed.append(npz_path)
        temp_paths.remove(tmp_npz)

        os.replace(str(tmp_json), str(json_path))
        installed.append(json_path)
        temp_paths.remove(tmp_json)

        for bak in backup_paths.values():
            if bak is not None:
                try:
                    bak.unlink()
                except OSError:
                    pass
        backup_paths.clear()
        return meta

    except BaseException:
        for target in reversed(installed):
            bak = backup_paths.get(target)
            if bak is not None:
                try:
                    if bak.exists():
                        os.replace(str(bak), str(target))
                except OSError:
                    pass
            else:
                try:
                    if target.exists():
                        target.unlink()
                except OSError:
                    pass

        for target, bak in backup_paths.items():
            if target in installed:
                continue
            if bak is not None:
                try:
                    if bak.exists():
                        bak.unlink()
                except OSError:
                    pass
        raise

    finally:
        for path in temp_paths:
            try:
                if path.exists():
                    path.unlink()
            except OSError:
                pass


def main():
    if len(sys.argv) != 2:
        raise ValueError(
            "usage: python -B -X utf8 retrieval.py "
            "<text|qwen|dec|bloom|smol>"
        )
    mode = sys.argv[1]
    if mode not in ALLOWED_MODES:
        raise ValueError(f"unsupported mode: {mode}")

    guard = ResourceGuard()
    base_dir = Path.cwd()

    pack_path = base_dir / "pack.json"
    input_hashes = {"pack.json": sha256_file(pack_path)}
    docs = load_pack(pack_path)
    guard.check("loaded pack.json")

    total_entries = sum(24 + len(doc["f"]) for doc in docs)

    if mode == "text":
        mini_path = base_dir / "mini.npz"
        input_hashes["mini.npz"] = sha256_file(mini_path)
        guard.check("hashed inputs")
        arrays = build_text_mode(docs, guard, mini_path)
    else:
        text_path = base_dir / "text.npz"
        vectors_path = base_dir / "vectors.npz"
        input_hashes["text.npz"] = sha256_file(text_path)
        input_hashes["vectors.npz"] = sha256_file(vectors_path)
        guard.check("hashed inputs")
        vector_keys = get_vector_keys(mode)
        arrays, total_entries_check = build_vector_mode(
            docs, guard, text_path, vectors_path, vector_keys
        )
        if total_entries_check != total_entries:
            raise RuntimeError("total entry count mismatch")

    guard.check("before writing outputs")
    meta = write_outputs(
        base_dir, mode, arrays, input_hashes, total_entries, guard
    )

    try:
        print(
            f"{mode}: total_entries={meta['total_entries']} "
            f"seconds={meta['seconds']:.3f} "
            f"peak_mib={meta['peak_mib']:.3f} "
            f"min_free_mib={meta['min_free_mib']:.3f}"
        )
    except OSError:
        pass


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
