#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import sys
import time

PROGRAM_START = time.perf_counter()

import json
from pathlib import Path

import slot_score as orig
import numpy as np


MIB = orig.MIB
TOLERANCE = 1e-12
WINDOW_MAP = tuple(enumerate(orig.WINDOWS))
LEXICAL_METHODS = ("Sym", "BM", "Chr", "Mini", "T")
QWEN_LABELS = ("qwen0", "qwen1", "qwen12", "qwen24")
QWEN_KEY_CANDIDATES = {
    "qwen0": ("qwen0", "m0"),
    "qwen1": ("qwen1", "m1"),
    "qwen12": ("qwen12", "m12"),
    "qwen24": ("qwen24", "m24"),
}
METHODS = LEXICAL_METHODS + tuple(
    name for label in QWEN_LABELS for name in (label, "T" + label)
)
WINDOW_METHODS = {
    "b": METHODS,
    "l": METHODS,
    "r": METHODS,
    "a": METHODS,
    "c": LEXICAL_METHODS,
    "s": METHODS,
}
INPUT_FILENAMES = (
    "local.json",
    "clause.json",
    "mini.npz",
    "clause.npz",
    "qwen-pool.npz",
)


class ResourceGuard(orig.ResourceGuard):
    MIN_FREE_BYTES = 2550.0 * MIB
    MAX_PEAK_BYTES = 600.0 * MIB
    TIME_LIMIT_SEC = 22.0 * 60.0

    def check(self, where):
        self._sample()
        elapsed = time.perf_counter() - self.start
        if elapsed > self.TIME_LIMIT_SEC:
            raise RuntimeError(
                f"time limit exceeded at {where}: "
                f"{elapsed:.3f}s > {self.TIME_LIMIT_SEC:.0f}s"
            )
        if self.min_free_bytes < self.MIN_FREE_BYTES:
            raise RuntimeError(
                f"available physical memory below 2550 MiB at {where}: "
                f"{self.min_free_bytes / MIB:.3f} MiB"
            )
        if self.peak_bytes > self.MAX_PEAK_BYTES:
            raise RuntimeError(
                f"process peak memory above 600 MiB at {where}: "
                f"{self.peak_bytes / MIB:.3f} MiB"
            )


def load_clause(path, docs):
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError("clause.json must contain a JSON object")
    codes = [doc["code"] for doc in docs]
    if list(data.keys()) != codes:
        raise ValueError("clause.json document order must match local.json")
    clauses = []
    for doc in docs:
        code = doc["code"]
        entry = data[code]
        if not isinstance(entry, dict):
            raise ValueError(f"clause.json entry {code} must be an object")
        if "p" not in entry or "f" not in entry:
            raise ValueError(f"clause.json entry {code} must contain p and f")
        p = entry["p"]
        f = entry["f"]
        if not isinstance(p, list) or not isinstance(f, list):
            raise ValueError(f"clause.json entry {code} must have list p and f")
        if any(not isinstance(text, str) for text in p):
            raise ValueError(f"clause.json entry {code} p must contain only strings")
        if any(not isinstance(text, str) for text in f):
            raise ValueError(f"clause.json entry {code} f must contain only strings")
        if len(p) != doc["s"]:
            raise ValueError(
                f"clause.json entry {code} p length must equal {doc['s']}"
            )
        if f != doc["f"]:
            raise ValueError(
                f"clause.json entry {code} f must match local.json"
            )
        p_expanded = [text for text in p for _ in range(4)]
        missing = [text == "missing" for text in p]
        clauses.append(
            {
                "code": code,
                "p": p_expanded,
                "f": f,
                "s": doc["s"],
                "m": doc["m"],
                "p_windows": [p_expanded[i::4] for i in range(4)],
                "missing": [
                    np.asarray(missing, dtype=bool) for _ in range(4)
                ],
            }
        )
    return clauses


def lexical_process(doc, raw_mini, guard, out, window_map, mini_label):
    code = doc["code"]
    s = doc["s"]
    m = doc["m"]
    shape = (s, m)
    matrix = orig.validate_matrix(
        raw_mini, f"{mini_label}:{code}_cos", expected_shape=(4 * s, m)
    )
    # Unique row keys disable row averaging; caption columns keep the original mechanism.
    matrix_h = orig.homogenize_mini(
        np.array(matrix, dtype=np.float64, copy=True),
        list(range(4 * s)),
        doc["f"],
    )
    T_by_window = {}
    for wi, v in window_map:
        guard.check(f"lexical {code} {v}")
        p_texts = doc["p_windows"][wi]
        missing = doc["missing"][wi]
        Sym, BM, Chr, _Trace = orig.retrieval.compute_lexical(
            p_texts, doc["f"]
        )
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
        rSym = orig.retrieval.rank_matrix(Sym)
        rBM = orig.retrieval.rank_matrix(BM)
        rChr = orig.retrieval.rank_matrix(Chr)
        rMini = orig.retrieval.rank_matrix(Mini)
        T = rSym + rBM + rChr + rMini
        if np.any(missing):
            T[missing, :] = 0.0
        for label, arr in (
            ("Sym", Sym),
            ("BM", BM),
            ("Chr", Chr),
            ("Mini", Mini),
            ("T", T),
        ):
            orig.store_array(out, f"{code}_{v}_{label}", arr, shape)
        T_by_window[v] = T
    return T_by_window


def process_local(base_dir, docs, guard, out):
    path = base_dir / "mini.npz"
    with np.load(path, allow_pickle=False) as zm:
        files = set(zm.files)
        for doc in docs:
            guard.check(f"mini doc start {doc['code']}")
            key = doc["code"] + "_cos"
            if key not in files:
                raise ValueError(f"{path} missing key {key}")
            raw_mini = zm[key]
            doc["T"] = lexical_process(
                doc, raw_mini, guard, out, WINDOW_MAP, path.name
            )
            del raw_mini
            guard.check(f"mini doc done {doc['code']}")


def process_qwen(base_dir, docs, guard, out):
    path = base_dir / "qwen-pool.npz"
    total_rows = sum(4 * doc["s"] + doc["m"] for doc in docs)
    with np.load(path, allow_pickle=False) as z:
        zkeys = {}
        for label in QWEN_LABELS:
            found = [
                key
                for key in QWEN_KEY_CANDIDATES[label]
                if key in z.files
            ]
            if len(found) != 1:
                raise ValueError(
                    f"{path} keys mismatch for {label}: "
                    f"expected one of {QWEN_KEY_CANDIDATES[label]}, "
                    f"got {list(z.files)}"
                )
            zkeys[label] = found[0]
        if set(z.files) != set(zkeys.values()):
            raise ValueError(
                f"{path} keys mismatch: expected {list(zkeys.values())}, "
                f"got {list(z.files)}"
            )
        expected_dim = None
        for label in QWEN_LABELS:
            zkey = zkeys[label]
            guard.check(f"load {path.name}:{zkey}")
            arr = orig.validate_matrix(
                z[zkey], f"{path.name}:{zkey}"
            )
            if arr.shape[0] != total_rows:
                raise ValueError(
                    f"{path.name}:{zkey} has {arr.shape[0]} rows, "
                    f"expected {total_rows}"
                )
            if arr.shape[1] <= 0:
                raise ValueError(f"{path.name}:{zkey} has invalid width")
            if expected_dim is None:
                expected_dim = int(arr.shape[1])
            elif arr.shape[1] != expected_dim:
                raise ValueError(
                    f"{path.name}:{zkey} width {arr.shape[1]} does not "
                    f"match {expected_dim}"
                )
            guard.check(f"loaded {path.name}:{zkey}")
            orig.process_pool_matrix(arr, docs, label, guard, out)
            del arr
            guard.check(f"done {path.name}:{zkey}")


def process_clause(base_dir, clauses, docs, guard, out):
    path = base_dir / "clause.npz"
    with np.load(path, allow_pickle=False) as zc:
        files = set(zc.files)
        for clause_doc, doc in zip(clauses, docs):
            guard.check(f"clause doc start {clause_doc['code']}")
            key = clause_doc["code"] + "_cos"
            if key not in files:
                raise ValueError(f"{path} missing key {key}")
            raw = orig.validate_matrix(
                zc[key],
                f"{path.name}:{key}",
                expected_shape=(doc["s"], doc["m"]),
            )
            expanded = np.repeat(raw, 4, axis=0)
            lexical_process(
                clause_doc,
                expanded,
                guard,
                out,
                ((0, "c"),),
                path.name,
            )
            del raw, expanded
            guard.check(f"clause doc done {clause_doc['code']}")


def add_s_window(docs, guard, out):
    for doc in docs:
        guard.check(f"average s {doc['code']}")
        code = doc["code"]
        shape = (doc["s"], doc["m"])
        for method in METHODS:
            arr = (
                out[f"{code}_l_{method}"] + out[f"{code}_r_{method}"]
            ) * 0.5
            orig.store_array(out, f"{code}_s_{method}", arr, shape)


def _groups(texts):
    groups = {}
    for idx, text in enumerate(texts):
        groups.setdefault(text, []).append(idx)
    return [idxs for idxs in groups.values() if len(idxs) > 1]


def canonicalize(out, docs, clauses):
    plans = []
    for doc, clause_doc in zip(docs, clauses):
        code = doc["code"]
        for window, methods in WINDOW_METHODS.items():
            f_texts = clause_doc["f"] if window == "c" else doc["f"]
            col_groups = _groups(f_texts)
            row_groups = (
                _groups(doc["p_windows"][3]) if window == "a" else ()
            )
            for method in methods:
                desc = f"{code}_{window}_{method}"
                plans.append(
                    (out[desc], col_groups, row_groups, desc)
                )
    for arr, col_groups, row_groups, desc in plans:
        for idxs in col_groups:
            vals = arr[:, idxs]
            if vals.size:
                spread = np.max(
                    np.max(vals, axis=1) - np.min(vals, axis=1)
                )
                if spread > TOLERANCE:
                    raise RuntimeError(
                        f"identical caption columns differ by more than "
                        f"1e-12 in {desc}: {spread}"
                    )
        for idxs in row_groups:
            vals = arr[idxs, :]
            if vals.size:
                spread = np.max(
                    np.max(vals, axis=0) - np.min(vals, axis=0)
                )
                if spread > TOLERANCE:
                    raise RuntimeError(
                        f"repeated a rows differ by more than 1e-12 "
                        f"in {desc}: {spread}"
                    )
    for arr, col_groups, row_groups, _desc in plans:
        for idxs in col_groups:
            arr[:, idxs] = arr[:, [idxs[0]]]
        for idxs in row_groups:
            arr[idxs, :] = arr[[idxs[0]], :]


def validate_outputs(out, docs):
    expected_keys = {
        f"{doc['code']}_{window}_{method}"
        for doc in docs
        for window, methods in WINDOW_METHODS.items()
        for method in methods
    }
    if set(out) != expected_keys:
        missing = sorted(expected_keys - set(out))
        extra = sorted(set(out) - expected_keys)
        raise RuntimeError(
            f"output key mismatch: missing={missing}, extra={extra}"
        )
    for doc in docs:
        shape = (doc["s"], doc["m"])
        for window, methods in WINDOW_METHODS.items():
            for method in methods:
                key = f"{doc['code']}_{window}_{method}"
                arr = out[key]
                if arr.shape != shape or arr.dtype != np.float64:
                    raise RuntimeError(f"invalid output matrix: {key}")
                if not np.all(np.isfinite(arr)):
                    raise ValueError(
                        f"output {key} contains non-finite values"
                    )


def main():
    guard = ResourceGuard()
    base_dir = Path.cwd()

    scores_path = base_dir / "scores.npz"
    stats_path = base_dir / "stats.json"
    if scores_path.exists() or stats_path.exists():
        raise FileExistsError("scores.npz or stats.json already exists")

    input_hashes = {
        name: orig.sha256_file(base_dir / name)
        for name in INPUT_FILENAMES
    }
    program_hashes = {
        "retrieval.py": orig.sha256_file(
            Path(orig.retrieval.__file__).resolve()
        ),
        "slot_score.py": orig.sha256_file(
            Path(orig.__file__).resolve()
        ),
        "score.py": orig.sha256_file(Path(__file__).resolve()),
    }
    guard.check("hashed inputs and programs")

    docs = orig.load_local(base_dir / "local.json")
    clauses = load_clause(base_dir / "clause.json", docs)
    guard.check("loaded local.json and clause.json")

    out = {}
    process_local(base_dir, docs, guard, out)
    guard.check("local lexical and mini done")
    process_qwen(base_dir, docs, guard, out)
    guard.check("qwen done")
    process_clause(base_dir, clauses, docs, guard, out)
    guard.check("clause lexical and mini done")
    add_s_window(docs, guard, out)
    guard.check("s window done")
    canonicalize(out, docs, clauses)
    guard.check("canonicalized outputs")
    validate_outputs(out, docs)
    guard.check("validated outputs")

    matrix_count = len(out)
    total_cells = int(sum(int(arr.size) for arr in out.values()))
    guard.check("before writing scores.npz")
    with scores_path.open("xb") as fh:
        np.savez(fh, **out)
    output_digest = orig.sha256_file(scores_path)
    guard.check("after writing scores.npz")

    meta = {
        "document_count": len(docs),
        "doc_count": len(docs),
        "matrix_count": int(matrix_count),
        "total_cells": total_cells,
        "peak_mib": float(guard.peak_mib),
        "min_free_mib": float(guard.min_free_mib),
        "seconds": float(time.perf_counter() - PROGRAM_START),
        "input_sha256": input_hashes,
        "program_sha256": program_hashes,
        "output_sha256": {"scores.npz": output_digest},
    }
    with stats_path.open("x", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2, ensure_ascii=False)
    return meta


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
