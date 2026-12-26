import os

for _name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
    "OMP_THREAD_LIMIT",
):
    os.environ[_name] = "1"

import ast
import json
import struct
import sys
import zipfile

import numpy as np
import psutil

MODELS = ("dec", "qwen", "bloom", "smol")
BATCHES = ("000", "019")
LAYER_KEYS = {
    "dec": ("0", "1", "12", "24"),
    "qwen": ("0", "1", "12", "24"),
    "bloom": ("0", "1", "12", "24"),
    "smol": ("0", "1", "16", "32"),
}
MIN_AVAILABLE = 1700 * 1024 * 1024
MAX_WORKING_SET = 320 * 1024 * 1024
_PROCESS = psutil.Process()


def check_limits():
    if psutil.virtual_memory().available < MIN_AVAILABLE:
        raise MemoryError("available memory is below 1700 MiB")
    if _PROCESS.memory_info().rss > MAX_WORKING_SET:
        raise MemoryError("working set exceeds 320 MiB")


def read_exact(fp, size):
    if size == 0:
        return b""
    parts = []
    remaining = size
    while remaining > 0:
        chunk = fp.read(remaining)
        if not chunk:
            raise EOFError("unexpected end of npy data")
        parts.append(chunk)
        remaining -= len(chunk)
    if len(parts) == 1:
        return parts[0]
    return b"".join(parts)


def discard(fp, size):
    remaining = size
    while remaining > 0:
        chunk = fp.read(min(remaining, 1 << 20))
        if not chunk:
            raise EOFError("unexpected end of npy data")
        remaining -= len(chunk)


def read_npy_header(fp):
    magic = read_exact(fp, 6)
    if magic != b"\x93NUMPY":
        raise ValueError("invalid npy magic")
    version = read_exact(fp, 2)
    major = version[0]
    if major == 1:
        header_len = struct.unpack("<H", read_exact(fp, 2))[0]
    elif major in (2, 3):
        header_len = struct.unpack("<I", read_exact(fp, 4))[0]
    else:
        raise ValueError("unsupported npy version")
    header = read_exact(fp, header_len)
    meta = ast.literal_eval(header.decode("latin1"))
    return tuple(meta["shape"]), bool(meta["fortran_order"]), np.dtype(meta["descr"])


def read_rows(npz_path, layer, row_indices):
    indices = sorted({int(i) for i in row_indices})
    if not indices:
        raise ValueError("no rows requested")
    with zipfile.ZipFile(npz_path, "r") as zf:
        with zf.open(layer + ".npy", "r") as fp:
            shape, fortran_order, dtype = read_npy_header(fp)
            if len(shape) != 2:
                raise ValueError("layer matrix is not two-dimensional")
            nrows, ncols = shape
            for idx in indices:
                if idx < 0 or idx >= nrows:
                    raise IndexError("row index out of range")
            itemsize = dtype.itemsize
            out = {}
            if not fortran_order:
                row_bytes = ncols * itemsize
                current = 0
                for target in indices:
                    discard(fp, (target - current) * row_bytes)
                    buf = read_exact(fp, row_bytes)
                    row = np.frombuffer(buf, dtype=dtype, count=ncols)
                    out[target] = row.astype(np.float64)
                    current = target + 1
            else:
                for idx in indices:
                    out[idx] = np.empty(ncols, dtype=np.float64)
                for col in range(ncols):
                    current = 0
                    for target in indices:
                        discard(fp, (target - current) * itemsize)
                        buf = read_exact(fp, itemsize)
                        value = np.frombuffer(buf, dtype=dtype, count=1)[0]
                        out[target][col] = float(value)
                        current = target + 1
                    discard(fp, (nrows - current) * itemsize)
            return out


def normalize_group(mat):
    if np.all(mat == mat[0]):
        return np.zeros_like(mat, dtype=np.float64)
    centered = mat - mat.mean(axis=0)
    squared = np.einsum("ij,ij->i", centered, centered, optimize=False)
    norms = np.sqrt(squared)
    out = np.zeros_like(centered, dtype=np.float64)
    mask = norms > 0.0
    if np.any(mask):
        out[mask] = centered[mask] / norms[mask, None]
    return out


def main():
    check_limits()
    result = {}
    for model in MODELS:
        layers = LAYER_KEYS[model]
        model_out = {}
        for j, batch in enumerate(BATCHES):
            check_limits()
            json_path = os.path.join(model, batch + ".json")
            npz_path = os.path.join(model, batch + ".npz")
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            refs = data["refs"]
            ids = data["ids"]
            if len(refs) != 81:
                raise ValueError("refs length is not 81")
            original_indices = [int(refs[i][-1]) - 1 for i in range(9)]
            query_indices = {}
            for w in (0, 1):
                for a in (0, 2):
                    qs = []
                    for q in range(9):
                        ref_index = 9 + 36 * w + 4 * q + a
                        qs.append(int(refs[ref_index][-1]) - 1)
                    query_indices[(w, a)] = qs
            original_tokens = [int(ids[idx]) for idx in original_indices]
            query_tokens = {
                key: [int(ids[idx]) for idx in value]
                for key, value in query_indices.items()
            }
            del data, refs, ids
            j_out = {}
            for w in (0, 1):
                w_out = {}
                for a in (0, 2):
                    w_out[str(a)] = {
                        "tokens": original_tokens + query_tokens[(w, a)]
                    }
                j_out[str(w)] = w_out
            all_indices = list(original_indices)
            for value in query_indices.values():
                all_indices.extend(value)
            for layer in layers:
                check_limits()
                rows = read_rows(npz_path, layer, all_indices)
                original_mat = np.stack(
                    [rows[idx] for idx in original_indices], axis=0
                ).astype(np.float64, copy=False)
                original_norm = normalize_group(original_mat)
                for w in (0, 1):
                    for a in (0, 2):
                        query_mat = np.stack(
                            [rows[idx] for idx in query_indices[(w, a)]], axis=0
                        ).astype(np.float64, copy=False)
                        query_norm = normalize_group(query_mat)
                        mat = np.einsum(
                            "id,jd->ij", query_norm, original_norm, optimize=False
                        )
                        if not np.isfinite(mat).all():
                            raise ValueError("non-finite matrix value")
                        j_out[str(w)][str(a)][layer] = mat.tolist()
                del rows, original_mat, original_norm
            model_out[str(j)] = j_out
            del original_indices, query_indices, original_tokens, query_tokens, all_indices
        result[model] = model_out
    check_limits()
    text = json.dumps(
        result, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    with open("result.json", "x", encoding="utf-8") as f:
        f.write(text)
    print("result.json")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
