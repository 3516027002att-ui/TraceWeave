#!/usr/bin/env python3
"""Streaming reference-distance computation for local packed fixtures."""

import os

# Must be set before importing numpy / tokenizers.
for _thread_env in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
    "RAYON_NUM_THREADS",
):
    os.environ[_thread_env] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import json
import re
import struct
import time
import zipfile
from bisect import bisect_left, bisect_right
from pathlib import Path

START_MONO = time.monotonic()
START_WALL = time.time()

import numpy as np
import psutil
from tokenizers import Tokenizer

DIM = 1024
FLOAT32_BYTES = 4
ROW_BYTES = DIM * FLOAT32_BYTES
CHUNK_TOKENS = 256
MAX_SECONDS = 1500.0
WORKING_SET_LIMIT_MIB = 550.0
AVAILABLE_STOP_MIB = 2700.0
MIB = 1024.0 * 1024.0
LAYERS = (0, 12)
OUTPUTS = ("distance.npz", "weights.json", "stats.json")

PROCESS = psutil.Process()
CPU_AFFINITY = None
try:
    _affinity = PROCESS.cpu_affinity()
    if _affinity:
        PROCESS.cpu_affinity([_affinity[0]])
        CPU_AFFINITY = PROCESS.cpu_affinity()
except (AttributeError, OSError, ValueError, NotImplementedError, psutil.AccessDenied):
    try:
        CPU_AFFINITY = PROCESS.cpu_affinity()
    except (AttributeError, OSError, NotImplementedError):
        CPU_AFFINITY = None

_INITIAL_AVAILABLE_MIB = None
_MIN_AVAILABLE_MIB = float("inf")
_MAX_WORKING_SET_MIB = 0.0


def snapshot_resources():
    mem = PROCESS.memory_info()
    wset_bytes = getattr(mem, "wset", None)
    rss_bytes = getattr(mem, "rss", None)
    if wset_bytes is None:
        wset_bytes = rss_bytes
    peak_bytes = getattr(mem, "peak_wset", None)
    if peak_bytes is None:
        peak_bytes = wset_bytes
    if rss_bytes is not None and peak_bytes < rss_bytes:
        peak_bytes = rss_bytes
    wset_mib = float(wset_bytes) / MIB
    peak_mib = float(peak_bytes) / MIB
    avail_mib = float(psutil.virtual_memory().available) / MIB
    return wset_mib, peak_mib, avail_mib


def check_limits(stage):
    global _INITIAL_AVAILABLE_MIB, _MIN_AVAILABLE_MIB, _MAX_WORKING_SET_MIB
    elapsed = time.monotonic() - START_MONO
    if elapsed > MAX_SECONDS:
        raise RuntimeError(
            "time limit exceeded at %s: %.3f seconds" % (stage, elapsed)
        )
    wset_mib, peak_mib, avail_mib = snapshot_resources()
    observed_ws = max(wset_mib, peak_mib)
    if observed_ws > _MAX_WORKING_SET_MIB:
        _MAX_WORKING_SET_MIB = observed_ws
    if observed_ws >= WORKING_SET_LIMIT_MIB:
        raise RuntimeError(
            "working-set limit exceeded at %s: %.3f MiB"
            % (stage, observed_ws)
        )
    if _INITIAL_AVAILABLE_MIB is None:
        _INITIAL_AVAILABLE_MIB = avail_mib
    if avail_mib < _MIN_AVAILABLE_MIB:
        _MIN_AVAILABLE_MIB = avail_mib
    if avail_mib < AVAILABLE_STOP_MIB:
        raise RuntimeError(
            "available physical memory below stop limit at %s: %.3f MiB"
            % (stage, avail_mib)
        )


def load_json(path):
    return json.loads(Path(path).read_bytes())


def parse_tap(tap):
    if isinstance(tap, dict):
        if "offsets" not in tap:
            raise ValueError("tap.json missing offsets")
        raw_offsets = tap["offsets"]
        if "dim" in tap and int(tap["dim"]) != DIM:
            raise ValueError("tap.json dim is not 1024")
        if "dtype" in tap:
            dtype_text = str(tap["dtype"]).strip().lower()
            if dtype_text not in ("float32", "<f4", "f4"):
                raise ValueError("tap.json dtype is not float32")
    else:
        raw_offsets = tap
    if not isinstance(raw_offsets, list) or not raw_offsets:
        raise ValueError("tap.json offsets must be a nonempty array")
    offsets = []
    for value in raw_offsets:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("tap.json offsets must contain integers")
        if value < 0:
            raise ValueError("negative tap.json offset")
        offsets.append(value)
    if offsets[0] != 0:
        raise ValueError("tap.json offsets must start at zero")
    for left, right in zip(offsets, offsets[1:]):
        if right < left:
            raise ValueError("tap.json offsets must be nondecreasing")
    return offsets


def parse_pack(pack):
    if not isinstance(pack, dict):
        raise ValueError("pack.json top level must be an object")
    total_sequences = 0
    for key, doc in pack.items():
        if not isinstance(key, str) or not isinstance(doc, dict):
            raise ValueError("invalid article entry in pack.json")
        p_list = doc.get("p")
        f_list = doc.get("f")
        if not isinstance(p_list, list) or not isinstance(f_list, list):
            raise ValueError("article %r must have p and f arrays" % (key,))
        for item in p_list:
            if not isinstance(item, str):
                raise ValueError("body text must be a string")
        for item in f_list:
            if not isinstance(item, str):
                raise ValueError("explanation text must be a string")
        total_sequences += len(p_list) + len(f_list)
    return total_sequences


def read_vectors(fh, abs_start_token, count, stage):
    if count <= 0:
        return np.empty((0, DIM), dtype=np.float64)
    fh.seek(int(abs_start_token) * ROW_BYTES)
    wanted = int(count) * ROW_BYTES
    data = fh.read(wanted)
    if len(data) != wanted:
        raise ValueError(
            "short binary read at %s: got %d bytes, wanted %d"
            % (stage, len(data), wanted)
        )
    arr = np.frombuffer(data, dtype=np.dtype("<f4"))
    if arr.size != count * DIM:
        raise ValueError("binary vector shape mismatch at %s" % (stage,))
    return arr.reshape((count, DIM)).astype(np.float64)


def build_body_rows(text, enc):
    n_tokens = len(enc.ids)
    offsets = enc.offsets
    if len(offsets) != n_tokens:
        raise ValueError("token offset count mismatch")
    text_len = len(text)
    for start, end in offsets:
        if not (0 <= start <= end <= text_len):
            raise ValueError("token offset out of range")

    spans = list(re.finditer(r"\S+", text))
    marks = [m for m in spans if m.group(0) == "[REF]"]
    if len(marks) != text.count("[REF]"):
        raise ValueError("[REF] must be a standalone whitespace token")
    rest = [m for m in spans if m.group(0) != "[REF]"]

    mark_ends = [m.end() for m in marks]
    rest_starts = [m.start() for m in rest]
    rest_ends = [m.end() for m in rest]
    unit_tokens = [[] for _ in rest]

    # Map usable tokens (not intersecting any marker) to intersecting
    # non-whitespace non-marker units using native token offsets.
    for token_idx, (start, end) in enumerate(offsets):
        mark_idx = bisect_right(mark_ends, start)
        if mark_idx < len(marks) and marks[mark_idx].start() < end:
            continue
        unit_idx = bisect_right(rest_ends, start)
        while unit_idx < len(rest) and rest_starts[unit_idx] < end:
            unit_tokens[unit_idx].append(token_idx)
            unit_idx += 1

    rows = []
    for mark in marks:
        left_n = bisect_right(rest_ends, mark.start())
        left_lo = max(0, left_n - 24)
        right_i = bisect_left(rest_starts, mark.end())
        right_hi = min(len(rest), right_i + 24)

        selected = []
        for ui in range(left_lo, left_n):
            selected.append((ui, left_n - 1 - ui))
        for ui in range(right_i, right_hi):
            selected.append((ui, ui - right_i))

        if not selected:
            rows.append({"u": [], "w": []})
            continue

        raw_u = {}
        raw_w = {}
        total_u = 0.0
        total_w = 0.0
        for ui, dist in selected:
            toks = unit_tokens[ui]
            if not toks:
                raise ValueError("uncovered non-marker unit")
            unit_u = 1.0
            unit_w = 1.0 / (1.0 + float(dist))
            total_u += unit_u
            total_w += unit_w
            share_u = unit_u / float(len(toks))
            share_w = unit_w / float(len(toks))
            for token_idx in toks:
                raw_u[token_idx] = raw_u.get(token_idx, 0.0) + share_u
                raw_w[token_idx] = raw_w.get(token_idx, 0.0) + share_w

        if total_u <= 0.0 or total_w <= 0.0:
            raise ValueError("nonpositive total unit weight")

        u_list = []
        for token_idx in sorted(raw_u):
            weight = raw_u[token_idx] / total_u
            if weight != 0.0:
                u_list.append([int(token_idx), float(weight)])
        w_list = []
        for token_idx in sorted(raw_w):
            weight = raw_w[token_idx] / total_w
            if weight != 0.0:
                w_list.append([int(token_idx), float(weight)])
        rows.append({"u": u_list, "w": w_list})

    return rows


def precompute_articles(pack, tap_offsets, tokenizer):
    expected_sequences = len(tap_offsets) - 1
    seq_index = 0
    articles = []

    for article_key, doc in pack.items():
        body_segments = []
        explanation_segments = []
        body_tokens = 0

        for p_index, text in enumerate(doc["p"]):
            enc = tokenizer.encode(text, add_special_tokens=False)
            if tokenizer.decode(enc.ids, skip_special_tokens=False) != text:
                raise ValueError(
                    "decode mismatch for %r p[%d]" % (article_key, p_index)
                )
            n_tokens = len(enc.ids)
            if seq_index >= expected_sequences:
                raise ValueError("more text sequences than tap offsets")
            expected_n = tap_offsets[seq_index + 1] - tap_offsets[seq_index]
            if n_tokens != expected_n:
                raise ValueError(
                    "token count mismatch for %r p[%d]: %d != %d"
                    % (article_key, p_index, n_tokens, expected_n)
                )
            rows = build_body_rows(text, enc)
            body_segments.append(
                {
                    "seq_index": seq_index,
                    "n": int(n_tokens),
                    "rows": rows,
                    "markers": len(rows),
                }
            )
            body_tokens += n_tokens
            seq_index += 1
            check_limits("precompute %s p[%d]" % (article_key, p_index))

        for f_index, text in enumerate(doc["f"]):
            enc = tokenizer.encode(text, add_special_tokens=False)
            if tokenizer.decode(enc.ids, skip_special_tokens=False) != text:
                raise ValueError(
                    "decode mismatch for %r f[%d]" % (article_key, f_index)
                )
            n_tokens = len(enc.ids)
            if seq_index >= expected_sequences:
                raise ValueError("more text sequences than tap offsets")
            expected_n = tap_offsets[seq_index + 1] - tap_offsets[seq_index]
            if n_tokens != expected_n:
                raise ValueError(
                    "token count mismatch for %r f[%d]: %d != %d"
                    % (article_key, f_index, n_tokens, expected_n)
                )
            explanation_segments.append(
                {"seq_index": seq_index, "n": int(n_tokens)}
            )
            seq_index += 1
            check_limits("precompute %s f[%d]" % (article_key, f_index))

        articles.append(
            {
                "key": article_key,
                "body_segments": body_segments,
                "explanation_segments": explanation_segments, "texts": doc["f"],
                "body_total_tokens": int(body_tokens),
                "total_markers": int(
                    sum(seg["markers"] for seg in body_segments)
                ),
                "explanations": int(len(explanation_segments)),
            }
        )

    if seq_index != expected_sequences:
        raise ValueError("fewer text sequences than tap offsets")
    return articles


def write_npy_header(fh, shape):
    shape_tuple = (int(shape[0]), int(shape[1]))
    header_text = (
        "{'descr': '<f8', 'fortran_order': False, 'shape': %r, }"
        % (shape_tuple,)
    )
    header_bytes = header_text.encode("latin1")
    base_len = len(header_bytes) + 1
    prefix_len = 10
    pad = (64 - ((prefix_len + base_len) % 64)) % 64
    padded = header_bytes + (b" " * pad) + b"\n"
    header_len = len(padded)
    if header_len <= 0xFFFF:
        fh.write(b"\x93NUMPY" + b"\x01\x00" + struct.pack("<H", header_len) + padded)
    else:
        prefix_len = 12
        pad = (64 - ((prefix_len + base_len) % 64)) % 64
        padded = header_bytes + (b" " * pad) + b"\n"
        header_len = len(padded)
        if header_len > 0xFFFFFFFF:
            raise ValueError("NPY header too large")
        fh.write(b"\x93NUMPY" + b"\x02\x00" + struct.pack("<I", header_len) + padded)


def write_npy_array(zf, base_name, array):
    arr = np.ascontiguousarray(array, dtype=np.dtype("<f8"))
    if arr.ndim != 2:
        raise ValueError("expected a two-dimensional output array")
    entry_name = base_name if base_name.endswith(".npy") else base_name + ".npy"
    with zf.open(entry_name, "w", force_zip64=True) as fh:
        write_npy_header(fh, arr.shape)
        if arr.size:
            fh.write(arr.tobytes(order="C"))


def write_json_exclusive(path, obj):
    with open(path, "x", encoding="utf-8", newline="\n") as fh:
        json.dump(
            obj,
            fh,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        )
        fh.write("\n")


def process_article_layer(zf, bin_fh, layer, article, tap_offsets):
    key = article["key"]
    explanation_segments = article["explanation_segments"]
    n_explanations = len(explanation_segments)

    # Explanation vectors for this layer.
    explanation_means = np.zeros((n_explanations, DIM), dtype=np.float64)
    for f_index, seg in enumerate(explanation_segments):
        abs_start = tap_offsets[seg["seq_index"]]
        n_tokens = seg["n"]
        if n_tokens > 0:
            accumulated = np.zeros(DIM, dtype=np.float64)
            for c0 in range(0, n_tokens, CHUNK_TOKENS):
                c1 = min(n_tokens, c0 + CHUNK_TOKENS)
                stage = "%s L%d f[%d] chunk %d" % (key, layer, f_index, c0)
                vectors = read_vectors(bin_fh, abs_start + c0, c1 - c0, stage)
                accumulated += vectors.sum(axis=0, dtype=np.float64)
                del vectors
                check_limits(stage)
            explanation_means[f_index] = accumulated / float(n_tokens)
        check_limits("%s L%d f[%d]" % (key, layer, f_index))

    if n_explanations > 0:
        groups = {}
        for c, t in enumerate(article["texts"]):
            groups.setdefault(t, []).append(c)
        for cols in groups.values():
            if len(cols) > 1:
                explanation_means[cols] = explanation_means[cols].mean(axis=0)
        overall_mean = explanation_means.mean(axis=0, dtype=np.float64)
        exp_vectors = explanation_means - overall_mean
        norms = np.sqrt(np.sum(exp_vectors * exp_vectors, axis=1, dtype=np.float64))
        for j in range(n_explanations):
            norm = float(norms[j])
            if norm > 0.0:
                exp_vectors[j] /= norm
            else:
                exp_vectors[j] = 0.0
        del explanation_means
        exp_vectors = np.ascontiguousarray(exp_vectors, dtype=np.float64)
        exp_vectors_t = np.ascontiguousarray(exp_vectors.T, dtype=np.float64)
    else:
        exp_vectors = np.zeros((0, DIM), dtype=np.float64)
        exp_vectors_t = np.zeros((DIM, 0), dtype=np.float64)

    total_markers = article["total_markers"]
    total_body_tokens = article["body_total_tokens"]
    direct_u = np.zeros((total_markers, DIM), dtype=np.float64)
    direct_w = np.zeros((total_markers, DIM), dtype=np.float64)
    via_h_u = np.zeros((total_markers, n_explanations), dtype=np.float64)
    via_h_w = np.zeros((total_markers, n_explanations), dtype=np.float64)

    marker_base = 0
    written_rows = 0
    h_entry = "%s_H_%s.npy" % (key, layer)
    with zf.open(h_entry, "w", force_zip64=True) as h_fh:
        write_npy_header(h_fh, (total_body_tokens, n_explanations))
        for seg_index, seg in enumerate(article["body_segments"]):
            n_tokens = seg["n"]
            rows = seg["rows"]
            abs_start = tap_offsets[seg["seq_index"]]
            num_chunks = (n_tokens + CHUNK_TOKENS - 1) // CHUNK_TOKENS
            events_u = [[] for _ in range(num_chunks)]
            events_w = [[] for _ in range(num_chunks)]

            for row_index, row in enumerate(rows):
                global_marker = marker_base + row_index
                for token_idx, weight in row["u"]:
                    if token_idx < 0 or token_idx >= n_tokens:
                        raise ValueError("u weight token index out of range")
                    chunk_idx = token_idx // CHUNK_TOKENS
                    local_idx = token_idx - chunk_idx * CHUNK_TOKENS
                    events_u[chunk_idx].append(
                        (global_marker, local_idx, float(weight))
                    )
                for token_idx, weight in row["w"]:
                    if token_idx < 0 or token_idx >= n_tokens:
                        raise ValueError("w weight token index out of range")
                    chunk_idx = token_idx // CHUNK_TOKENS
                    local_idx = token_idx - chunk_idx * CHUNK_TOKENS
                    events_w[chunk_idx].append(
                        (global_marker, local_idx, float(weight))
                    )

            for chunk_idx in range(num_chunks):
                c0 = chunk_idx * CHUNK_TOKENS
                c1 = min(n_tokens, c0 + CHUNK_TOKENS)
                count = c1 - c0
                stage = "%s L%d p[%d] chunk %d" % (
                    key,
                    layer,
                    seg_index,
                    c0,
                )
                vectors = read_vectors(bin_fh, abs_start + c0, count, stage)
                if n_explanations > 0:
                    h_chunk = vectors @ exp_vectors_t
                else:
                    h_chunk = np.zeros((count, 0), dtype=np.float64)
                if h_chunk.shape != (count, n_explanations):
                    raise ValueError("H chunk shape mismatch")
                h_bytes = np.ascontiguousarray(
                    h_chunk, dtype=np.dtype("<f8")
                ).tobytes(order="C")
                if h_bytes:
                    h_fh.write(h_bytes)
                written_rows += count

                for global_marker, local_idx, weight in events_u[chunk_idx]:
                    direct_u[global_marker] += weight * vectors[local_idx]
                    if n_explanations > 0:
                        via_h_u[global_marker] += weight * h_chunk[local_idx]
                for global_marker, local_idx, weight in events_w[chunk_idx]:
                    direct_w[global_marker] += weight * vectors[local_idx]
                    if n_explanations > 0:
                        via_h_w[global_marker] += weight * h_chunk[local_idx]

                del vectors, h_chunk
                check_limits(stage)

            marker_base += len(rows)
            check_limits("%s L%d p[%d] segment" % (key, layer, seg_index))

    if written_rows != total_body_tokens:
        raise ValueError("body token count written mismatch")
    if marker_base != total_markers:
        raise ValueError("marker count mismatch")

    if n_explanations > 0:
        u_output = direct_u @ exp_vectors_t
        w_output = direct_w @ exp_vectors_t
    else:
        u_output = np.zeros((total_markers, 0), dtype=np.float64)
        w_output = np.zeros((total_markers, 0), dtype=np.float64)

    if u_output.size:
        u_error = float(np.max(np.abs(u_output - via_h_u)))
        if not (u_error < 1e-8):
            raise RuntimeError(
                "H kernel error for %s L%d u is %.12g" % (key, layer, u_error)
            )
    if w_output.size:
        w_error = float(np.max(np.abs(w_output - via_h_w)))
        if not (w_error < 1e-8):
            raise RuntimeError(
                "H kernel error for %s L%d w is %.12g" % (key, layer, w_error)
            )

    write_npy_array(zf, "%s_u_%s" % (key, layer), u_output)
    write_npy_array(zf, "%s_w_%s" % (key, layer), w_output)


def make_weights_json(articles):
    result = {}
    for article in articles:
        result[article["key"]] = [
            {"n": int(seg["n"]), "rows": seg["rows"]}
            for seg in article["body_segments"]
        ]
    return result


def make_stats(articles, tap_offsets, layer_timings):
    total_body_tokens = 0
    total_explanation_tokens = 0
    total_markers = 0
    total_explanations = 0
    article_stats = {}

    for article in articles:
        body_segments = article["body_segments"]
        exp_segments = article["explanation_segments"]
        segments = []
        article_body_tokens = 0
        article_exp_tokens = 0
        article_markers = 0

        for index, seg in enumerate(body_segments):
            markers = int(seg["markers"])
            article_body_tokens += seg["n"]
            article_markers += markers
            segments.append(
                {
                    "kind": "p",
                    "index": index,
                    "tokens": int(seg["n"]),
                    "markers": markers,
                }
            )
        for index, seg in enumerate(exp_segments):
            article_exp_tokens += seg["n"]
            segments.append(
                {
                    "kind": "f",
                    "index": index,
                    "tokens": int(seg["n"]),
                    "markers": 0,
                }
            )

        total_body_tokens += article_body_tokens
        total_explanation_tokens += article_exp_tokens
        total_markers += article_markers
        total_explanations += len(exp_segments)

        article_stats[article["key"]] = {
            "segments": segments,
            "body_segments": len(body_segments),
            "explanation_segments": len(exp_segments),
            "body_tokens": int(article_body_tokens),
            "explanation_tokens": int(article_exp_tokens),
            "total_tokens": int(article_body_tokens + article_exp_tokens),
            "markers": int(article_markers),
            "explanations": int(len(exp_segments)),
        }

    wset_final, peak_final, avail_final = snapshot_resources()
    max_wset = max(_MAX_WORKING_SET_MIB, wset_final, peak_final)
    elapsed = time.monotonic() - START_MONO
    return {
        "started_at_unix": float(START_WALL),
        "finished_at_unix": float(time.time()),
        "elapsed_seconds": float(elapsed),
        "limits": {
            "max_seconds": MAX_SECONDS,
            "working_set_limit_mib": WORKING_SET_LIMIT_MIB,
            "available_stop_mib": AVAILABLE_STOP_MIB,
            "threads": 1,
            "dim": DIM,
            "dtype": "float32",
            "chunk_tokens": CHUNK_TOKENS,
            "layers": list(LAYERS),
        },
        "resources": {
            "working_set_mib_end": float(wset_final),
            "peak_working_set_mib": float(max_wset),
            "process_peak_wset_mib": float(peak_final),
            "available_physical_mib_start": float(_INITIAL_AVAILABLE_MIB),
            "available_physical_mib_min": float(_MIN_AVAILABLE_MIB),
            "available_physical_mib_end": float(avail_final),
            "cpu_affinity": CPU_AFFINITY,
        },
        "layer_timings_seconds": layer_timings,
        "counts": {
            "articles": len(articles),
            "sequences": len(tap_offsets) - 1,
            "total_tokens": int(tap_offsets[-1]),
            "body_tokens": int(total_body_tokens),
            "explanation_tokens": int(total_explanation_tokens),
            "markers": int(total_markers),
            "explanations": int(total_explanations),
        },
        "articles": article_stats,
    }


def main():
    for output_name in OUTPUTS:
        if os.path.exists(output_name):
            raise FileExistsError("%s already exists" % output_name)

    check_limits("start")

    tap = load_json("tap.json")
    tap_offsets = parse_tap(tap)
    pack = load_json("pack.json")
    expected_sequences = parse_pack(pack)
    if len(tap_offsets) != expected_sequences + 1:
        raise ValueError("tap offset count does not match pack sequences")

    expected_bin_bytes = int(tap_offsets[-1]) * ROW_BYTES
    for layer in LAYERS:
        bin_name = "qwen-h%d.bin" % layer
        if os.path.getsize(bin_name) != expected_bin_bytes:
            raise ValueError("unexpected size for %s" % bin_name)
    check_limits("inputs validated")

    tokenizer = Tokenizer.from_file(str(Path("tokenizer.json")))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    check_limits("tokenizer loaded")

    articles = precompute_articles(pack, tap_offsets, tokenizer)
    del pack
    check_limits("precompute complete")

    weights_payload = make_weights_json(articles)
    write_json_exclusive("weights.json", weights_payload)
    del weights_payload
    check_limits("weights written")

    layer_timings = {}
    with open("distance.npz", "xb") as raw_npz:
        with zipfile.ZipFile(
            raw_npz,
            mode="w",
            compression=zipfile.ZIP_STORED,
            allowZip64=True,
        ) as zf:
            for layer in LAYERS:
                layer_start = time.monotonic()
                bin_name = "qwen-h%d.bin" % layer
                with open(bin_name, "rb") as bin_fh:
                    for article in articles:
                        process_article_layer(
                            zf,
                            bin_fh,
                            layer,
                            article,
                            tap_offsets,
                        )
                        check_limits(
                            "article %s layer %d complete"
                            % (article["key"], layer)
                        )
                layer_timings[str(layer)] = float(
                    time.monotonic() - layer_start
                )
                check_limits("layer %d complete" % layer)

    check_limits("distance output complete")
    stats_payload = make_stats(articles, tap_offsets, layer_timings)
    if time.monotonic() - START_MONO > MAX_SECONDS:
        raise RuntimeError("time limit exceeded before stats writing")
    write_json_exclusive("stats.json", stats_payload)


if __name__ == "__main__":
    main()
