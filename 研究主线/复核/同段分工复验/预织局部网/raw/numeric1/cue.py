# cue.py
import json
import math
import numpy as np


def _reject_constant(value):
    raise ValueError("invalid JSON constant: " + value)


def _is_int(value):
    return type(value) is int


def _load_pair_json(path):
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f, parse_constant=_reject_constant)

    assert isinstance(obj, dict)
    for key in ("ids", "offsets", "logp", "spans"):
        assert key in obj

    ids = obj["ids"]
    offsets = obj["offsets"]
    logp = obj["logp"]
    spans = obj["spans"]

    assert isinstance(ids, list)
    n = len(ids)
    assert 1 <= n <= 1600

    assert isinstance(offsets, list) and len(offsets) == n
    for offset in offsets:
        assert isinstance(offset, list) and len(offset) == 2
        assert _is_int(offset[0]) and _is_int(offset[1])

    offsets_arr = np.asarray(offsets, dtype=np.int64)
    assert offsets_arr.shape == (n, 2)
    assert np.all(offsets_arr[:, 0] >= 0)
    assert np.all(offsets_arr[:, 0] <= offsets_arr[:, 1])

    assert isinstance(logp, list) and len(logp) == n - 1
    for value in logp:
        assert type(value) is int or type(value) is float

    logp_arr = np.asarray(logp, dtype=np.float64)
    assert logp_arr.shape == (n - 1,)
    assert np.all(np.isfinite(logp_arr))
    assert np.all(logp_arr <= 0.0)

    assert isinstance(spans, list) and len(spans) in (63, 64)
    span_count = len(spans)
    for span in spans:
        assert isinstance(span, list) and len(span) == 2
        assert _is_int(span[0]) and _is_int(span[1])

    spans_arr = np.asarray(spans, dtype=np.int64)
    assert spans_arr.shape == (span_count, 2)
    assert np.all(spans_arr[:, 0] >= 0)
    assert np.all(spans_arr[:, 0] < spans_arr[:, 1])
    assert np.all(spans_arr[1:, 0] >= spans_arr[:-1, 0])

    token_start = offsets_arr[:, 0]
    token_end = offsets_arr[:, 1]
    span_start = spans_arr[:, 0]
    span_end = spans_arr[:, 1]

    intersects = (
        np.maximum(token_start[:, None], span_start[None, :])
        < np.minimum(token_end[:, None], span_end[None, :])
    )
    hit_count = np.sum(intersects, axis=1)
    assigned = intersects & (hit_count[:, None] == 1)
    assert assigned.shape == (n, span_count)

    span_weights = assigned.astype(np.float64)
    counts = np.sum(span_weights, axis=0)
    assert np.all(counts > 0.0)

    used = [np.flatnonzero(assigned[:, s]).tolist() for s in range(span_count)]
    for s in range(span_count):
        assert len(used[s]) == int(counts[s])

    weights = np.exp(logp_arr)
    assert weights.shape == (n - 1,)
    assert np.all(np.isfinite(weights))

    return n, span_count, span_weights, counts, used, weights


def _load_array(npz, name, n):
    assert name in npz.files
    arr = np.asarray(npz[name], dtype=np.float64)
    assert arr.ndim == 3
    assert arr.shape[0] == n
    assert arr.shape[1] >= 1
    assert arr.shape[2] >= 1
    assert arr.dtype == np.float64
    assert np.all(np.isfinite(arr))
    return arr


def _compute_stage(q, k, pair_index, span_weights, span_counts, weights):
    n = q.shape[0]
    query_heads = q.shape[1]
    key_heads = k.shape[1]
    d = q.shape[2]
    span_count = span_weights.shape[1]

    assert k.shape == (n, key_heads, d)
    assert query_heads >= 1 and key_heads >= 1 and d >= 1
    assert query_heads % key_heads == 0
    assert q.shape[2] == k.shape[2]
    assert q.dtype == np.float64 and k.dtype == np.float64
    assert span_weights.shape[0] == n
    assert span_counts.shape == (span_count,)
    assert weights.shape == (n - 1,)

    group_size = query_heads // key_heads
    A = np.empty((n, span_count), dtype=np.float64)

    if pair_index in (2, 6):
        head_index = np.arange(query_heads, dtype=np.float64)
        positional_bias = np.power(2.0, -(head_index + 1.0) / 2.0)
        assert np.all(np.isfinite(positional_bias))
    else:
        positional_bias = None

    block_size = 128
    max_elements = 2000000
    scale = math.sqrt(float(d))

    for block_start in range(0, n, block_size):
        block_end = min(n, block_start + block_size)
        block_rows = block_end - block_start
        key_count = block_end

        row_index = np.arange(block_start, block_end, dtype=np.int64)
        col_index = np.arange(key_count, dtype=np.int64)
        causal = col_index[None, :] <= row_index[:, None]
        j_positions = col_index.astype(np.float64)

        probability_sum = np.zeros((block_rows, key_count), dtype=np.float64)

        head_chunk = max_elements // (block_rows * key_count)
        if head_chunk < 1:
            head_chunk = 1
        if head_chunk > group_size:
            head_chunk = group_size

        for key_head in range(key_heads):
            k_sub = k[:key_count, key_head, :]
            head_base = key_head * group_size

            for head_offset in range(0, group_size, head_chunk):
                chunk_heads = min(head_chunk, group_size - head_offset)
                h0 = head_base + head_offset
                h1 = h0 + chunk_heads

                q_sub = q[block_start:block_end, h0:h1, :]
                logits = np.matmul(
                    q_sub.reshape(block_rows * chunk_heads, d),
                    k_sub.T,
                )
                logits = logits.reshape(block_rows, chunk_heads, key_count)
                logits /= scale

                if positional_bias is not None:
                    logits += (
                        positional_bias[h0:h1][None, :, None]
                        * j_positions[None, None, :]
                    )

                logits = np.where(causal[:, None, :], logits, -np.inf)
                max_logit = np.max(logits, axis=2, keepdims=True)
                logits -= max_logit
                np.exp(logits, out=logits)
                denominator = np.sum(logits, axis=2, keepdims=True)
                np.divide(logits, denominator, out=logits)

                probability_sum += np.sum(logits, axis=1)

        probability_sum /= float(query_heads)
        A[block_start:block_end, :] = (
            probability_sum @ span_weights[:key_count, :]
        ) / span_counts[None, :]

    assert A.shape == (n, span_count)
    assert np.all(np.isfinite(A))

    direct_all = (span_weights.T @ A) / span_counts[:, None]

    shifted_span_weights = span_weights[1:, :]
    shifted_A = A[:-1, :]

    prior_counts = np.sum(shifted_span_weights, axis=0)
    weighted_shift = shifted_span_weights * weights[:, None]
    weighted_counts = np.sum(weighted_shift, axis=0)

    prior_divisor = prior_counts.copy()
    weighted_divisor = weighted_counts.copy()

    if prior_divisor[0] == 0.0:
        prior_divisor[0] = 1.0
    if weighted_divisor[0] == 0.0:
        weighted_divisor[0] = 1.0

    for target in range(1, span_count):
        assert prior_divisor[target] > 0.0
        assert weighted_divisor[target] > 0.0

    assert np.all(np.isfinite(prior_divisor))
    assert np.all(np.isfinite(weighted_divisor))

    prior_all = (shifted_span_weights.T @ shifted_A) / prior_divisor[:, None]
    weighted_all = (weighted_shift.T @ shifted_A) / weighted_divisor[:, None]

    assert direct_all.shape == (span_count, span_count)
    assert prior_all.shape == (span_count, span_count)
    assert weighted_all.shape == (span_count, span_count)
    assert np.all(np.isfinite(direct_all))
    assert np.all(np.isfinite(prior_all))
    assert np.all(np.isfinite(weighted_all))

    rows = A.tolist()
    direct = [direct_all[t, :t].tolist() for t in range(span_count)]
    prior = [prior_all[t, :t].tolist() for t in range(span_count)]
    weighted = [weighted_all[t, :t].tolist() for t in range(span_count)]

    assert len(rows) == n
    assert all(len(row) == span_count for row in rows)
    for t in range(span_count):
        assert len(direct[t]) == t
        assert len(prior[t]) == t
        assert len(weighted[t]) == t

    return {
        "rows": rows,
        "direct": direct,
        "prior": prior,
        "weighted": weighted,
    }


def main():
    output = []

    for pair_index in range(8):
        n, span_count, span_weights, span_counts, used, weights = _load_pair_json(
            f"r{pair_index}.json"
        )

        item = {"used": used}

        with np.load(f"v{pair_index}.npz", allow_pickle=False) as npz:
            for key in ("q12", "k12", "qend", "kend"):
                assert key in npz.files

            for stage_key, q_key, k_key in (
                ("12", "q12", "k12"),
                ("end", "qend", "kend"),
            ):
                q = _load_array(npz, q_key, n)
                k = _load_array(npz, k_key, n)
                assert q.shape[2] == k.shape[2]
                assert q.shape[1] % k.shape[1] == 0

                item[stage_key] = _compute_stage(
                    q, k, pair_index, span_weights, span_counts, weights
                )

                del q
                del k

        assert set(item.keys()) == {"used", "12", "end"}
        assert len(item["used"]) == span_count
        for s in range(span_count):
            assert isinstance(item["used"][s], list)
            assert all(type(token_index) is int for token_index in item["used"][s])
            assert len(item["used"][s]) == int(span_counts[s])

        for stage_key in ("12", "end"):
            stage = item[stage_key]
            assert set(stage.keys()) == {"rows", "direct", "prior", "weighted"}
            assert len(stage["rows"]) == n
            assert all(len(row) == span_count for row in stage["rows"])
            for metric in ("direct", "prior", "weighted"):
                metric_rows = stage[metric]
                assert len(metric_rows) == span_count
                for t in range(span_count):
                    assert len(metric_rows[t]) == t

        output.append(item)

    assert len(output) == 8
    text = json.dumps(output, ensure_ascii=False, allow_nan=False)
    assert isinstance(text, str)

    with open("cues.json", "x", encoding="utf-8") as f:
        f.write(text)


if __name__ == "__main__":
    main()
