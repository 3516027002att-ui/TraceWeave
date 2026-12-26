# cue.py
import re
import json
import math
import collections
import numpy as np

_NUMBER_RE = re.compile(r'(?<![\w.−+\-])(?:[+−-])?[0-9]+\.[0-9]{2,}(?!\w|[.][0-9])')
_WORD_RE = re.compile(r'\w+')


def _count_cosine(a, b):
    if not a or not b:
        return 0.0
    na = math.sqrt(sum(float(v) * float(v) for v in a.values()))
    nb = math.sqrt(sum(float(v) * float(v) for v in b.values()))
    if na == 0.0 or nb == 0.0:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    dot = 0.0
    for word, count in a.items():
        other = b.get(word)
        if other is not None:
            dot += float(count) * float(other)
    return float(dot / (na * nb))


def _vector_cosine(a, b, na, nb):
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _head_groups(q_heads, k_heads):
    groups = []
    start = 0
    current = 0
    for h in range(1, q_heads):
        key_h = (h * k_heads) // q_heads
        if key_h != current:
            groups.append((current, start, h))
            current = key_h
            start = h
    groups.append((current, start, q_heads))
    return groups


def _mean_probs_at(t, q, k, groups, q_heads, d, bias_factors):
    logits = np.empty((q_heads, t + 1), dtype=np.float64)
    k_prefix = k[:t + 1, :, :]
    for key_h, h0, h1 in groups:
        logits[h0:h1, :] = q[t, h0:h1, :] @ k_prefix[:, key_h, :].T
    logits /= math.sqrt(d)
    if bias_factors is not None:
        positions = np.arange(t + 1, dtype=np.float64)
        logits += bias_factors[:, None] * positions[None, :]
    logits -= np.max(logits, axis=1, keepdims=True)
    np.exp(logits, out=logits)
    logits /= np.sum(logits, axis=1, keepdims=True)
    return np.mean(logits, axis=0, dtype=np.float64)


def _process_pair(i):
    with open(f"u{i // 4}.txt", "r", encoding="utf-8", newline="") as f:
        text = f.read()
    with open(f"o{i}.json", "r", encoding="utf-8") as f:
        offsets = json.load(f)
    with np.load(f"x{i}.npz", allow_pickle=False) as z:
        assert "q12" in z.files and "k12" in z.files and "h12" in z.files
        q = np.asarray(z["q12"], dtype=np.float64)
        k = np.asarray(z["k12"], dtype=np.float64)
        h = np.asarray(z["h12"], dtype=np.float64)

    assert q.ndim == 3 and k.ndim == 3 and h.ndim == 2
    n, q_heads, d = q.shape
    k_n, k_heads, k_d = k.shape
    assert k_n == n and k_d == d
    assert h.shape[0] == n
    assert 0 <= n <= 1536
    assert q_heads > 0 and k_heads > 0 and d > 0 and h.shape[1] > 0
    assert q.dtype == np.float64 and k.dtype == np.float64 and h.dtype == np.float64
    assert isinstance(offsets, list) and len(offsets) == n

    offset_pairs = []
    n_text = len(text)
    for off in offsets:
        assert isinstance(off, (list, tuple)) and len(off) == 2
        s, e = off[0], off[1]
        assert isinstance(s, int) and isinstance(e, int)
        assert 0 <= s <= e <= n_text
        offset_pairs.append((s, e))

    spans = [[m.start(), m.end()] for m in _NUMBER_RE.finditer(text)]
    touches = [
        [idx for idx, (s, e) in enumerate(offset_pairs) if s < b and a < e]
        for a, b in spans
    ]

    words = [(m.start(), m.end(), m.group(0).lower()) for m in _WORD_RE.finditer(text)]
    n_words = len(words)
    before_bags = []
    after_starts = []
    prefix_idx = 0
    after_ptr = 0
    for a, b in spans:
        while prefix_idx < n_words and words[prefix_idx][1] <= a:
            prefix_idx += 1
        lo = prefix_idx - 12
        if lo < 0:
            lo = 0
        bag = collections.Counter()
        for wi in range(lo, prefix_idx):
            bag[words[wi][2]] += 1
        before_bags.append(bag)
        while after_ptr < n_words and words[after_ptr][0] < b:
            after_ptr += 1
        after_starts.append(after_ptr)

    touch_np = [np.asarray(tok, dtype=np.int64) for tok in touches]
    touch_sets = [set(tok) for tok in touches]
    hidden_means = []
    hidden_norms = []
    for arr in touch_np:
        if arr.size == 0:
            hidden_means.append(None)
            hidden_norms.append(0.0)
        else:
            hm = h[arr].mean(axis=0, dtype=np.float64)
            hidden_means.append(hm)
            hidden_norms.append(math.sqrt(float(np.dot(hm, hm))))

    groups = _head_groups(q_heads, k_heads)
    bias_factors = None
    if i % 4 == 2:
        bias_factors = np.empty(q_heads, dtype=np.float64)
        for hh in range(q_heads):
            bias_factors[hh] = 2.0 ** (-(hh + 1) / 2.0)

    rows = []
    for j, (c, _) in enumerate(spans):
        touch_j = touches[j]
        if not touch_j:
            rows.append([])
            continue
        t = touch_j[0] - 1
        if t < 0 or j == 0:
            rows.append([])
            continue

        prob_mean = _mean_probs_at(t, q, k, groups, q_heads, d, bias_factors)
        ht = h[t]
        ht_norm = math.sqrt(float(np.dot(ht, ht)))
        current_set = touch_sets[j]
        row = []
        for kk in range(j):
            if not current_set.isdisjoint(touch_sets[kk]):
                row.append(None)
                continue
            hm = hidden_means[kk]
            hn = hidden_norms[kk]
            if hm is None:
                row.append(None)
                continue

            pos_arr = touch_np[kk]
            attn_val = float(prob_mean[pos_arr].mean(dtype=np.float64))
            hidden_val = _vector_cosine(ht, hm, ht_norm, hn)

            cnt = before_bags[kk].copy()
            p = after_starts[kk]
            added = 0
            while p < n_words and added < 12:
                ws, we, w = words[p]
                if we > c:
                    break
                cnt[w] += 1
                added += 1
                p += 1
            word_val = _count_cosine(cnt, before_bags[j])
            assert (
                math.isfinite(attn_val)
                and math.isfinite(hidden_val)
                and math.isfinite(word_val)
            )
            row.append([attn_val, hidden_val, word_val])
        rows.append(row)

    return {"spans": spans, "rows": rows}


def main():
    results = []
    for i in range(12):
        results.append(_process_pair(i))
    with open("cues.json", "x", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, allow_nan=False)


if __name__ == "__main__":
    main()
