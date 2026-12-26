from pathlib import Path
import json
import re
import math
from collections import Counter
import numpy as np
from tokenizers import Tokenizer

DIM = 1024
ROW_BYTES = DIM * 4
EVENT_PATTERN = r'\[REF\]|[A-Za-z]+|[.!?]'


def read_segment_states(fh, offsets, gi):
    start = offsets[gi]
    end = offsets[gi + 1]
    rows = end - start
    assert rows >= 0
    nbytes = rows * ROW_BYTES
    fh.seek(start * ROW_BYTES)
    raw = fh.read(nbytes)
    assert len(raw) == nbytes
    flat = np.frombuffer(raw, dtype='<f4')
    assert flat.size == rows * DIM
    states = flat.reshape(rows, DIM)
    assert np.isfinite(states).all()
    return states


def encode_verify(tokenizer, text, offsets, gi):
    enc = tokenizer.encode(text, add_special_tokens=False)
    ids = enc.ids
    token_offsets = enc.offsets
    assert len(ids) == len(token_offsets)
    assert len(ids) == offsets[gi + 1] - offsets[gi]
    assert tokenizer.decode(ids, skip_special_tokens=False) == text
    return token_offsets


def analyse_paragraph(s, df):
    events = []
    for idx, match in enumerate(re.finditer(EVENT_PATTERN, s)):
        text = match.group(0)
        if text == '[REF]':
            kind = 0
        elif text == '.' or text == '!' or text == '?':
            kind = 2
        else:
            kind = 1
        events.append((idx, kind, text, match.start(), match.end()))

    sentences = []
    current = []
    for ev in events:
        current.append(ev)
        if ev[1] == 2:
            sentences.append(current)
            current = []
    if current:
        sentences.append(current)

    markers = []
    mcount = 0
    for sent in sentences:
        sent_markers = [ev for ev in sent if ev[1] == 0]
        n_markers = len(sent_markers)
        sent_recs = []
        for ev in sent_markers:
            rec = {
                "m": mcount,
                "event_idx": ev[0],
                "at": ev[3],
                "n": n_markers,
                "assigned": [],
            }
            markers.append(rec)
            sent_recs.append((rec["m"], ev[0], rec))
            mcount += 1

        if not sent_recs:
            continue

        for ev in sent:
            if ev[1] != 1:
                continue
            word = ev[2].lower()
            if len(word) < 4:
                continue

            best_dist = None
            best_rec = None
            best_key = None
            for mk_m, mk_eidx, rec in sent_recs:
                d = ev[0] - mk_eidx
                if d < 0:
                    d = -d
                key = (d, mk_m)
                if best_key is None or key < best_key:
                    best_key = key
                    best_dist = d
                    best_rec = rec

            if best_rec is not None and best_dist <= 12:
                best_rec["assigned"].append({
                    "word": word,
                    "start": ev[3],
                    "end": ev[4],
                    "distance": best_dist,
                    "event_idx": ev[0],
                })

    for rec in markers:
        assigned = rec["assigned"]
        eligible = [occ for occ in assigned if df.get(occ["word"], 0) > 0]

        if eligible:
            chosen = min(
                eligible,
                key=lambda occ: (df[occ["word"]], occ["distance"], occ["start"]),
            )
            rec["cue"] = [
                chosen["word"],
                chosen["start"],
                chosen["end"],
                int(df[chosen["word"]]),
                int(chosen["distance"]),
            ]
        else:
            rec["cue"] = None

        multi_words = set()
        for occ in assigned:
            if df.get(occ["word"], 0) > 0:
                multi_words.add(occ["word"])
        rec["multi_words"] = multi_words

        left_occ = [
            occ for occ in assigned
            if occ["event_idx"] < rec["event_idx"] and df.get(occ["word"], 0) > 0
        ]
        if left_occ:
            rec["left_words"] = set(occ["word"] for occ in left_occ)
        else:
            rec["left_words"] = None

    return markers


def make_lexical_scores(rec, cap_words_list, cap_sets, df):
    if rec["cue"] is None:
        return {
            "literal": None,
            "first": None,
            "order": None,
            "multi": None,
            "left": None,
        }

    chosen_word = rec["cue"][0]
    n_caps = len(cap_words_list)
    literal = [0.0] * n_caps
    first = [0.0] * n_caps
    order = [0.0] * n_caps
    multi = [0.0] * n_caps

    left_words = rec["left_words"]
    left = [0.0] * n_caps if left_words is not None else None

    multi_items = [(w, 1.0 / df[w]) for w in sorted(rec["multi_words"])]
    if left_words is not None:
        left_items = [(w, 1.0 / df[w]) for w in sorted(left_words)]
    else:
        left_items = None

    for j, words in enumerate(cap_words_list):
        wset = cap_sets[j]

        if chosen_word in wset:
            literal[j] = 1.0

        if words and words[0] == chosen_word:
            first[j] = 2.0
        else:
            first[j] = literal[j]

        if chosen_word in wset:
            order[j] = 1.0 / (1 + words.index(chosen_word))

        total = 0.0
        for w, inv in multi_items:
            if w in wset:
                total += inv
        multi[j] = total

        if left is not None:
            total_left = 0.0
            for w, inv in left_items:
                if w in wset:
                    total_left += inv
            left[j] = total_left

    return {
        "literal": literal,
        "first": first,
        "order": order,
        "multi": multi,
        "left": left,
    }


def compute_layer_h(fh, offsets, doc_base, para_markers, num_paras, num_caps, all_recs):
    occ_means = {}
    cap_means = []
    gi = doc_base

    for p_idx in range(num_paras):
        states = read_segment_states(fh, offsets, gi)
        gi += 1
        rows = states.shape[0]
        for rec in para_markers[p_idx]:
            if rec["cue"] is not None and len(rec["tok"]) > 0:
                idx = np.asarray(rec["tok"], dtype=np.intp)
                assert idx.ndim == 1
                assert idx.size == len(rec["tok"])
                assert int(idx.min()) >= 0
                assert int(idx.max()) < rows
                mean = states[idx].mean(axis=0, dtype=np.float64)
                assert mean.shape == (DIM,)
                assert mean.dtype == np.float64
                occ_means[rec["uid"]] = mean

    for c_idx in range(num_caps):
        states = read_segment_states(fh, offsets, gi)
        gi += 1
        rows = states.shape[0]
        if rows == 0:
            cap_means.append(None)
        else:
            mean = states.mean(axis=0, dtype=np.float64)
            assert mean.shape == (DIM,)
            assert mean.dtype == np.float64
            cap_means.append(mean)

    assert gi == doc_base + num_paras + num_caps

    invalid = False
    cap_norms = []
    for mean in cap_means:
        if mean is None:
            invalid = True
            cap_norms.append(None)
        else:
            norm = np.linalg.norm(mean)
            assert math.isfinite(float(norm))
            if float(norm) <= 1e-12:
                invalid = True
            cap_norms.append(norm)

    if invalid:
        cap_matrix = None
        cap_norm_vec = None
    elif len(cap_means) == 0:
        cap_matrix = np.empty((0, DIM), dtype=np.float64)
        cap_norm_vec = np.empty((0,), dtype=np.float64)
    else:
        cap_matrix = np.stack(cap_means, axis=0)
        assert cap_matrix.dtype == np.float64
        assert cap_matrix.shape == (len(cap_means), DIM)
        cap_norm_vec = np.asarray(cap_norms, dtype=np.float64)
        assert cap_norm_vec.shape == (len(cap_means),)

    h = {}
    for rec in all_recs:
        if rec["cue"] is None:
            h[rec["uid"]] = None
            continue

        occ_mean = occ_means.get(rec["uid"])
        if invalid or occ_mean is None:
            h[rec["uid"]] = None
            continue

        occ_norm = np.linalg.norm(occ_mean)
        assert math.isfinite(float(occ_norm))
        if float(occ_norm) <= 1e-12:
            h[rec["uid"]] = None
            continue

        assert len(rec["tok"]) > 0
        cos = (cap_matrix @ occ_mean) / (cap_norm_vec * occ_norm)
        assert cos.shape == (len(cap_means),)
        assert np.isfinite(cos).all()
        h[rec["uid"]] = cos.tolist()

    return h


def process_document(tokenizer, offsets, doc_key, paras, caps, doc_base, f0, f12):
    cap_words_list = []
    for cap in caps:
        cap_words_list.append([w.lower() for w in re.findall(r"[A-Za-z]+", cap)])
    cap_sets = [set(words) for words in cap_words_list]

    df = Counter()
    for words in cap_sets:
        for word in words:
            df[word] += 1

    para_markers = []
    all_recs = []
    for p_idx, para in enumerate(paras):
        recs = analyse_paragraph(para, df)
        for rec in recs:
            rec["p"] = p_idx
            rec["uid"] = len(all_recs)
            all_recs.append(rec)
        para_markers.append(recs)

    para_token_offsets = []
    gi = doc_base
    for para in paras:
        para_token_offsets.append(encode_verify(tokenizer, para, offsets, gi))
        gi += 1
    for cap in caps:
        encode_verify(tokenizer, cap, offsets, gi)
        gi += 1
    assert gi == doc_base + len(paras) + len(caps)

    for p_idx, recs in enumerate(para_markers):
        token_offsets = para_token_offsets[p_idx]
        for rec in recs:
            cue = rec["cue"]
            if cue is None:
                rec["tok"] = []
            else:
                cue_start = cue[1]
                cue_end = cue[2]
                rec["tok"] = [
                    int(j)
                    for j, (a, b) in enumerate(token_offsets)
                    if a < cue_end and b > cue_start
                ]

    for rec in all_recs:
        rec["lex_scores"] = make_lexical_scores(rec, cap_words_list, cap_sets, df)

    h0 = compute_layer_h(
        f0, offsets, doc_base, para_markers, len(paras), len(caps), all_recs
    )
    h12 = compute_layer_h(
        f12, offsets, doc_base, para_markers, len(paras), len(caps), all_recs
    )

    entries = []
    n_caps = len(caps)
    for rec in all_recs:
        cue = rec["cue"]
        if cue is None:
            scores = {
                "literal": None,
                "first": None,
                "order": None,
                "multi": None,
                "left": None,
                "h0": None,
                "h12": None,
            }
            tok_out = []
            cue_out = None
        else:
            lex = rec["lex_scores"]
            for key in ("literal", "first", "order", "multi", "left"):
                if lex[key] is not None:
                    assert len(lex[key]) == n_caps

            h0_vec = h0[rec["uid"]]
            h12_vec = h12[rec["uid"]]
            if h0_vec is not None:
                assert len(h0_vec) == n_caps
            if h12_vec is not None:
                assert len(h12_vec) == n_caps

            scores = {
                "literal": lex["literal"],
                "first": lex["first"],
                "order": lex["order"],
                "multi": lex["multi"],
                "left": lex["left"],
                "h0": h0_vec,
                "h12": h12_vec,
            }
            tok_out = [int(j) for j in rec["tok"]]
            cue_out = [
                cue[0],
                int(cue[1]),
                int(cue[2]),
                int(cue[3]),
                int(cue[4]),
            ]

        entries.append({
            "doc": doc_key,
            "p": int(rec["p"]),
            "m": int(rec["m"]),
            "at": int(rec["at"]),
            "n": int(rec["n"]),
            "cue": cue_out,
            "tok": tok_out,
            "scores": scores,
        })

    return entries, len(all_recs)


def main():
    pack = json.loads(Path("pack.json").read_bytes())
    tap = json.loads(Path("tap.json").read_bytes())

    assert isinstance(pack, dict)
    assert isinstance(tap, dict)
    assert "offsets" in tap

    raw_offsets = tap["offsets"]
    assert isinstance(raw_offsets, list)
    assert len(raw_offsets) == 794

    offsets = []
    for value in raw_offsets:
        iv = int(value)
        assert float(value) == float(iv)
        offsets.append(iv)

    assert offsets[0] == 0
    assert offsets[-1] == 84972
    for a, b in zip(offsets, offsets[1:]):
        assert b >= a

    doc_list = []
    base = 0
    total_p = 0
    total_f = 0
    for doc_key, obj in pack.items():
        assert isinstance(doc_key, str)
        assert isinstance(obj, dict)
        paras = obj["p"]
        caps = obj["f"]
        assert isinstance(paras, list)
        assert isinstance(caps, list)
        for s in paras:
            assert isinstance(s, str)
        for s in caps:
            assert isinstance(s, str)
        doc_list.append((doc_key, paras, caps, base))
        total_p += len(paras)
        total_f += len(caps)
        base += len(paras) + len(caps)

    assert len(pack) == 33
    assert total_p == 408
    assert total_f == 385
    assert base == 793
    assert len(offsets) == base + 1

    tokenizer = Tokenizer.from_file("tokenizer.json")
    tokenizer.no_padding()
    tokenizer.no_truncation()

    output = []
    marker_count = 0

    with Path("qwen-h0.bin").open("rb") as f0, Path("qwen-h12.bin").open("rb") as f12:
        for doc_key, paras, caps, doc_base in doc_list:
            entries, n_doc_markers = process_document(
                tokenizer, offsets, doc_key, paras, caps, doc_base, f0, f12
            )
            output.extend(entries)
            marker_count += n_doc_markers

    assert marker_count == 637
    assert len(output) == 637

    with Path("cues.json").open("x", encoding="utf-8") as out_fh:
        json.dump(output, out_fh, ensure_ascii=False, allow_nan=False)


if __name__ == "__main__":
    main()
