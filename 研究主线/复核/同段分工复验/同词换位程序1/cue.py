from pathlib import Path
import json
import re
import numpy as np
from tokenizers import Tokenizer

WORD_RE = re.compile(r"[A-Za-z]+")
EVENT_RE = re.compile(r"\[REF\]|[A-Za-z]+|[.!?]")


def normalize(raw):
    if len(raw) < 4:
        return None
    w = raw.lower()
    if len(w) >= 5 and w.endswith("ies"):
        w = w[:-3] + "y"
    elif len(w) >= 5 and w.endswith("s") and not w.endswith("ss"):
        w = w[:-1]
    return w


def assign_sentence(sentence, forms):
    markers = []
    for kind, ev_idx, marker_idx, text in sentence:
        if kind == 0:
            markers.append((ev_idx, marker_idx))
    if not markers:
        return
    for kind, ev_idx, marker_idx, text in sentence:
        if kind != 2:
            continue
        best_marker = None
        best_marker_event = None
        best_dist = None
        for marker_event, m_idx in markers:
            dist = ev_idx - marker_event
            if dist < 0:
                dist = -dist
            if best_dist is None or dist < best_dist or (dist == best_dist and marker_event < best_marker_event):
                best_dist = dist
                best_marker_event = marker_event
                best_marker = m_idx
        if best_dist <= 12:
            w = normalize(text)
            if w is not None:
                forms[best_marker].add(w)


def forms_for_paragraph(paragraph):
    events = []
    marker_starts = []
    for ev_idx, match in enumerate(EVENT_RE.finditer(paragraph)):
        text = match.group(0)
        if text == "[REF]":
            m_idx = len(marker_starts)
            marker_starts.append(match.start())
            events.append((0, ev_idx, m_idx, text))
        elif text in ".!?":
            events.append((1, ev_idx, None, text))
        else:
            events.append((2, ev_idx, None, text))
    forms = [set() for _ in marker_starts]
    sentence = []
    for event in events:
        if event[0] == 1:
            assign_sentence(sentence, forms)
            sentence = []
        else:
            sentence.append(event)
    assign_sentence(sentence, forms)
    return [sorted(s) for s in forms], marker_starts


def past_words(paragraph, cue):
    if cue is None:
        return []
    raw_words = WORD_RE.findall(paragraph[:cue[2]])
    raw_words = raw_words[-24:]
    result = set()
    for raw in raw_words:
        w = normalize(raw)
        if w is not None:
            result.add(w)
    return sorted(result)


def caption_word_set(caption):
    result = set()
    for raw in WORD_RE.findall(caption):
        w = normalize(raw)
        if w is not None:
            result.add(w)
    return result


def caption_df(caption_sets):
    df = {}
    for words in caption_sets:
        for w in words:
            df[w] = df.get(w, 0) + 1
    return df


def word_scores(words, caption_sets, df):
    if not words:
        return None
    scores = []
    shared_any = False
    for caption_words in caption_sets:
        total = 0.0
        shared = False
        for w in words:
            if w in caption_words:
                total += 1.0 / df[w]
                shared = True
        if shared:
            shared_any = True
        scores.append(total)
    if not shared_any:
        return None
    return scores


def vector_vote(vector, length):
    if vector is None:
        return np.zeros(length, dtype=np.float64)
    arr = np.asarray(vector, dtype=np.float64)
    assert arr.shape == (length,)
    counts = np.sum(arr[None, :] >= (arr[:, None] - 1e-8), axis=1)
    return 1.0 / (12.0 + counts)


def main():
    pack = json.loads(Path("pack.json").read_text(encoding="utf-8"))
    old = json.loads(Path("old.json").read_text(encoding="utf-8"))

    assert len(pack) == 33
    assert sum(len(item["p"]) for item in pack.values()) == 408
    assert sum(len(item["f"]) for item in pack.values()) == 385
    assert len(old) == 637

    tokenizer = Tokenizer.from_file("tokenizer.json")
    tokenizer.no_padding()
    tokenizer.no_truncation()

    old_pos = 0
    doc_items = {}
    for doc, item in pack.items():
        records = []
        for p_idx, paragraph in enumerate(item["p"]):
            forms_by_marker, marker_starts = forms_for_paragraph(paragraph)
            for m_idx, marker_start in enumerate(marker_starts):
                assert old_pos < len(old)
                record = old[old_pos]
                assert record["doc"] == doc
                assert record["p"] == p_idx
                assert record["m"] == m_idx
                assert record["at"] == marker_start
                records.append((record, forms_by_marker[m_idx], paragraph))
                old_pos += 1
        doc_items[doc] = records
    assert old_pos == len(old)

    output = []
    with np.load("combined.npz", allow_pickle=False) as combined:
        for doc, item in pack.items():
            captions = item["f"]
            caption_count = len(captions)
            caption_sets = [caption_word_set(caption) for caption in captions]
            df = caption_df(caption_sets)
            records = doc_items[doc]
            marker_count = len(records)
            t_all = np.asarray(combined[doc + "_b_T"], dtype=np.float64)
            l_all = np.asarray(combined[doc + "_l_T"], dtype=np.float64)
            c_all = np.asarray(combined[doc + "_c_T"], dtype=np.float64)
            assert t_all.shape == (marker_count, caption_count)
            assert l_all.shape == (marker_count, caption_count)
            assert c_all.shape == (marker_count, caption_count)
            assert np.isfinite(t_all).all()
            assert np.isfinite(l_all).all()
            assert np.isfinite(c_all).all()
            encodings = {}
            for row_idx, (record, forms, paragraph) in enumerate(records):
                cue = record["cue"]
                if cue is None:
                    ids = []
                else:
                    assert cue[0] == cue[0].lower()
                    p_idx = record["p"]
                    if p_idx not in encodings:
                        encodings[p_idx] = tokenizer.encode(paragraph, add_special_tokens=False)
                    encoding = encodings[p_idx]
                    ids = []
                    for token_pos in record["tok"]:
                        a, b = encoding.offsets[token_pos]
                        assert a < cue[2] and b > cue[1]
                        ids.append(encoding.ids[token_pos])
                past = past_words(paragraph, cue)
                forms_score = word_scores(forms, caption_sets, df)
                past_score = word_scores(past, caption_sets, df)
                t_row = t_all[row_idx]
                l_row = l_all[row_idx]
                c_row = c_all[row_idx]
                t0 = t_row + vector_vote(record["scores"]["h0"], caption_count)
                t12 = t_row + vector_vote(record["scores"]["h12"], caption_count)
                output.append({
                    "doc": doc,
                    "p": record["p"],
                    "m": record["m"],
                    "ids": ids,
                    "forms": forms,
                    "past": past,
                    "scores": {
                        "forms": forms_score,
                        "past": past_score,
                        "T": t_row.tolist(),
                        "L": l_row.tolist(),
                        "C": c_row.tolist(),
                        "T0": t0.tolist(),
                        "T12": t12.tolist(),
                    },
                })

    with Path("cues.json").open("x", encoding="utf-8") as f:
        json.dump(output, f, allow_nan=False)


if __name__ == "__main__":
    main()
