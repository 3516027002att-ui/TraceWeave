from pathlib import Path
import json
import math
import re
import numpy as np
import tokenizers

DIM = 1024
ROW_BYTES = DIM * 4
N_ROWS = 84972
MARKER = "[REF]"
MLEN = len(MARKER)

def load_json(name):
    return json.loads(Path(name).read_text(encoding="utf-8"))

pack = load_json("pack.json")
tap_obj = load_json("tap.json")
old = load_json("old.json")

if isinstance(tap_obj, list):
    offsets = tap_obj
elif isinstance(tap_obj, dict) and "offsets" in tap_obj:
    offsets = tap_obj["offsets"]
elif isinstance(tap_obj, dict):
    lists = [v for v in tap_obj.values() if isinstance(v, list)]
    assert len(lists) == 1
    offsets = lists[0]
else:
    raise AssertionError("tap.json format")
offsets = [int(x) for x in offsets]

assert len(pack) == 33
assert sum(len(d["p"]) for d in pack.values()) == 408
assert sum(len(d["f"]) for d in pack.values()) == 385
assert len(old) == 637
assert len(offsets) == 794
assert offsets[0] == 0 and offsets[-1] == N_ROWS
assert all(offsets[i] <= offsets[i + 1] for i in range(len(offsets) - 1))

tokenizer = tokenizers.Tokenizer.from_file("tokenizer.json")
tokenizer.no_truncation()
tokenizer.no_padding()

def encode_ids(text):
    return list(tokenizer.encode(text, add_special_tokens=False).ids)

def encode_full(text):
    enc = tokenizer.encode(text, add_special_tokens=False)
    ids = list(enc.ids)
    offs = [(int(a), int(b)) for a, b in enc.offsets]
    assert len(ids) == len(offs)
    if offs and max(b for _, b in offs) > len(text):
        raw = text.encode("utf-8")
        byte_char = [0] * len(raw)
        bi = 0
        for ci, ch in enumerate(text):
            n = len(ch.encode("utf-8"))
            for k in range(n):
                byte_char[bi + k] = ci
            bi += n
        converted = []
        for a, b in offs:
            assert 0 <= a <= b <= len(raw)
            if a == b:
                s = byte_char[a] if a < len(raw) else len(text)
                converted.append((s, s))
            else:
                converted.append((byte_char[a], byte_char[b - 1] + 1))
        offs = converted
    assert all(0 <= a <= b <= len(text) for a, b in offs)
    return ids, offs

doc_rank = {}
para = {}
seg = 0
for di, (doc, d) in enumerate(pack.items()):
    doc_rank[doc] = di
    ps = d["p"]
    for p, text in enumerate(ps):
        ids, offs = encode_full(text)
        a = offsets[seg + p]
        b = offsets[seg + p + 1]
        assert len(ids) == b - a
        para[(doc, p)] = (text, ids, offs, a)
    seg += len(ps) + len(d["f"])
assert seg == len(offsets) - 1 == 793

def make_descriptor(text, ids, offs, start, end):
    assert 0 <= start < end <= len(text)
    inds = [i for i, (a, b) in enumerate(offs) if a < end and b > start]
    assert inds
    last = inds[-1]
    prefix_ok = encode_ids(text[:end]) == ids[:last + 1]
    return [[ids[i] for i in inds], last, prefix_ok], inds

def norm_words(words):
    out = set()
    for w in words:
        if len(w) < 4:
            continue
        if len(w) >= 5 and w.endswith("ies"):
            w = w[:-3] + "y"
        elif len(w) >= 5 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        out.add(w)
    return out

def text_sets(text, end):
    words = [w.lower() for w in re.findall("[A-Za-z]+", text[:end])]
    return norm_words(words[-24:]), norm_words(words)

def vec_sim(a, b):
    if not a or not b:
        return 0.0
    return len(a & b) / math.sqrt(len(a) * len(b))

def load_units(token_start, inds, f0, f12):
    acc0 = np.zeros(DIM, dtype=np.float64)
    acc12 = np.zeros(DIM, dtype=np.float64)
    for k in inds:
        pos = (token_start + k) * ROW_BYTES
        f0.seek(pos)
        buf = f0.read(ROW_BYTES)
        assert len(buf) == ROW_BYTES
        acc0 += np.frombuffer(buf, dtype="<f4").astype(np.float64)
        f12.seek(pos)
        buf = f12.read(ROW_BYTES)
        assert len(buf) == ROW_BYTES
        acc12 += np.frombuffer(buf, dtype="<f4").astype(np.float64)
    raw0 = acc0 / float(len(inds))
    raw12 = acc12 / float(len(inds))
    assert np.all(np.isfinite(raw0)) and np.all(np.isfinite(raw12))
    n0 = float(np.linalg.norm(raw0))
    n12 = float(np.linalg.norm(raw12))
    assert math.isfinite(n0) and n0 > 1e-12
    assert math.isfinite(n12) and n12 > 1e-12
    u0 = raw0 / n0
    u12 = raw12 / n12
    assert np.all(np.isfinite(u0)) and np.all(np.isfinite(u12))
    return u0, u12

expected_size = N_ROWS * ROW_BYTES
sites = []
infos = []
prev_key = None
prev_dp = None
prev_at = None

with Path("qwen-h0.bin").open("rb") as f0, Path("qwen-h12.bin").open("rb") as f12:
    for fh in (f0, f12):
        fh.seek(0, 2)
        assert fh.tell() == expected_size
        fh.seek(0)

    for rec in old:
        doc = rec["doc"]
        p = rec["p"]
        m = rec["m"]
        at = rec["at"]

        assert doc in doc_rank
        assert isinstance(p, int) and not isinstance(p, bool)
        assert isinstance(at, int) and not isinstance(at, bool)
        assert 0 <= p < len(pack[doc]["p"])

        key = (doc_rank[doc], p, m, at)
        if prev_key is not None:
            assert key > prev_key
        prev_key = key

        dp = (doc, p)
        if dp == prev_dp:
            assert at > prev_at
        prev_dp = dp
        prev_at = at

        text, ids, offs, token_start = para[dp]
        assert 0 <= at and at + MLEN <= len(text)
        assert text[at:at + MLEN] == MARKER

        marker_desc, mind = make_descriptor(text, ids, offs, at, at + MLEN)
        marker_vec = load_units(token_start, mind, f0, f12)
        marker_txt = text_sets(text, at + MLEN)

        cue = rec["cue"]
        if cue is None:
            cue_desc = None
            cue_word = None
            cue_ids = None
            cue_vec = None
            cue_txt = None
        else:
            assert isinstance(cue, list) and len(cue) == 5
            word, cs, ce = cue[0], cue[1], cue[2]
            assert isinstance(word, str) and word == word.lower()
            assert isinstance(cs, int) and not isinstance(cs, bool)
            assert isinstance(ce, int) and not isinstance(ce, bool)
            assert 0 <= cs < ce <= len(text)
            assert text[cs:ce].lower() == word

            cue_desc, cind = make_descriptor(text, ids, offs, cs, ce)
            assert rec["tok"] == cind
            cue_word = word
            cue_ids = cue_desc[0]
            cue_vec = load_units(token_start, cind, f0, f12)
            cue_txt = text_sets(text, ce)

        sites.append([marker_desc, cue_desc])
        infos.append((doc, marker_desc[0], marker_vec, marker_txt,
                      cue_word, cue_ids, cue_vec, cue_txt))

assert len(sites) == 637

def scores(va, ta, vb, tb):
    return [
        float(np.dot(va[0], vb[0])),
        float(np.dot(va[1], vb[1])),
        vec_sim(ta[0], tb[0]),
        vec_sim(ta[1], tb[1]),
    ]

pairs = []
for i in range(len(infos)):
    a = infos[i]
    for j in range(i + 1, len(infos)):
        b = infos[j]
        if a[0] != b[0]:
            continue
        same_marker = a[1] == b[1]
        cue_ok = (
            a[4] is not None and b[4] is not None and
            a[4] == b[4] and a[5] == b[5]
        )
        if not same_marker and not cue_ok:
            continue
        marker_scores = scores(a[2], a[3], b[2], b[3]) if same_marker else None
        cue_scores = scores(a[6], a[7], b[6], b[7]) if cue_ok else None
        pairs.append([i, j, marker_scores, cue_scores])

with Path("cues.json").open("x", encoding="utf-8") as fh:
    json.dump(
        {"sites": sites, "pairs": pairs},
        fh,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )
