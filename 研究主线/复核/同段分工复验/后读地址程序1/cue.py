import json
import math
import re
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer

HIDDEN = 1024
KS = (0, 1, 4, 16, 64, None)
MAX_TAIL = 24
REF_RE = re.compile(r"\[REF\]")
WORD_RE = re.compile(r"[A-Za-z]+")


def read_json(name):
    with Path(name).open("r", encoding="utf-8") as f:
        return json.load(f)


def words_of(s):
    out = set()
    for m in WORD_RE.finditer(s):
        w = m.group(0).lower()
        if len(w) < 4:
            continue
        if len(w) > 4 and w.endswith("ies"):
            w = w[:-3] + "y"
        elif len(w) > 4 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        out.add(w)
    return out


def read_chunk(fh, start_row, n_rows):
    fh.seek(start_row * HIDDEN * 4)
    arr = np.fromfile(fh, dtype="<f4", count=n_rows * HIDDEN)
    if arr.size != n_rows * HIDDEN:
        raise ValueError("short binary read")
    return arr.reshape((n_rows, HIDDEN))


def mean_vec(arr):
    if arr.shape[0] == 0:
        return np.zeros(HIDDEN, dtype=np.float64)
    return np.asarray(arr, dtype=np.float64).mean(axis=0)


def norm_vec(v):
    return float(np.sqrt(np.dot(v, v)))


def text_score(a, b):
    if not a or not b:
        return 0.0
    return float(len(a & b) / math.sqrt(len(a) * len(b)))


def main():
    pack = read_json("pack.json")
    tap = read_json("tap.json")
    offsets = tap["offsets"]

    assert isinstance(offsets, list) and len(offsets) == 794
    assert offsets[0] == 0
    for i, x in enumerate(offsets):
        assert isinstance(x, int) and not isinstance(x, bool)
        if i:
            assert x >= offsets[i - 1]

    total_rows = offsets[-1]
    expected_bytes = total_rows * HIDDEN * 4
    for name in ("qwen-h0.bin", "qwen-h12.bin"):
        assert Path(name).stat().st_size == expected_bytes

    tokenizer = Tokenizer.from_file("tokenizer.json")
    tokenizer.no_truncation()
    tokenizer.no_padding()

    total_chunks = sum(len(d["p"]) + len(d["f"]) for d in pack.values())
    assert total_chunks == len(offsets) - 1

    rows = []
    chunk_idx = 0

    with Path("qwen-h0.bin").open("rb") as fh0, Path("qwen-h12.bin").open("rb") as fh12:
        for doc, data in pack.items():
            paras = data["p"]
            caps = data["f"]
            n_p = len(paras)
            n_c = len(caps)
            para_base = chunk_idx
            cap_base = chunk_idx + n_p

            cap_data = []
            for ci, caption in enumerate(caps):
                chunk = cap_base + ci
                enc = tokenizer.encode(caption, add_special_tokens=False)
                n_tok = len(enc.ids)
                start = offsets[chunk]
                end = offsets[chunk + 1]
                if end - start != n_tok:
                    raise ValueError("caption length mismatch")

                a0 = read_chunk(fh0, start, n_tok)
                a12 = read_chunk(fh12, start, n_tok)
                m0 = mean_vec(a0)
                m12 = mean_vec(a12)
                cap_data.append((m0, norm_vec(m0), m12, norm_vec(m12), words_of(caption)))

            for pi, para in enumerate(paras):
                chunk = para_base + pi
                enc = tokenizer.encode(para, add_special_tokens=False)
                ids = enc.ids
                toffs = enc.offsets
                n_tok = len(ids)

                if len(toffs) != n_tok:
                    raise ValueError("token offset count mismatch")
                start = offsets[chunk]
                end = offsets[chunk + 1]
                if end - start != n_tok:
                    raise ValueError("paragraph length mismatch")

                marks = list(REF_RE.finditer(para))
                if not marks:
                    continue

                firsts = []
                lasts = []
                for mark in marks:
                    ms = mark.start()
                    me = mark.end()
                    first = None
                    last = None
                    for ti, (ts, te) in enumerate(toffs):
                        if ts < me and te > ms:
                            if first is None:
                                first = ti
                            last = ti
                    if first is None or last is None:
                        raise ValueError("mark has no intersecting token")
                    firsts.append(first)
                    lasts.append(last)

                a0 = read_chunk(fh0, start, n_tok)
                a12 = read_chunk(fh12, start, n_tok)

                for mi in range(len(marks)):
                    b = lasts[mi] + 1
                    if mi + 1 < len(marks):
                        L = firsts[mi + 1]
                    else:
                        L = n_tok
                    if not (b <= L):
                        raise ValueError("b exceeds L")

                    readouts = []
                    for k in KS:
                        if k is None:
                            e = L
                        else:
                            e = b + k
                            if e > L:
                                e = L
                        if e < 1 or e > n_tok:
                            raise ValueError("invalid prefix endpoint")

                        lo = e - MAX_TAIL
                        if lo < 0:
                            lo = 0

                        p0 = np.asarray(a0[lo:e], dtype=np.float64).mean(axis=0)
                        p12 = np.asarray(a12[lo:e], dtype=np.float64).mean(axis=0)
                        pn0 = norm_vec(p0)
                        pn12 = norm_vec(p12)

                        if pn0 == 0.0:
                            h0_scores = [0.0] * len(cap_data)
                        else:
                            h0_scores = []
                            for cm0, cn0, _, _, _ in cap_data:
                                if cn0 == 0.0:
                                    h0_scores.append(0.0)
                                else:
                                    h0_scores.append(float(np.dot(p0, cm0) / (pn0 * cn0)))

                        if pn12 == 0.0:
                            h12_scores = [0.0] * len(cap_data)
                        else:
                            h12_scores = []
                            for _, _, cm12, cn12, _ in cap_data:
                                if cn12 == 0.0:
                                    h12_scores.append(0.0)
                                else:
                                    h12_scores.append(float(np.dot(p12, cm12) / (pn12 * cn12)))

                        decoded = tokenizer.decode(ids[:e], skip_special_tokens=False)
                        wset = words_of(decoded)
                        text_scores = [text_score(wset, cd[4]) for cd in cap_data]

                        char_end = int(toffs[e - 1][1])
                        reenc = tokenizer.encode(para[:char_end], add_special_tokens=False)
                        ok = bool(reenc.ids == ids[:e])

                        readouts.append([int(e), char_end, ok, h0_scores, h12_scores, text_scores])

                    rows.append([doc, pi, mi, int(b), int(L), readouts])

            chunk_idx = cap_base + n_c

    assert chunk_idx == len(offsets) - 1
    assert len(rows) == 637

    cap_counts = {doc: len(data["f"]) for doc, data in pack.items()}
    for row in rows:
        assert len(row) == 6
        assert len(row[5]) == 6
        n_caps = cap_counts[row[0]]
        for readout in row[5]:
            assert len(readout) == 6
            assert isinstance(readout[2], bool)
            assert len(readout[3]) == n_caps
            assert len(readout[4]) == n_caps
            assert len(readout[5]) == n_caps

    with Path("cues.json").open("x", encoding="utf-8") as out:
        json.dump(rows, out, ensure_ascii=False, allow_nan=False)


if __name__ == "__main__":
    main()
