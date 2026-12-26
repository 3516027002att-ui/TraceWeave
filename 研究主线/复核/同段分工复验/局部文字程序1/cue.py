import json
import re
import math
import tokenizers

WORD_RE = re.compile(r"[A-Za-z]+")
REF_RE = re.compile(r"\[REF\]")
TARGET_ROWS = 637


def w_features(text):
    result = set()
    for match in WORD_RE.finditer(text):
        run = match.group(0).lower()
        n = len(run)
        if n < 4:
            continue
        if n > 4 and run.endswith("ies"):
            run = run[:-3] + "y"
        elif n > 4 and run.endswith("s") and not run.endswith("ss"):
            run = run[:-1]
        result.add(run)
    return result


def g_features(text):
    result = set()
    for match in WORD_RE.finditer(text):
        run = match.group(0).lower()
        for i in range(len(run) - 2):
            result.add(run[i:i + 3])
    return result


def score(a, b):
    if not a or not b:
        return 0.0
    return len(a & b) / math.sqrt(len(a) * len(b))


def last_overlap_token(offsets, start, end):
    last = -1
    for i, offset in enumerate(offsets):
        token_start, token_end = offset
        if token_start < end and token_end > start:
            last = i
    return last


def first_overlap_token(offsets, start, end):
    for i, offset in enumerate(offsets):
        token_start, token_end = offset
        if token_start < end and token_end > start:
            return i
    return len(offsets)


def main():
    with open("pack.json", "r", encoding="utf-8") as f:
        pack = json.load(f)

    tokenizer = tokenizers.Tokenizer.from_file("tokenizer.json")
    tokenizer.no_padding()
    tokenizer.no_truncation()

    if not isinstance(pack, dict):
        raise ValueError("pack must be a dict")

    rows = []

    for doc, entry in pack.items():
        if not isinstance(doc, str) or not isinstance(entry, dict):
            raise ValueError("invalid document entry")
        if "p" not in entry or "f" not in entry:
            raise ValueError("missing p or f")

        paragraphs = entry["p"]
        captions = entry["f"]

        if not isinstance(paragraphs, list) or not isinstance(captions, list):
            raise ValueError("p and f must be lists")

        caption_w = []
        caption_g = []

        for caption in captions:
            if not isinstance(caption, str):
                raise ValueError("caption must be a string")
            caption_w.append(w_features(caption))
            caption_g.append(g_features(caption))

        for p_idx, paragraph in enumerate(paragraphs):
            if not isinstance(paragraph, str):
                raise ValueError("paragraph must be a string")

            encoding = tokenizer.encode(paragraph, add_special_tokens=False)
            ids = encoding.ids
            offsets = encoding.offsets

            if len(ids) != len(offsets):
                raise ValueError("ids and offsets length mismatch")

            marks = [(match.start(), match.end()) for match in REF_RE.finditer(paragraph)]

            for m_idx, (mark_start, mark_end) in enumerate(marks):
                b = last_overlap_token(offsets, mark_start, mark_end) + 1

                if m_idx + 1 < len(marks):
                    next_start, next_end = marks[m_idx + 1]
                    L = first_overlap_token(offsets, next_start, next_end)
                else:
                    L = len(ids)

                if b > L:
                    raise ValueError(
                        f"b > L at {doc!r} p={p_idx} m={m_idx}: {b} > {L}"
                    )

                e = min(b + 16, L)

                full = tokenizer.decode(ids[:e], skip_special_tokens=False)
                tail = tokenizer.decode(ids[max(0, e - 24):e], skip_special_tokens=False)

                full_w = w_features(full)
                tail_w = w_features(tail)
                full_g = g_features(full)
                tail_g = g_features(tail)

                w_full = [score(full_w, cap) for cap in caption_w]
                w_tail = [score(tail_w, cap) for cap in caption_w]
                g_full = [score(full_g, cap) for cap in caption_g]
                g_tail = [score(tail_g, cap) for cap in caption_g]

                rows.append([doc, p_idx, m_idx, b, L, e, w_full, w_tail, g_full, g_tail])

    if len(rows) != TARGET_ROWS:
        raise ValueError(f"expected {TARGET_ROWS} rows, got {len(rows)}")

    for row_index, row in enumerate(rows):
        if len(row) != 10:
            raise ValueError(f"row {row_index} has invalid length {len(row)}")

        doc, p, m, b, L, e, w_full, w_tail, g_full, g_tail = row

        if not (0 <= b <= e <= L):
            raise ValueError(f"invalid token bounds in row {row_index}")

        expected_caption_count = len(pack[doc]["f"])

        for field_name, values in (
            ("wFull", w_full),
            ("wTail", w_tail),
            ("gFull", g_full),
            ("gTail", g_tail),
        ):
            if len(values) != expected_caption_count:
                raise ValueError(
                    f"{field_name} length mismatch in row {row_index}: "
                    f"{len(values)} != {expected_caption_count}"
                )
            for value in values:
                if type(value) is not float or not math.isfinite(value):
                    raise ValueError(f"non-finite or non-float score in row {row_index}")

    with open("cues.json", "x", encoding="utf-8") as f:
        json.dump(rows, f, allow_nan=False)


if __name__ == "__main__":
    main()
