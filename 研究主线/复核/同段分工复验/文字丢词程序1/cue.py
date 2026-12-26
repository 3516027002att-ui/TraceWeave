import collections
import json
import math
import re
import tokenizers

_MARKER_RE = re.compile(r"\[REF\]")
_WORD_RE = re.compile(r"[A-Za-z]+")
_ROW_COUNT = 637


def _load_pack():
    with open("pack.json", "r", encoding="utf-8") as handle:
        pack = json.load(handle)
    if not isinstance(pack, dict):
        raise ValueError("invalid pack")
    for document, entry in pack.items():
        if not isinstance(document, str):
            raise ValueError("invalid document name")
        if not isinstance(entry, dict) or set(entry.keys()) != {"p", "f"}:
            raise ValueError("invalid document entry")
        paragraphs = entry["p"]
        captions = entry["f"]
        if not isinstance(paragraphs, list) or not isinstance(captions, list):
            raise ValueError("invalid document entry")
        if not all(isinstance(item, str) for item in paragraphs):
            raise ValueError("invalid paragraph")
        if not all(isinstance(item, str) for item in captions):
            raise ValueError("invalid caption")
    return pack


def _terms(text):
    terms = set()
    for match in _WORD_RE.finditer(text):
        word = match.group(0)
        length = len(word)
        if 2 <= length <= 3 and word.isupper() and word != "REF":
            terms.add(word)
        elif length >= 4:
            word = word.lower()
            if length > 4 and word.endswith("ies"):
                word = word[:-3] + "y"
            elif length > 4 and word.endswith("s") and not word.endswith("ss"):
                word = word[:-1]
            terms.add(word)
    return terms


def _first_overlap(offsets, start, end):
    for index, offset in enumerate(offsets):
        if len(offset) != 2:
            raise ValueError("invalid token offset")
        left, right = offset
        if left < right and left < end and right > start:
            return index
    return None


def _one_past_last_overlap(offsets, start, end):
    last = None
    for index, offset in enumerate(offsets):
        if len(offset) != 2:
            raise ValueError("invalid token offset")
        left, right = offset
        if left < right and left < end and right > start:
            last = index
    return None if last is None else last + 1


def _cosine_sets(left, right):
    if not left or not right:
        return 0.0
    if len(left) > len(right):
        left, right = right, left
    overlap = 0
    for term in left:
        if term in right:
            overlap += 1
    if overlap == 0:
        return 0.0
    return overlap / math.sqrt(len(left) * len(right))


def _cosine_counts(left, right):
    if not left or not right:
        return 0.0
    if len(left) > len(right):
        left, right = right, left
    dot = 0
    for token_id, count in left.items():
        other = right.get(token_id, 0)
        if other:
            dot += count * other
    if dot == 0:
        return 0.0
    norm_left = math.sqrt(sum(count * count for count in left.values()))
    norm_right = math.sqrt(sum(count * count for count in right.values()))
    if norm_left == 0.0 or norm_right == 0.0:
        return 0.0
    return dot / (norm_left * norm_right)


def _validate_scores(scores, expected_length):
    if not isinstance(scores, list) or len(scores) != expected_length:
        raise ValueError("invalid score list length")
    for value in scores:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("invalid score value")
        if not math.isfinite(value):
            raise ValueError("non-finite score")


def _validate_rows(rows, pack):
    if not isinstance(rows, list) or len(rows) != _ROW_COUNT:
        raise ValueError("invalid row count")
    caption_counts = {
        document: len(entry["f"]) for document, entry in pack.items()
    }
    marker_counts = {}
    for document, entry in pack.items():
        for p_index, paragraph in enumerate(entry["p"]):
            marker_counts[(document, p_index)] = len(_MARKER_RE.findall(paragraph))
    for row in rows:
        if not isinstance(row, list) or len(row) != 10:
            raise ValueError("invalid row")
        document, p_index, marker_index, b, limit, e = row[:6]
        if not isinstance(document, str) or document not in caption_counts:
            raise ValueError("invalid row document")
        for value in (p_index, marker_index, b, limit, e):
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError("invalid row integer")
        paragraphs = pack[document]["p"]
        if p_index < 0 or p_index >= len(paragraphs):
            raise ValueError("invalid paragraph index")
        if marker_index < 0 or marker_index >= marker_counts[(document, p_index)]:
            raise ValueError("invalid marker index")
        if b <= 0 or limit < b or e != min(b + 16, limit):
            raise ValueError("invalid slice bounds")
        expected_length = caption_counts[document]
        for scores in row[6:]:
            _validate_scores(scores, expected_length)


def main():
    pack = _load_pack()
    tokenizer = tokenizers.Tokenizer.from_file("tokenizer.json")
    tokenizer.no_truncation()
    tokenizer.no_padding()

    rows = []
    for document, entry in pack.items():
        captions = entry["f"]
        caption_terms = []
        caption_id_counts = []
        for caption in captions:
            caption_terms.append(_terms(caption))
            caption_encoding = tokenizer.encode(caption, add_special_tokens=False)
            caption_id_counts.append(collections.Counter(caption_encoding.ids))

        for p_index, paragraph in enumerate(entry["p"]):
            paragraph_encoding = tokenizer.encode(paragraph, add_special_tokens=False)
            ids = paragraph_encoding.ids
            offsets = paragraph_encoding.offsets
            if len(ids) != len(offsets):
                raise ValueError("invalid encoding offsets")

            markers = list(_MARKER_RE.finditer(paragraph))
            for marker_index, marker in enumerate(markers):
                b = _one_past_last_overlap(offsets, marker.start(), marker.end())
                if b is None:
                    raise ValueError("marker does not overlap any token")

                if marker_index + 1 < len(markers):
                    next_marker = markers[marker_index + 1]
                    limit = _first_overlap(
                        offsets, next_marker.start(), next_marker.end()
                    )
                    if limit is None:
                        raise ValueError("marker does not overlap any token")
                else:
                    limit = len(ids)

                assert b <= limit
                e = min(b + 16, limit)

                full_ids = ids[:e]
                local_ids = ids[max(0, e - 24):e]

                full_terms = _terms(
                    tokenizer.decode(full_ids, skip_special_tokens=False)
                )
                local_terms = _terms(
                    tokenizer.decode(local_ids, skip_special_tokens=False)
                )
                full_counts = collections.Counter(full_ids)
                local_counts = collections.Counter(local_ids)

                wfull = [
                    _cosine_sets(full_terms, caption_term)
                    for caption_term in caption_terms
                ]
                wlocal = [
                    _cosine_sets(local_terms, caption_term)
                    for caption_term in caption_terms
                ]
                ifull = [
                    _cosine_counts(full_counts, caption_count)
                    for caption_count in caption_id_counts
                ]
                ilocal = [
                    _cosine_counts(local_counts, caption_count)
                    for caption_count in caption_id_counts
                ]

                rows.append([
                    document,
                    p_index,
                    marker_index,
                    b,
                    limit,
                    e,
                    wfull,
                    wlocal,
                    ifull,
                    ilocal,
                ])

    _validate_rows(rows, pack)

    with open("cues.json", "x", encoding="utf-8") as handle:
        json.dump(rows, handle, allow_nan=False)


if __name__ == "__main__":
    main()
