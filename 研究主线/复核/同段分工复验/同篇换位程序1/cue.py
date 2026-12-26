import json
import math

_TOL = 1e-8


def _finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    if isinstance(value, int):
        try:
            float(value)
        except OverflowError:
            return False
        return True
    return math.isfinite(value)


def _check_scores(values, expected_len, label):
    if not isinstance(values, list) or len(values) != expected_len:
        raise ValueError(label + " has invalid shape")
    for value in values:
        if not _finite_number(value):
            raise ValueError(label + " contains a non-finite score")


def _winners(values, eligible):
    maximum = max(values[index] for index in eligible)
    cutoff = maximum - _TOL
    return sorted(index for index in eligible if values[index] >= cutoff)


def _mean_vector(rows, h_by_row, n):
    if not rows:
        return None
    count = len(rows)
    return [
        math.fsum(h_by_row[row][column] for row in rows) / count
        for column in range(n)
    ]


def main():
    with open("scores.json", "r", encoding="utf-8") as handle:
        scores = json.load(handle)
    with open("pack.json", "r", encoding="utf-8") as handle:
        pack = json.load(handle)

    if not isinstance(scores, list) or len(scores) != 637:
        raise ValueError("scores must be a list of 637 records")
    if not isinstance(pack, dict):
        raise ValueError("pack must be an object")

    caption_lengths_by_doc = {}
    rows_by_doc = {}
    h_by_row = [None] * 637
    w_by_row = [None] * 637
    doc_by_row = [None] * 637

    for i, record in enumerate(scores):
        if not isinstance(record, list) or len(record) != 6:
            raise ValueError("each record must have 6 fields")

        doc = record[0]
        if doc not in caption_lengths_by_doc:
            if doc not in pack:
                raise ValueError("document missing from pack")
            entry = pack[doc]
            if not isinstance(entry, dict):
                raise ValueError("pack entry must be an object")
            paragraphs = entry.get("p")
            captions = entry.get("f")
            if not isinstance(paragraphs, list) or not isinstance(captions, list):
                raise ValueError("pack entry must contain p and f lists")
            if len(captions) < 2:
                raise ValueError("each document needs at least two captions")

            caption_lengths = []
            for caption in captions:
                if not isinstance(caption, str):
                    raise ValueError("captions must be strings")
                caption_lengths.append(len(caption))

            caption_lengths_by_doc[doc] = caption_lengths
            rows_by_doc[doc] = []

        n = len(caption_lengths_by_doc[doc])

        reads = record[5]
        if not isinstance(reads, list) or len(reads) != 6:
            raise ValueError("reads must have 6 entries")

        selected = reads[3]
        if not isinstance(selected, list) or len(selected) != 6:
            raise ValueError("selected read must have 6 fields")

        if not _finite_number(record[3]) or not _finite_number(record[4]):
            raise ValueError("b and L must be finite numbers")
        if selected[0] != min(record[3] + 16, record[4]):
            raise ValueError("selected read has invalid e")

        H = selected[4]
        W = selected[5]
        _check_scores(H, n, "H")
        _check_scores(W, n, "W")

        h_by_row[i] = H
        w_by_row[i] = W
        doc_by_row[i] = doc
        rows_by_doc[doc].append(i)

    del scores
    del pack

    result = [None] * 637

    for i in range(637):
        doc = doc_by_row[i]
        caption_lengths = caption_lengths_by_doc[doc]
        n = len(caption_lengths)
        doc_rows = rows_by_doc[doc]
        all_indices = list(range(n))
        W_i = w_by_row[i]

        first_winners = _winners(W_i, all_indices)

        rows_except_i = [j for j in doc_rows if j != i]
        clean_rows = [j for j in rows_except_i if j != 477 and j != 478]
        mean_all_vector = _mean_vector(rows_except_i, h_by_row, n)
        mean_clean_vector = _mean_vector(clean_rows, h_by_row, n)

        branches = []

        for a in first_winners:
            remaining = [k for k in all_indices if k != a]
            A = _winners(W_i, remaining)
            if len(A) == 1:
                continue

            min_len = min(caption_lengths[k] for k in A)
            max_len = max(caption_lengths[k] for k in A)
            shortest = sorted(k for k in A if caption_lengths[k] == min_len)
            longest = sorted(k for k in A if caption_lengths[k] == max_len)

            borrow = []
            for j in doc_rows:
                borrow.append([j, _winners(h_by_row[j], A)])

            if mean_all_vector is None:
                mean_all = []
            else:
                mean_all = _winners(mean_all_vector, A)

            if mean_clean_vector is None:
                mean_clean = []
            else:
                mean_clean = _winners(mean_clean_vector, A)

            branches.append([
                a,
                A,
                shortest,
                longest,
                borrow,
                mean_all,
                mean_clean,
            ])

        branches.sort(key=lambda branch: branch[0])
        result[i] = branches

    with open("cues.json", "x", encoding="utf-8") as handle:
        json.dump(result, handle, allow_nan=False)


if __name__ == "__main__":
    main()
