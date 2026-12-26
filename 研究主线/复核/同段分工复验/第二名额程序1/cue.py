import json
import math


def _is_finite_number(value):
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    return isinstance(value, float) and math.isfinite(value)


def _validate_record(record):
    if not isinstance(record, list) or len(record) != 6:
        raise ValueError("invalid record shape")
    if not _is_finite_number(record[0]):
        raise ValueError("invalid record endpoint")

    expected_length = None
    for position in (3, 4, 5):
        scores = record[position]
        if not isinstance(scores, list) or len(scores) < 2:
            raise ValueError("invalid score array shape")
        if expected_length is None:
            expected_length = len(scores)
        elif len(scores) != expected_length:
            raise ValueError("mismatched score array lengths")
        for value in scores:
            if not _is_finite_number(value):
                raise ValueError("non-finite score")


def _second_picks(values, excluded_index):
    best = max(
        value
        for index, value in enumerate(values)
        if index != excluded_index
    )
    cutoff = best - 1e-8
    return [
        index
        for index, value in enumerate(values)
        if index != excluded_index and value >= cutoff
    ]


with open("scores.json", "r", encoding="utf-8") as source:
    scores = json.load(source)

if not isinstance(scores, list) or len(scores) != 637:
    raise ValueError("invalid scores shape")

result = []

for row in scores:
    if not isinstance(row, list) or len(row) != 6:
        raise ValueError("invalid row shape")

    b = row[3]
    end = row[4]
    reads = row[5]

    if not _is_finite_number(b) or not _is_finite_number(end):
        raise ValueError("invalid bounds")
    if not isinstance(reads, list) or len(reads) != 6:
        raise ValueError("invalid reads shape")

    read3 = reads[3]
    read2 = reads[2]
    _validate_record(read3)
    _validate_record(read2)

    if read3[0] != min(b + 16, end):
        raise ValueError("mismatched read3 endpoint")
    if read2[0] != min(b + 4, end):
        raise ValueError("mismatched read2 endpoint")

    first_scores = read3[5]
    first_max = max(first_scores)
    first_cutoff = first_max - 1e-8

    row_result = []
    for i, score in enumerate(first_scores):
        if score >= first_cutoff:
            row_result.append([
                i,
                _second_picks(first_scores, i),
                _second_picks(read3[3], i),
                _second_picks(read3[4], i),
                _second_picks(read2[5], i),
            ])

    result.append(row_result)

with open("cues.json", "x", encoding="utf-8") as destination:
    json.dump(result, destination, allow_nan=False)
