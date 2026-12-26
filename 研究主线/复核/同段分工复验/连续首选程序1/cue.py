import json
import math

CUTS = (0, 1, 4, 16)
TOLERANCE = 1e-8
ROW_COUNT = 637


def is_finite_number(value):
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    return isinstance(value, float) and math.isfinite(value)


def require_list(value, length, label):
    if not isinstance(value, list) or len(value) != length:
        raise ValueError(f"{label} must be a list of length {length}")


def validate_scores(scores, label):
    if not isinstance(scores, list) or not scores:
        raise ValueError(f"{label} must be a nonempty list")
    for index, score in enumerate(scores):
        if not is_finite_number(score):
            raise ValueError(f"{label}[{index}] must be a finite number")


def top_indices(scores):
    maximum = max(scores)
    return [
        index
        for index, score in enumerate(scores)
        if maximum - score <= TOLERANCE
    ]


def confirmation(tops, k):
    count = len(tops)
    stop = count - 1

    for end_index in range(k - 1, count):
        first = tops[end_index - k + 1]
        if len(first) != 1:
            continue

        same = True
        for index in range(end_index - k + 2, end_index + 1):
            candidate = tops[index]
            if len(candidate) != 1 or candidate != first:
                same = False
                break

        if same:
            stop = end_index
            break

    stop_top = tops[stop]
    any_change = any(
        tops[index] != stop_top
        for index in range(stop + 1, count)
    )
    last_change = tops[count - 1] != stop_top
    return [stop, any_change, last_change]


def main():
    with open("scores.json", "r", encoding="utf-8") as source:
        data = json.load(source)

    if not isinstance(data, list) or len(data) != ROW_COUNT:
        raise ValueError("input must be a list of 637 rows")

    output = []

    for row_index, row in enumerate(data):
        require_list(row, 6, f"row {row_index}")
        doc, p, m, b, end, reads = row

        if not is_finite_number(b) or not is_finite_number(end):
            raise ValueError(f"row {row_index}: b and end must be finite numbers")

        require_list(reads, 6, f"row {row_index} reads")

        unique_endpoints = []
        unique_scores = []
        seen_scores = {}
        title_count = None

        for read_index, cut in enumerate(CUTS):
            label = f"row {row_index} read {read_index}"
            read = reads[read_index]
            require_list(read, 6, label)

            e, character, ok, s0, s1, s2 = read

            if not is_finite_number(e):
                raise ValueError(f"{label}: e must be a finite number")

            if ok is not True:
                raise ValueError(f"{label}: ok must be true")

            if e != min(b + cut, end):
                raise ValueError(f"{label}: e must equal min(b+cut, end)")

            arrays = (s0, s1, s2)
            for method_index, scores in enumerate(arrays):
                validate_scores(scores, f"{label} scores{method_index}")

            length = len(s0)
            if len(s1) != length or len(s2) != length:
                raise ValueError(f"{label}: score arrays must have equal length")

            if title_count is None:
                title_count = length
            elif length != title_count:
                raise ValueError(
                    f"row {row_index}: score arrays must have consistent length"
                )

            if e in seen_scores:
                previous = seen_scores[e]
                if (
                    s0 != previous[0]
                    or s1 != previous[1]
                    or s2 != previous[2]
                ):
                    raise ValueError(f"{label}: repeated e has different scores")
            else:
                seen_scores[e] = (s0, s1, s2)
                unique_endpoints.append(e)
                unique_scores.append((s0, s1, s2))

        for read_index in (4, 5):
            label = f"row {row_index} read {read_index}"
            read = reads[read_index]
            require_list(read, 6, label)

            _, _, _, s0, s1, s2 = read
            arrays = (s0, s1, s2)

            for method_index, scores in enumerate(arrays):
                validate_scores(scores, f"{label} scores{method_index}")

            length = len(s0)
            if len(s1) != length or len(s2) != length:
                raise ValueError(f"{label}: score arrays must have equal length")

            if length != title_count:
                raise ValueError(
                    f"row {row_index}: score arrays must have consistent length"
                )

        methods = []
        for method_index in range(3):
            tops = [
                top_indices(scores[method_index])
                for scores in unique_scores
            ]
            pair = confirmation(tops, 2)
            triple = confirmation(tops, 3)
            methods.append([tops, pair, triple])

        output.append([unique_endpoints, methods])

    with open("cues.json", "x", encoding="utf-8") as destination:
        json.dump(output, destination, allow_nan=False)


if __name__ == "__main__":
    main()
