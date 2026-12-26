import json
import os
import re


CONFIDENCE_LEVELS = ("very low", "low", "medium", "high", "very high")
LIKELIHOOD_PHRASES = (
    "virtually certain",
    "extremely likely",
    "very likely",
    "likely",
    "more likely than not",
    "about as likely as not",
    "unlikely",
    "very unlikely",
    "extremely unlikely",
    "exceptionally unlikely",
)

VOCABULARY = [
    (level + " confidence", "confidence") for level in CONFIDENCE_LEVELS
] + [
    (phrase, "likelihood") for phrase in LIKELIHOOD_PHRASES
]

PATTERNS = [
    (
        phrase,
        category,
        re.compile(
            r"(?<![A-Za-z])" + re.escape(phrase) + r"(?![A-Za-z])",
            re.IGNORECASE | re.ASCII,
        ),
    )
    for phrase, category in VOCABULARY
]


def find_candidates(text):
    candidates = []
    for phrase, category, pattern in PATTERNS:
        position = 0
        while True:
            match = pattern.search(text, position)
            if match is None:
                break
            start, end = match.span()
            original = text[start:end]
            candidates.append((start, end, original, category))
            position = start + 1
    return candidates


def overlap(left, right):
    return left[0] < right[1] and left[1] > right[0]


def main():
    with open("plain.json", "r", encoding="utf-8") as plain_file:
        report = json.load(plain_file)

    if not isinstance(report, dict):
        raise TypeError("plain.json root must be an object")

    anomalies = []
    all_candidate_count = 0
    rows = []
    dropped_records = []

    for segment_index, (segment, text) in enumerate(report.items()):
        if not isinstance(segment, str) or not isinstance(text, str):
            raise TypeError("plain.json must map string segments to string text")

        candidates = find_candidates(text)
        all_candidate_count += len(candidates)
        candidates.sort(key=lambda item: (-(item[1] - item[0]), item[0]))

        seen_orders = set()
        for start, end, original, category in candidates:
            order_key = (-(end - start), start, original, category)
            if order_key in seen_orders:
                anomalies.append(
                    "duplicate candidate at segment {0}, offsets {1}:{2}".format(
                        segment, start, end
                    )
                )
            seen_orders.add(order_key)

        selected = []
        for candidate in candidates:
            if any(overlap(candidate, chosen) for chosen in selected):
                start, end, original, category = candidate
                dropped_records.append(
                    (
                        segment_index,
                        segment,
                        start,
                        end,
                        original,
                        category,
                    )
                )
            else:
                selected.append(candidate)

        selected.sort(key=lambda item: item[0])
        rows.extend(
            [
                [segment, start, end, original, category]
                for start, end, original, category in selected
            ]
        )

    dropped_records.sort(
        key=lambda item: (
            item[0],
            item[2],
            -(item[3] - item[2]),
            item[4],
            item[5],
        )
    )
    dropped = [
        [segment, start, end, original, category]
        for _, segment, start, end, original, category in dropped_records
    ]

    if len(rows) + len(dropped) != all_candidate_count:
        raise AssertionError("candidate accounting mismatch")
    if any(
        not any(
            row[0] == dropped_row[0]
            and row[1] < dropped_row[2]
            and row[2] > dropped_row[1]
            for row in rows
        )
        for dropped_row in dropped
    ):
        raise AssertionError("dropped candidate without an overlapping selected row")

    payload = {"rows": rows, "dropped": dropped}
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n"

    descriptor = os.open(
        "lookup.json",
        os.O_WRONLY | os.O_CREAT | os.O_EXCL,
        0o666,
    )
    with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as output_file:
        output_file.write(encoded)

    confidence_rows = sum(1 for row in rows if row[4] == "confidence")
    likelihood_rows = len(rows) - confidence_rows
    confidence_dropped = sum(1 for row in dropped if row[4] == "confidence")
    likelihood_dropped = len(dropped) - confidence_dropped

    print("rows:", len(rows))
    print("dropped:", len(dropped))
    print(
        "confidence:",
        "rows={0} dropped={1} total={2}".format(
            confidence_rows,
            confidence_dropped,
            confidence_rows + confidence_dropped,
        ),
    )
    print(
        "likelihood:",
        "rows={0} dropped={1} total={2}".format(
            likelihood_rows,
            likelihood_dropped,
            likelihood_rows + likelihood_dropped,
        ),
    )
    print("anomalies:", len(anomalies))
    for anomaly in anomalies:
        print(anomaly)


if __name__ == "__main__":
    main()
