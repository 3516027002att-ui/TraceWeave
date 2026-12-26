import json
import re

DECIMAL_RE = re.compile(r'(?<![0-9.])[-+−]?[0-9]+\.[0-9]+(?![0-9])')
REF_RE = re.compile(r'\[REF\]')
MINUS = "\u2212"


def normalize(text):
    return text.replace(MINUS, "-")


def extract_occurrences(text):
    occurrences = []
    for match in DECIMAL_RE.finditer(text):
        lo, hi = match.span()
        occurrences.append([lo, hi, normalize(match.group(0))])
    return occurrences


def extract_marker_spans(text):
    return [match.span() for match in REF_RE.finditer(text)]


def extract_object_sets(objects):
    row_sets = []
    object_sets = []
    for obj in objects:
        obj_rows = []
        obj_numbers = set()
        for row in obj:
            row_numbers = set()
            for cell in row:
                for match in DECIMAL_RE.finditer(cell):
                    row_numbers.add(normalize(match.group(0)))
            obj_rows.append(row_numbers)
            obj_numbers.update(row_numbers)
        row_sets.append(obj_rows)
        object_sets.append(obj_numbers)

    owners = {}
    for object_id, numbers in enumerate(object_sets):
        for value in numbers:
            owners.setdefault(value, []).append(object_id)
    return row_sets, object_sets, owners


def assign_occurrences(occurrences, marker_spans):
    marker_count = len(marker_spans)
    assigned = [[[], [], [], []] for _ in range(marker_count)]
    for occ_index, occurrence in enumerate(occurrences):
        occ_lo, occ_hi, _ = occurrence
        previous_marker = None
        next_marker = None
        for marker_index, (marker_lo, marker_hi) in enumerate(marker_spans):
            if marker_hi <= occ_lo:
                previous_marker = marker_index
            elif marker_lo >= occ_hi:
                next_marker = marker_index
                break

        if previous_marker is not None:
            assigned[previous_marker][1].append(occ_index)
        if next_marker is not None:
            assigned[next_marker][2].append(occ_index)

        if previous_marker is None:
            if next_marker is not None:
                assigned[next_marker][0].append(occ_index)
        elif next_marker is None:
            assigned[previous_marker][0].append(occ_index)
        else:
            previous_gap = occ_lo - marker_spans[previous_marker][1]
            next_gap = marker_spans[next_marker][0] - occ_hi
            if previous_gap <= next_gap:
                assigned[previous_marker][0].append(occ_index)
            else:
                assigned[next_marker][0].append(occ_index)

        for marker_index in range(marker_count):
            assigned[marker_index][3].append(occ_index)
    return assigned


def evaluate(assigned_indices, occurrences, row_sets, object_sets, owners):
    if not assigned_indices:
        return [[], [], [], []]

    indices = sorted(set(assigned_indices))
    assigned_numbers = {occurrences[index][2] for index in indices}

    unique_objects = set()
    for value in assigned_numbers:
        value_owners = owners.get(value)
        if value_owners is not None and len(value_owners) == 1:
            unique_objects.add(value_owners[0])
    U = sorted(unique_objects)

    A = []
    R = []
    for object_id, obj_numbers in enumerate(object_sets):
        if len(assigned_numbers & obj_numbers) >= 2:
            A.append(object_id)
        for row_numbers in row_sets[object_id]:
            if len(assigned_numbers & row_numbers) >= 2:
                R.append(object_id)
                break

    return [indices, U, A, R]


def main():
    with open("in.json", "r", encoding="utf-8") as input_file:
        documents = json.load(input_file)

    total_paragraphs = 0
    total_markers = 0
    total_objects = 0
    total_rows = 0
    output = []

    for document in documents:
        paragraphs, objects = document
        total_paragraphs += len(paragraphs)
        total_objects += len(objects)
        for obj in objects:
            total_rows += len(obj)

        row_sets, object_sets, owners = extract_object_sets(objects)
        document_output = []

        for paragraph in paragraphs:
            occurrences = extract_occurrences(paragraph)
            marker_spans = extract_marker_spans(paragraph)
            total_markers += len(marker_spans)

            assigned = assign_occurrences(occurrences, marker_spans)
            marker_results = []

            for marker_index in range(len(marker_spans)):
                rule_results = []
                for rule_index in range(4):
                    rule_results.append(
                        evaluate(
                            assigned[marker_index][rule_index],
                            occurrences,
                            row_sets,
                            object_sets,
                            owners,
                        )
                    )
                marker_results.append(rule_results)

            document_output.append([occurrences, marker_results])

        output.append(document_output)

    if (
        len(documents) != 33
        or total_paragraphs != 408
        or total_markers != 637
        or total_objects != 385
        or total_rows != 3765
    ):
        raise ValueError("unexpected input counts")

    with open("cues.json", "x", encoding="utf-8") as output_file:
        json.dump(
            output,
            output_file,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        )


if __name__ == "__main__":
    main()
