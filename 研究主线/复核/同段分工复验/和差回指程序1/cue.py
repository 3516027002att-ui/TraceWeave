import decimal
import json
import re

decimal.getcontext().prec = 100

NUMBER_RE = re.compile(r'(?<![0-9.])[-+−–]?[0-9]+\.[0-9]+(?![0-9])')


def to_decimal(text):
    return decimal.Decimal(
        text.replace("\u2212", "-").replace("\u2013", "-")
    )


def verify_input(docs):
    if not isinstance(docs, list) or len(docs) != 33:
        raise ValueError("unexpected document count")

    paragraphs_total = 0
    ref_total = 0
    candidates_total = 0
    rows_total = 0
    cells_total = 0

    for doc in docs:
        if not isinstance(doc, list) or len(doc) != 2:
            raise ValueError("unexpected document shape")

        paragraphs, objects = doc

        if not isinstance(paragraphs, list) or not isinstance(objects, list):
            raise ValueError("unexpected document members")

        paragraphs_total += len(paragraphs)

        for paragraph in paragraphs:
            if not isinstance(paragraph, str):
                raise ValueError("unexpected paragraph")
            ref_total += paragraph.count("[REF]")

        candidates_total += len(objects)

        for obj in objects:
            if not isinstance(obj, list):
                raise ValueError("unexpected object")

            rows_total += len(obj)

            for row in obj:
                if not isinstance(row, list):
                    raise ValueError("unexpected row")

                cells_total += len(row)

                for cell in row:
                    if not isinstance(cell, str):
                        raise ValueError("unexpected cell")

    totals = (
        paragraphs_total,
        ref_total,
        candidates_total,
        rows_total,
        cells_total,
    )

    if totals != (408, 637, 385, 3765, 22700):
        raise ValueError("unexpected totals")


def main():
    with open("in.json", encoding="utf-8") as stream:
        docs = json.load(stream)

    verify_input(docs)

    output_docs = []

    for paragraphs, objects in docs:
        target_set = set()

        for paragraph in paragraphs:
            for match in NUMBER_RE.finditer(paragraph):
                target_set.add(to_decimal(match.group(0)))

        targets = sorted(target_set)
        target_count = len(targets)

        if target_count == 0:
            output_docs.append([])
            continue

        target_index = {
            value: index for index, value in enumerate(targets)
        }

        doc_results = [
            [
                [[0, None] for _ in range(9)]
                for _ in objects
            ]
            for _ in targets
        ]

        for obj_index, obj in enumerate(objects):
            counts = [[0] * target_count for _ in range(9)]
            witnesses = [[None] * target_count for _ in range(9)]

            c0, c1, c2, c3, c4, c5, c6, c7, c8 = counts
            w0, w1, w2, w3, w4, w5, w6, w7, w8 = witnesses

            positions = []

            for r, row in enumerate(obj):
                for c, raw in enumerate(row):
                    match = next(NUMBER_RE.finditer(raw), None)

                    if match is None:
                        continue

                    value = to_decimal(match.group(0))
                    clean = not raw.lstrip().startswith("(")
                    positions.append((r, c, value, clean))

                    target_pos = target_index.get(value)

                    if target_pos is not None:
                        c0[target_pos] += 1
                        witness = (r, c)
                        old = w0[target_pos]

                        if old is None or witness < old:
                            w0[target_pos] = witness

            n = len(positions)

            for i in range(n - 1):
                ri, ci, vi, pi = positions[i]

                for j in range(i + 1, n):
                    rj, cj, vj, pj = positions[j]

                    same_row = ri == rj
                    same_col = ci == cj
                    clean_both = pi and pj

                    total = vi + vj
                    target_pos = target_index.get(total)

                    if target_pos is not None:
                        witness = (ri, ci, rj, cj)

                        c1[target_pos] += 1
                        old = w1[target_pos]
                        if old is None or witness < old:
                            w1[target_pos] = witness

                        if same_row:
                            c2[target_pos] += 1
                            old = w2[target_pos]
                            if old is None or witness < old:
                                w2[target_pos] = witness

                        if same_col:
                            c3[target_pos] += 1
                            old = w3[target_pos]
                            if old is None or witness < old:
                                w3[target_pos] = witness

                            if clean_both:
                                c4[target_pos] += 1
                                old = w4[target_pos]
                                if old is None or witness < old:
                                    w4[target_pos] = witness

                    difference = vi - vj
                    target_pos = target_index.get(difference)

                    if target_pos is not None:
                        witness = (ri, ci, rj, cj)

                        c5[target_pos] += 1
                        old = w5[target_pos]
                        if old is None or witness < old:
                            w5[target_pos] = witness

                        if same_row:
                            c6[target_pos] += 1
                            old = w6[target_pos]
                            if old is None or witness < old:
                                w6[target_pos] = witness

                        if same_col:
                            c7[target_pos] += 1
                            old = w7[target_pos]
                            if old is None or witness < old:
                                w7[target_pos] = witness

                            if clean_both:
                                c8[target_pos] += 1
                                old = w8[target_pos]
                                if old is None or witness < old:
                                    w8[target_pos] = witness

                    difference = vj - vi
                    target_pos = target_index.get(difference)

                    if target_pos is not None:
                        witness = (rj, cj, ri, ci)

                        c5[target_pos] += 1
                        old = w5[target_pos]
                        if old is None or witness < old:
                            w5[target_pos] = witness

                        if same_row:
                            c6[target_pos] += 1
                            old = w6[target_pos]
                            if old is None or witness < old:
                                w6[target_pos] = witness

                        if same_col:
                            c7[target_pos] += 1
                            old = w7[target_pos]
                            if old is None or witness < old:
                                w7[target_pos] = witness

                            if clean_both:
                                c8[target_pos] += 1
                                old = w8[target_pos]
                                if old is None or witness < old:
                                    w8[target_pos] = witness

            for target_pos in range(target_count):
                entries = doc_results[target_pos][obj_index]

                for category in range(9):
                    count = counts[category][target_pos]

                    if count:
                        entries[category] = [
                            count,
                            list(witnesses[category][target_pos]),
                        ]

        output_docs.append(doc_results)

    with open("cues.json", "x", encoding="utf-8") as stream:
        json.dump(
            output_docs,
            stream,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        )


if __name__ == "__main__":
    main()
