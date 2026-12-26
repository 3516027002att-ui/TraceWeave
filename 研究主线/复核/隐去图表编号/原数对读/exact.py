import json
import re
from decimal import Decimal, InvalidOperation

NUM_RE = re.compile(
    r"(?<![A-Za-z0-9_.])(?:[+-]?(?:[0-9]+\.[0-9]+|\.[0-9]+|[0-9]+))(?![A-Za-z0-9_]|\.[0-9])"
)

PHRASES = (
    "Double ML",
    "Partialling-out Lasso",
    "overall gender effect",
    "parental dependency",
    "far more important",
    "less important",
)


def get_table(container):
    first = container[0]
    if isinstance(first, list) and first and isinstance(first[0], list):
        return first
    return container


def parse_decimal(value):
    if not isinstance(value, str):
        value = str(value)
    try:
        number = Decimal(value.strip())
    except InvalidOperation:
        return None
    if not number.is_finite():
        return None
    return number


def main():
    with open("data.json", "r", encoding="utf-8") as handle:
        data = json.load(handle)
    with open("tables.json", "r", encoding="utf-8") as handle:
        tables = json.load(handle, parse_float=str, parse_int=str)

    paragraphs = data["p"]

    candidates_by_abs = {}
    for table_name in ("S4", "S5"):
        table = get_table(tables[table_name])
        header = table[0]
        for row_no, row in enumerate(table[1:], start=1):
            for col in (2, 3, 4, 5):
                cell = row[col]
                number = parse_decimal(cell)
                if number is None:
                    continue
                key = number.copy_abs()
                candidates_by_abs.setdefault(key, []).append(
                    [
                        table_name,
                        row_no,
                        str(header[col]),
                        cell if isinstance(cell, str) else str(cell),
                    ]
                )

    empty_candidates = []

    with open("result.json", "x", encoding="utf-8") as out:
        out.write('{"numbers":[')
        first = True
        number_count = 0

        for p_index, text in enumerate(paragraphs):
            for match in NUM_RE.finditer(text):
                original = match.group(0)
                key = Decimal(original).copy_abs()
                cands = candidates_by_abs.get(key, empty_candidates)
                if not first:
                    out.write(",")
                first = False
                json.dump(
                    {
                        "p": p_index,
                        "a": match.start(),
                        "b": match.end(),
                        "s": original,
                        "cands": cands,
                    },
                    out,
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
                number_count += 1

        out.write('],"phrases":[')
        first = True
        phrase_count = 0

        for p_index, text in enumerate(paragraphs):
            found = []
            for phrase in PHRASES:
                start = 0
                phrase_length = len(phrase)
                while True:
                    position = text.find(phrase, start)
                    if position == -1:
                        break
                    found.append((position, position + phrase_length, phrase))
                    start = position + 1
            found.sort(key=lambda item: (item[0], item[1], item[2]))
            for a, b, phrase in found:
                if not first:
                    out.write(",")
                first = False
                json.dump(
                    {"p": p_index, "a": a, "b": b, "s": phrase},
                    out,
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
                phrase_count += 1

        out.write(']}\n')

    print(f"numbers={number_count} phrases={phrase_count}")


if __name__ == "__main__":
    main()
