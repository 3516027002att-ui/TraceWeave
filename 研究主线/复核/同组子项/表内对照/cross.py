#!/usr/bin/env python3
"""Cross-check monthly export/import detail rows in hold.json."""

import json
import re
from collections import defaultdict
from pathlib import Path


FOOTNOTE_RE = re.compile(r"\s*\(\s*\d+\s*\)\s*$")
TOKEN_RE = re.compile(r"[a-z0-9]+")


def is_nonempty(value):
    return value is not None and str(value).strip() != ""


def make_key_and_tokens(title):
    text = str(title).strip()
    while True:
        stripped = FOOTNOTE_RE.sub("", text)
        if stripped == text:
            break
        text = stripped
    tokens = TOKEN_RE.findall(text.lower())
    return tuple(sorted(tokens)), tokens


def read_sheet(sheet):
    """Return non-bold detail records and ignore bold rows as data."""
    records = []
    parent = None
    for row in sheet["rows"]:
        row_no, is_bold, _indent, cells = row
        if row_no <= 10:
            continue
        a_value = cells[0]
        b_value = cells[1]
        if not is_nonempty(a_value) or not is_nonempty(b_value):
            continue
        if is_bold:
            parent = row_no
            continue
        key, tokens = make_key_and_tokens(a_value)
        records.append(
            {
                "key": key,
                "tokens": tokens,
                "row_no": row_no,
                "parent": parent,
                "d_value": cells[3],
            }
        )
    return records


def matching_k(export_d, import_d):
    if type(export_d) is not int or type(import_d) is not int:
        return []
    if export_d == 0 or import_d == 0:
        return []
    if (export_d > 0) != (import_d > 0):
        return []

    # abs(D - 100*k) <= 50.5 is equivalent to abs(D - 100*k) <= 50
    # for integer D and k.  Solve D - 50 <= 100*k <= D + 50.
    lower = max(
        -((-(export_d - 50)) // 100),
        -((-(import_d - 50)) // 100),
    )
    upper = min((export_d + 50) // 100, (import_d + 50) // 100)
    positive = export_d > 0
    result = []
    for k in range(lower, upper + 1):
        if k == 0 or (k > 0) != positive:
            continue
        if (
            abs(export_d - 100 * k) <= 50.5
            and abs(import_d - 100 * k) <= 50.5
        ):
            result.append(k)
    return result


def build_result(data):
    pairs = []
    missing = {}

    for filename in sorted(data):
        workbook = data[filename]
        month = filename[:-5] if filename.endswith(".xlsx") else filename

        exports = read_sheet(workbook["sheets"]["7"])
        imports = read_sheet(workbook["sheets"]["8"])

        exports_by_key = defaultdict(list)
        imports_by_key = defaultdict(list)
        for record in exports:
            exports_by_key[record["key"]].append(record)
        for record in imports:
            imports_by_key[record["key"]].append(record)

        missing_count = 0
        for key in set(exports_by_key) | set(imports_by_key):
            export_rows = exports_by_key.get(key, [])
            import_rows = imports_by_key.get(key, [])
            if len(export_rows) != 1 or len(import_rows) != 1:
                missing_count += 1
                continue

            export_record = export_rows[0]
            import_record = import_rows[0]
            export_d = export_record["d_value"]
            import_d = import_record["d_value"]
            pairs.append(
                [
                    month,
                    export_record["row_no"],
                    import_record["row_no"],
                    export_record["parent"],
                    import_record["parent"],
                    export_record["tokens"] == import_record["tokens"],
                    export_d,
                    import_d,
                    matching_k(export_d, import_d),
                ]
            )

        missing[month] = missing_count

    pairs.sort(key=lambda item: (item[0], item[1]))
    return {"pairs": pairs, "missing": missing}


def main():
    base_dir = Path(__file__).resolve().parent
    input_path = base_dir / "hold.json"
    output_path = base_dir / "result.json"

    with input_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    result = build_result(data)
    with output_path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
