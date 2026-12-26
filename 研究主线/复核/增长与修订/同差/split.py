import json
import math
import re
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
CELLS_PATH = BASE_DIR / "cells.json"
OUTPUT_PATH = BASE_DIR / "split.json"

LINE_NAMES = {
    "44": "Exports",
    "45": "Goods",
    "46": "Services",
    "47": "Imports",
    "48": "Goods",
    "49": "Services",
}
LINE_ORDER = ("44", "45", "46", "47", "48", "49")
QUARTER_RE = re.compile(r"^(?P<quarter>\d{4}Q[1-4])_(?P<version>[23])\.xlsx$")


def to_unit(raw):
    """Convert 0.01 percentage-point units to an integer without changing sign."""
    if raw is None:
        return None, "missing value"
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None, f"non-numeric value {raw!r}"
    if isinstance(raw, float) and not math.isfinite(raw):
        return None, f"non-finite value {raw!r}"
    try:
        scaled = Decimal(str(raw)) * Decimal(100)
    except (InvalidOperation, ValueError):
        return None, f"invalid numeric value {raw!r}"
    if scaled != scaled.to_integral_value():
        return None, f"precision not a multiple of 0.01: {raw!r}"
    return int(scaled), None


def extract_table2(filename, workbook, anomalies):
    def record(kind, detail):
        anomalies.append(
            {"file": filename, "kind": kind, "detail": detail}
        )

    if workbook.get("error"):
        record("workbook_error", str(workbook.get("error")))

    tables = workbook.get("tables") or []
    table2s = [
        table
        for table in tables
        if str(table.get("sheet", "")).strip() == "Table 2"
    ]
    if len(table2s) != 1:
        record("table2_count", len(table2s))
        return [[None, None, None], [None, None, None]]

    hits = {label: [] for label in LINE_ORDER}
    for row in table2s[0].get("rows") or []:
        if isinstance(row, list) and len(row) >= 2:
            label = str(row[1]).strip()
            if label in hits:
                hits[label].append(row)

    values = {}
    for label in LINE_ORDER:
        rows = hits[label]
        if not rows:
            record("missing_line", label)
            values[label] = None
            continue
        if len(rows) > 1:
            record("duplicate_line", f"{label} x{len(rows)}")
        row = rows[0]
        if len(row) < 4:
            record("missing_cell", f"line {label}")
            values[label] = None
            continue
        name = row[2]
        if name != LINE_NAMES[label]:
            record(
                "line_name_mismatch",
                f"line {label}: expected {LINE_NAMES[label]!r}, got {name!r}",
            )
        value, error = to_unit(row[3])
        if error:
            record("bad_value", f"line {label}: {error}")
        values[label] = value

    return [
        [values["44"], values["45"], values["46"]],
        [values["47"], values["48"], values["49"]],
    ]


def difference(new, old):
    result = []
    for i in range(2):
        row = []
        for j in range(3):
            if old[i][j] is None or new[i][j] is None:
                row.append(None)
            else:
                row.append(new[i][j] - old[i][j])
        result.append(row)
    return result


def apply_switch(matrix, g, s):
    result = [row[:] for row in matrix]
    if g:
        result[0][1], result[1][1] = result[1][1], result[0][1]
    if s:
        result[0][2], result[1][2] = result[1][2], result[0][2]
    return result


def residuals(matrix):
    if any(value is None for row in matrix for value in row):
        return [None, None]
    return [row[0] - row[1] - row[2] for row in matrix]


def original_rows_add(matrix):
    # Original cells have half-unit intervals: total ±1/2 and
    # goods + services ±1, so the closed intervals intersect iff |e| <= 3/2.
    # Residuals are integers in 0.01-point units.
    values = residuals(matrix)
    if any(value is None for value in values):
        return False
    return all(2 * abs(value) <= 3 for value in values)


def difference_rows_add(matrix):
    # Difference cells have unit intervals: total ±1 and
    # goods + services ±2, so the closed intervals intersect iff |e| <= 3.
    values = residuals(matrix)
    if any(value is None for value in values):
        return False
    return all(abs(value) <= 3 for value in values)


def build_quarter(old, new):
    diff = difference(new, old)
    switches = []
    for g in (0, 1):
        for s in (0, 1):
            old_switched = apply_switch(old, g, s)
            new_switched = apply_switch(new, g, s)
            diff_switched = apply_switch(diff, g, s)

            old_ok = original_rows_add(old_switched)
            new_ok = original_rows_add(new_switched)
            diff_ok = difference_rows_add(diff_switched)
            possible = [
                old_ok,
                new_ok,
                diff_ok,
                bool(old_ok and new_ok and diff_ok),
            ]
            switches.append(
                {
                    "g": g,
                    "s": s,
                    "residual": [
                        residuals(old_switched),
                        residuals(new_switched),
                        residuals(diff_switched),
                    ],
                    "possible": possible,
                }
            )

    # The two difference-total cells each have a ±1 unit interval.
    # After interchanging them, the two difference intervals intersect
    # iff their centers are at most 2 units apart (closed intervals).
    d0 = diff[0][0]
    d1 = diff[1][0]
    same_total = (
        d0 is not None and d1 is not None and abs(d0 - d1) <= 2
    )

    return {
        "old": old,
        "new": new,
        "diff": diff,
        "switch": switches,
        "same_total": bool(same_total),
    }


def main():
    try:
        data = json.loads(CELLS_PATH.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"failed to read {CELLS_PATH.name}: {exc}", file=sys.stderr)
        return 1

    anomalies = []
    matrices = {}
    files_by_quarter = {}
    for filename, workbook in data.items():
        match = QUARTER_RE.fullmatch(filename)
        if not match:
            anomalies.append(
                {
                    "file": filename,
                    "kind": "filename_format",
                    "detail": "expected YYYYQn_2.xlsx or YYYYQn_3.xlsx",
                }
            )
            continue
        quarter = match.group("quarter")
        version = match.group("version")
        files_by_quarter.setdefault(quarter, {})[version] = filename
        matrices[(quarter, version)] = extract_table2(
            filename, workbook, anomalies
        )

    output = {}
    counts = {}
    for quarter in sorted(files_by_quarter):
        versions = files_by_quarter[quarter]
        if "2" not in versions or "3" not in versions:
            anomalies.append(
                {
                    "file": ",".join(versions.values()) or quarter,
                    "kind": "missing_pair",
                    "detail": f"{quarter} requires both _2 and _3",
                }
            )
            continue
        old = matrices[(quarter, "2")]
        new = matrices[(quarter, "3")]
        result = build_quarter(old, new)
        output[quarter] = result
        counts[quarter] = sum(
            1
            for item in result["switch"]
            if all(item["possible"])
        )

    OUTPUT_PATH.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"files={len(data)}")
    for quarter in sorted(output):
        print(f"{quarter} feasible={counts[quarter]}")
    print(f"anomalies={len(anomalies)}")
    for anomaly in anomalies:
        print(
            "anomaly "
            f"file={anomaly['file']} kind={anomaly['kind']} "
            f"detail={anomaly['detail']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
