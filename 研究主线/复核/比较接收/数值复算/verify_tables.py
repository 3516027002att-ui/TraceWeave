import json
import re
from decimal import Decimal
from pathlib import Path

INPUT_FILE = "tables.json"
OUTPUT_FILE = "result.json"
TOLERANCE = Decimal("0.006")
CELL_ORDER = [("Std", "L"), ("Std", "R"), ("Octel", "L"), ("Octel", "R")]
TYPE_ORDER = ["Std", "Octel"]
SIZE_ORDER = ["S", "M", "L"]


def clean_lines(text):
    lines = []
    for raw in text.splitlines():
        s = raw.strip()
        if s.startswith("##"):
            s = s[2:].strip()
        if s:
            lines.append(s)
    return lines


def parse_table47(text, errors):
    lines = clean_lines(text)
    rows = []
    started = False
    for s in lines:
        if not started:
            if s.startswith("side ") and "contrast" in s:
                started = True
            continue
        if s.startswith("P value adjustment"):
            break
        rows.append(s)
    if len(rows) < 8:
        errors.append(f"table 47: expected at least 8 data rows, found {len(rows)}")
    data = {}
    for s in rows[:8]:
        m = re.match(
            r"^(L|R)\s+(Std|Octel)\s+\.\s+([SML])\s*-\s*([SML])\s+(-?\d+(?:\.\d+)?)\b",
            s,
        )
        if not m:
            errors.append(f"table 47: could not parse row: {s}")
            continue
        side, typ, left, right, est_s = m.groups()
        est = Decimal(est_s)
        cell = data.setdefault((typ, side), {})
        pair = {left, right}
        if pair == {"S", "M"}:
            value = est if left == "M" else -est
            if "MS" in cell:
                errors.append(f"table 47: duplicate MS for type {typ}, side {side}")
            cell["MS"] = value
        elif pair == {"M", "L"}:
            value = est if left == "M" else -est
            if "ML" in cell:
                errors.append(f"table 47: duplicate ML for type {typ}, side {side}")
            cell["ML"] = value
        else:
            errors.append(f"table 47: non-adjacent contrast {left} - {right}")

    cells = []
    for typ, side in CELL_ORDER:
        cell = data.get((typ, side), {})
        if "MS" not in cell:
            errors.append(f"table 47: missing MS field for type {typ}, side {side}")
        if "ML" not in cell:
            errors.append(f"table 47: missing ML field for type {typ}, side {side}")
        ms = cell.get("MS")
        ml = cell.get("ML")
        peak = (ms > 0 and ml > 0) if ms is not None and ml is not None else None
        cells.append({"type": typ, "side": side, "MS": ms, "ML": ml, "peak": peak})
    return cells


def compute_averages(cells, errors):
    averages = []
    for typ in TYPE_ORDER:
        group = [c for c in cells if c["type"] == typ]
        ms_values = [c["MS"] for c in group if c["MS"] is not None]
        ml_values = [c["ML"] for c in group if c["ML"] is not None]
        if len(ms_values) != 2:
            errors.append(
                f"averages: expected 2 MS values for type {typ}, found {len(ms_values)}"
            )
            avg_ms = None
        else:
            avg_ms = sum(ms_values, Decimal(0)) / Decimal(2)
        if len(ml_values) != 2:
            errors.append(
                f"averages: expected 2 ML values for type {typ}, found {len(ml_values)}"
            )
            avg_ml = None
        else:
            avg_ml = sum(ml_values, Decimal(0)) / Decimal(2)
        if avg_ms is not None and avg_ml is not None:
            linear = avg_ms - avg_ml
            quadratic = -avg_ms - avg_ml
        else:
            linear = None
            quadratic = None
        averages.append(
            {
                "type": typ,
                "MS": avg_ms,
                "ML": avg_ml,
                "linear": linear,
                "quadratic": quadratic,
            }
        )
    return averages


def compute_differences(averages, errors):
    by_type = {a["type"]: a for a in averages}
    differences = {}
    for key in ("linear", "quadratic"):
        octel = by_type.get("Octel", {}).get(key)
        std = by_type.get("Std", {}).get(key)
        if octel is None or std is None:
            errors.append(f"differences: missing {key} average for Octel or Std")
            differences[key] = None
        else:
            differences[key] = octel - std
    return differences


def compute_pooled(cells, errors):
    ms_values = [c["MS"] for c in cells if c["MS"] is not None]
    ml_values = [c["ML"] for c in cells if c["ML"] is not None]
    if len(ms_values) != 4:
        errors.append(f"pooled: expected 4 MS values, found {len(ms_values)}")
        pooled_ms = None
    else:
        pooled_ms = sum(ms_values, Decimal(0)) / Decimal(4)
    if len(ml_values) != 4:
        errors.append(f"pooled: expected 4 ML values, found {len(ml_values)}")
        pooled_ml = None
    else:
        pooled_ml = sum(ml_values, Decimal(0)) / Decimal(4)
    return {"MS": pooled_ms, "ML": pooled_ml}


def size_difference(left, right, ms, ml):
    values = {"S": Decimal(0), "M": ms, "L": ms - ml}
    return values[left] - values[right]


def close_and_same_sign(computed, printed):
    if computed is None or printed is None:
        return False
    if abs(computed - printed) > TOLERANCE:
        return False
    if printed > 0 and computed <= 0:
        return False
    if printed < 0 and computed >= 0:
        return False
    if printed == 0 and computed != 0:
        return False
    return True


def record_mismatch(errors, table_id, label, computed, printed):
    if computed is None:
        errors.append(f"table {table_id} {label}: computed value unavailable")
    else:
        diff = abs(computed - printed)
        errors.append(
            f"table {table_id} {label}: computed={computed}, printed={printed}, abs_error={diff}"
        )


def parse_contrast_table(text, errors, table_id):
    lines = clean_lines(text)
    if "$contrasts" not in lines:
        errors.append(f"table {table_id}: missing $contrasts section")
        return []
    start = lines.index("$contrasts")
    rows = []
    current_type = None
    for s in lines[start + 1 :]:
        mt = re.match(r"^type\s*=\s*(Std|Octel):?$", s)
        if mt:
            current_type = mt.group(1)
            continue
        m = re.match(r"^([SML])\s*-\s*([SML])\s+(-?\d+(?:\.\d+)?)\b", s)
        if m:
            left, right, est = m.groups()
            rows.append(
                {
                    "type": current_type,
                    "left": left,
                    "right": right,
                    "label": f"{left} - {right}",
                    "estimate": Decimal(est),
                }
            )
    return rows


def check_18(text, ms, ml, errors):
    rows = parse_contrast_table(text, errors, "18")
    observed = {}
    for row in rows:
        key = (row["left"], row["right"])
        if key in observed:
            errors.append(f"table 18: duplicate comparison {row['label']}")
        observed[key] = row["estimate"]
    ok = True
    for left, right in [("S", "M"), ("S", "L"), ("M", "L")]:
        if (left, right) not in observed:
            errors.append(f"table 18: missing comparison {left} - {right}")
            ok = False
            continue
        if ms is None or ml is None:
            errors.append(f"table 18 {left} - {right}: pooled MS/ML unavailable")
            ok = False
            continue
        computed = size_difference(left, right, ms, ml)
        printed = observed[(left, right)]
        if not close_and_same_sign(computed, printed):
            record_mismatch(errors, "18", f"{left} - {right}", computed, printed)
            ok = False
    return ok


def check_28(text, averages, errors):
    rows = parse_contrast_table(text, errors, "28")
    observed = {}
    for row in rows:
        if row["type"] not in TYPE_ORDER:
            errors.append(f"table 28: comparison without type: {row['label']}")
            continue
        key = (row["type"], row["left"], row["right"])
        if key in observed:
            errors.append(
                f"table 28 type {row['type']}: duplicate comparison {row['label']}"
            )
        observed[key] = row["estimate"]
    by_type = {a["type"]: a for a in averages}
    ok = True
    for typ in TYPE_ORDER:
        for left, right in [("S", "M"), ("S", "L"), ("M", "L")]:
            if (typ, left, right) not in observed:
                errors.append(
                    f"table 28 type {typ}: missing comparison {left} - {right}"
                )
                ok = False
                continue
            ms = by_type[typ]["MS"]
            ml = by_type[typ]["ML"]
            if ms is None or ml is None:
                errors.append(
                    f"table 28 type {typ} {left} - {right}: averages unavailable"
                )
                ok = False
                continue
            computed = size_difference(left, right, ms, ml)
            printed = observed[(typ, left, right)]
            if not close_and_same_sign(computed, printed):
                record_mismatch(
                    errors,
                    "28",
                    f"type {typ} {left} - {right}",
                    computed,
                    printed,
                )
                ok = False
    return ok


def check_54(text, averages, errors):
    lines = clean_lines(text)
    current_type = None
    observed = {}
    for s in lines:
        mt = re.match(r"^type\s*=\s*(Std|Octel):?$", s)
        if mt:
            current_type = mt.group(1)
            continue
        m = re.match(r"^(linear|quadratic)\s+(-?\d+(?:\.\d+)?)\b", s)
        if m:
            poly, est = m.groups()
            if current_type is None:
                errors.append(f"table 54: polynomial {poly} without type")
                continue
            key = (current_type, poly)
            if key in observed:
                errors.append(f"table 54 type {current_type}: duplicate {poly}")
            observed[key] = Decimal(est)
    by_type = {a["type"]: a for a in averages}
    ok = True
    for typ in TYPE_ORDER:
        for poly in ("linear", "quadratic"):
            if (typ, poly) not in observed:
                errors.append(f"table 54 type {typ}: missing {poly}")
                ok = False
                continue
            computed = by_type[typ][poly]
            printed = observed[(typ, poly)]
            if not close_and_same_sign(computed, printed):
                record_mismatch(
                    errors, "54", f"type {typ} {poly}", computed, printed
                )
                ok = False
    return ok


def check_57(text, differences, errors):
    lines = clean_lines(text)
    observed = {}
    for s in lines:
        m = re.match(
            r"^(linear|quadratic)\s+(.+?)\s+(-?\d+(?:\.\d+)?)\b", s
        )
        if m:
            poly, label, est = m.groups()
            label = re.sub(r"\s+", " ", label.strip())
            if poly in observed:
                errors.append(f"table 57: duplicate {poly} interaction")
            observed[poly] = {"label": label, "estimate": Decimal(est)}
    ok = True
    for poly in ("linear", "quadratic"):
        if poly not in observed:
            errors.append(f"table 57: missing {poly} interaction")
            ok = False
            continue
        row = observed[poly]
        m = re.match(r"^(Std|Octel)\s*-\s*(Std|Octel)$", row["label"])
        if not m:
            errors.append(
                f"table 57 {poly}: unrecognized contrast label {row['label']}"
            )
            ok = False
            continue
        left, right = m.groups()
        printed = row["estimate"]
        if left == "Octel" and right == "Std":
            pass
        elif left == "Std" and right == "Octel":
            printed = -printed
        else:
            errors.append(
                f"table 57 {poly}: interaction is not Octel - Std: {row['label']}"
            )
            ok = False
            continue
        computed = differences[poly]
        if not close_and_same_sign(computed, printed):
            record_mismatch(errors, "57", poly, computed, printed)
            ok = False
    return ok


def check_61(text, errors):
    lines = clean_lines(text)
    rows = []
    for s in lines:
        m = re.match(
            r"^(?:\d+\s+)?([SML])\s+(Std|Octel)\s+(-?\d+)\s+(-?\d+)$", s
        )
        if m:
            size, typ, c1, c2 = m.groups()
            rows.append(
                {
                    "size": size,
                    "type": typ,
                    "c1": int(c1),
                    "c2": int(c2),
                }
            )
    ok = True
    if len(rows) != 6:
        errors.append(f"table 61: expected 6 coefficient rows, found {len(rows)}")
        ok = False
    seen = set()
    expected_cells = {(size, typ) for size in SIZE_ORDER for typ in TYPE_ORDER}
    for row in rows:
        key = (row["size"], row["type"])
        if key in seen:
            errors.append(
                f"table 61: duplicate cell size {row['size']}, type {row['type']}"
            )
            ok = False
        seen.add(key)
        if key not in expected_cells:
            errors.append(
                f"table 61: unexpected cell size {row['size']}, type {row['type']}"
            )
            ok = False
    for size, typ in sorted(expected_cells - seen):
        errors.append(f"table 61: missing cell size {size}, type {typ}")
        ok = False

    linear_coeff = {"S": -1, "M": 0, "L": 1}
    quad_coeff = {"S": 1, "M": -2, "L": 1}
    actual_c1 = [row["c1"] for row in rows]
    actual_c2 = [row["c2"] for row in rows]
    expected_c1 = []
    expected_c2 = []
    for row in rows:
        direction = 1 if row["type"] == "Octel" else -1
        expected_c1.append(direction * linear_coeff[row["size"]])
        expected_c2.append(direction * quad_coeff[row["size"]])
    if actual_c1 != expected_c1:
        errors.append(
            f"table 61 c.1 vector {actual_c1} != expected {expected_c1}"
        )
        ok = False
    if actual_c2 != expected_c2:
        errors.append(
            f"table 61 c.2 vector {actual_c2} != expected {expected_c2}"
        )
        ok = False
    return ok


def decimal_to_number(value):
    if value is None:
        return None
    return float(value)


def main():
    errors = []
    tables = json.loads(Path(INPUT_FILE).read_text(encoding="utf-8"))

    cells = parse_table47(tables.get("47", ""), errors)
    averages = compute_averages(cells, errors)
    differences = compute_differences(averages, errors)
    pooled = compute_pooled(cells, errors)

    checks = {
        "18": check_18(tables.get("18", ""), pooled["MS"], pooled["ML"], errors),
        "28": check_28(tables.get("28", ""), averages, errors),
        "54": check_54(tables.get("54", ""), averages, errors),
        "57": check_57(tables.get("57", ""), differences, errors),
        "61": check_61(tables.get("61", ""), errors),
    }

    result = {
        "cells": [
            {
                "type": cell["type"],
                "side": cell["side"],
                "MS": decimal_to_number(cell["MS"]),
                "ML": decimal_to_number(cell["ML"]),
                "peak": cell["peak"],
            }
            for cell in cells
        ],
        "averages": [
            {
                "type": avg["type"],
                "MS": decimal_to_number(avg["MS"]),
                "ML": decimal_to_number(avg["ML"]),
                "linear": decimal_to_number(avg["linear"]),
                "quadratic": decimal_to_number(avg["quadratic"]),
            }
            for avg in averages
        ],
        "differences": {
            "linear": decimal_to_number(differences["linear"]),
            "quadratic": decimal_to_number(differences["quadratic"]),
        },
        "pooled": {
            "MS": decimal_to_number(pooled["MS"]),
            "ML": decimal_to_number(pooled["ML"]),
        },
        "checks": checks,
        "errors": errors,
    }

    Path(OUTPUT_FILE).write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("verify_tables.py")
    print("result.json")
    print(len(errors))


if __name__ == "__main__":
    main()
