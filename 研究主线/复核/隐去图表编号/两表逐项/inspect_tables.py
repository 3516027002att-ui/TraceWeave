#!/usr/bin/env python3
import json
import re
import xml.etree.ElementTree as ET
from decimal import Decimal, localcontext, ROUND_HALF_UP
from fractions import Fraction

SOURCE = "i3.xml"
OUTPUT = "report.json"

OUTCOMES = (
    {
        "key": "initial_level",
        "table5_group": "Initial level",
        "table4_outcome": "Initial level of self-esteem",
    },
    {
        "key": "rate_of_change",
        "table5_group": "Rate of change",
        "table4_outcome": "Rate of change in self-esteem",
    },
)

PATH_A = "Subjective exclusion → Perceived income inequality"
TABLE5_EXCLUSION_SELF = "Subjective exclusion → Self-esteem"
TABLE5_MEDIATOR_SELF = "Perceived income inequality → Self-esteem"


def local_name(tag):
    return tag.rsplit("}", 1)[-1]


def norm_ws(text):
    return " ".join(text.split())


def frac_string(value):
    return f"{value.numerator}/{value.denominator}"


def decimal_approx(value, places=18):
    quantum = Decimal(1).scaleb(-places)
    with localcontext() as ctx:
        ctx.prec = 80
        quotient = Decimal(value.numerator) / Decimal(value.denominator)
        rounded = quotient.quantize(quantum, rounding=ROUND_HALF_UP)
    text = format(rounded, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    if text in ("", "-0"):
        text = "0"
    return text


def num_obj(value):
    return {"rational": frac_string(value), "decimal": decimal_approx(value)}


def parse_fraction(text):
    value = text.strip()
    if value.startswith("+."):
        value = "+0" + value[1:]
    elif value.startswith("-."):
        value = "-0" + value[1:]
    elif value.startswith("."):
        value = "0" + value
    if value.startswith("+"):
        value = value[1:]
    return Fraction(value)


def decimal_places(text):
    value = text.strip()
    if value[:1] in ("+", "-"):
        value = value[1:]
    if "." not in value:
        return 0
    return len(value.split(".", 1)[1])


def split_coefficient(raw):
    parts = re.split(r"[\(（]", raw, maxsplit=1)
    coefficient = parts[0].strip()
    parenthetical = None
    if len(parts) == 2:
        tail = parts[1]
        closing = re.search(r"[\)）]", tail)
        parenthetical = (tail[:closing.start()] if closing else tail).strip()
    if coefficient == "":
        coefficient = None
    return coefficient, parenthetical


def make_item(table_id, raw, row_index, origin_row, cell_index, logical_col, header_raw):
    coefficient, parenthetical = split_coefficient(raw)
    item = {
        "table_id": table_id,
        "row_index": row_index,
        "origin_row": origin_row,
        "cell_index": cell_index,
        "logical_col": logical_col,
        "header_raw": header_raw,
        "raw": raw,
        "extracted_raw": coefficient,
        "parenthetical_raw": parenthetical,
        "decimal_places": None,
        "point": None,
        "half_unit": None,
        "interval": None,
    }
    if coefficient is not None:
        point = parse_fraction(coefficient)
        places = decimal_places(coefficient)
        half_unit = Fraction(1, 2 * (10 ** places))
        item["decimal_places"] = places
        item["point"] = num_obj(point)
        item["half_unit"] = num_obj(half_unit)
        item["interval"] = {
            "left": num_obj(point - half_unit),
            "right": num_obj(point + half_unit),
        }
    return item


def cell_desc(row_index, cell):
    return {
        "row_index": row_index,
        "origin_row": cell["origin_row"],
        "cell_index": cell["origin_cell_index"],
        "logical_col": cell["logical_col"],
        "rowspan": cell["rowspan"],
        "colspan": cell["colspan"],
        "raw": cell["text"],
        "normalized": norm_ws(cell["text"]),
    }


def parse_table(table_wrap, table_index):
    table_id = table_wrap.get("id", "")
    label_raw = ""
    caption_raw = ""
    label_el = None
    caption_el = None
    for element in table_wrap.iter():
        lname = local_name(element.tag)
        if label_el is None and lname == "label":
            label_el = element
        if caption_el is None and lname == "caption":
            caption_el = element
    if label_el is not None:
        label_raw = "".join(label_el.itertext())
    if caption_el is not None:
        caption_raw = "".join(caption_el.itertext())

    trs = [element for element in table_wrap.iter() if local_name(element.tag) == "tr"]
    row_count = len(trs)
    grid = [dict() for _ in range(row_count)]
    rows = []

    for row_index, tr in enumerate(trs, start=1):
        raw_cells = [
            child
            for child in list(tr)
            if local_name(child.tag) in ("th", "td")
        ]
        col = 1
        cells = []
        for cell_index, cell in enumerate(raw_cells, start=1):
            while col in grid[row_index - 1]:
                col += 1
            rowspan_attr = cell.get("rowspan")
            colspan_attr = cell.get("colspan")
            rowspan = int(rowspan_attr) if rowspan_attr and rowspan_attr.strip() else 1
            colspan = int(colspan_attr) if colspan_attr and colspan_attr.strip() else 1
            raw_text = "".join(cell.itertext())
            lname = local_name(cell.tag)
            entry = {
                "cell_index": cell_index,
                "logical_col": col,
                "tag": lname,
                "rowspan": rowspan,
                "colspan": colspan,
                "rowspan_attr": rowspan_attr,
                "colspan_attr": colspan_attr,
                "text": raw_text,
            }
            cells.append(entry)

            last_row = min(row_count, row_index + rowspan - 1)
            for covered_row in range(row_index, last_row + 1):
                for covered_col in range(col, col + colspan):
                    if covered_col in grid[covered_row - 1]:
                        raise ValueError(
                            f"overlapping cell in {table_id} row {covered_row} col {covered_col}"
                        )
                    grid[covered_row - 1][covered_col] = {
                        "logical_col": covered_col,
                        "origin_logical_col": col,
                        "text": raw_text,
                        "tag": lname,
                        "rowspan": rowspan,
                        "colspan": colspan,
                        "origin_row": row_index,
                        "origin_cell_index": cell_index,
                    }
            col += colspan
        rows.append({"row_index": row_index, "cells": cells})

    grid_rows = []
    for row_index, occupancy in enumerate(grid, start=1):
        cells = []
        for col in sorted(occupancy):
            entry = occupancy[col]
            cells.append(
                {
                    "logical_col": col,
                    "origin_logical_col": entry["origin_logical_col"],
                    "text": entry["text"],
                    "origin_row": entry["origin_row"],
                    "origin_cell_index": entry["origin_cell_index"],
                    "rowspan": entry["rowspan"],
                    "colspan": entry["colspan"],
                }
            )
        grid_rows.append({"row_index": row_index, "cells": cells})

    return {
        "table_index": table_index,
        "id": table_id,
        "label_raw": label_raw,
        "label": norm_ws(label_raw),
        "caption_raw": caption_raw,
        "caption": norm_ws(caption_raw),
        "row_count": row_count,
        "rows": rows,
        "expanded_grid": grid_rows,
    }


def effective_cells(row):
    seen = set()
    cells = []
    for cell in row["cells"]:
        key = (cell["origin_row"], cell["origin_cell_index"])
        if key in seen:
            continue
        seen.add(key)
        cells.append(cell)
    cells.sort(key=lambda cell: cell["logical_col"])
    return cells


def header_desc(row_index, cell):
    desc = cell_desc(row_index, cell)
    desc["logical_col"] = cell["logical_col"]
    return desc


def find_one(rows, predicate, description):
    matches = [row for row in rows if predicate(row)]
    if len(matches) != 1:
        raise ValueError(f"{description}: expected exactly 1 row, got {len(matches)}")
    return matches[0]


def build_table4(table):
    table_id = table["id"]
    grid = table["expanded_grid"]
    header_row = grid[0]
    header_cells = {cell["logical_col"]: cell for cell in effective_cells(header_row)}
    if 2 not in header_cells:
        raise ValueError("table 4: missing second column header")
    second_header = header_cells[2]
    header_text = second_header["text"]

    rows = []
    for row in grid[1:]:
        cells = {cell["logical_col"]: cell for cell in effective_cells(row)}
        if 1 not in cells or 2 not in cells:
            raise ValueError(f"table 4 row {row['row_index']}: missing path or coefficient column")
        path_cell = cells[1]
        coefficient_cell = cells[2]
        rows.append(
            {
                "row_index": row["row_index"],
                "path": cell_desc(row["row_index"], path_cell),
                "coefficient": make_item(
                    table_id,
                    coefficient_cell["text"],
                    row["row_index"],
                    coefficient_cell["origin_row"],
                    coefficient_cell["origin_cell_index"],
                    2,
                    header_text,
                ),
            }
        )

    return {
        "id": table_id,
        "label_raw": table["label_raw"],
        "caption_raw": table["caption_raw"],
        "header_row_index": 1,
        "used_column": {
            "logical_col": 2,
            "header": header_desc(1, second_header),
        },
        "rows": rows,
    }


def build_table5(table):
    table_id = table["id"]
    grid = table["expanded_grid"]
    header_row_index = None
    column_map = None
    headers = None

    for row in grid:
        cells = effective_cells(row)
        direct_cells = [cell for cell in cells if norm_ws(cell["text"]) == "Direct effects"]
        indirect_cells = [cell for cell in cells if norm_ws(cell["text"]) == "Indirect effects"]
        total_cells = [cell for cell in cells if norm_ws(cell["text"]) == "Total effects"]
        percent_cells = [
            cell
            for cell in cells
            if norm_ws(cell["text"]).startswith("Indirect effect (%)")
        ]
        if direct_cells and indirect_cells and total_cells and percent_cells:
            header_row_index = row["row_index"]
            direct_cell = direct_cells[0]
            indirect_cell = indirect_cells[0]
            total_cell = total_cells[0]
            percent_cell = percent_cells[0]
            column_map = {
                "direct_effects": {
                    "logical_col": direct_cell["logical_col"],
                    "header": header_desc(header_row_index, direct_cell),
                },
                "indirect_effects": {
                    "logical_col": indirect_cell["logical_col"],
                    "header": header_desc(header_row_index, indirect_cell),
                },
                "total_effects": {
                    "logical_col": total_cell["logical_col"],
                    "header": header_desc(header_row_index, total_cell),
                },
                "indirect_effect_pct": {
                    "logical_col": percent_cell["logical_col"],
                    "header": header_desc(header_row_index, percent_cell),
                },
            }
            headers = [header_desc(header_row_index, cell) for cell in cells]
            break

    if header_row_index is None:
        raise ValueError("table 5: required headers not found")

    direct_col = column_map["direct_effects"]["logical_col"]
    value_keys = (
        "direct_effects",
        "indirect_effects",
        "total_effects",
        "indirect_effect_pct",
    )
    rows = []

    for row in grid:
        if row["row_index"] <= header_row_index:
            continue
        cells = effective_cells(row)
        by_col = {cell["logical_col"]: cell for cell in cells}
        variable_cells = [cell for cell in cells if cell["logical_col"] < direct_col]
        if not variable_cells:
            raise ValueError(f"table 5 row {row['row_index']}: missing variable cell")
        if len(variable_cells) == 1:
            group_cell = None
            path_cell = variable_cells[0]
        else:
            group_cell = variable_cells[0]
            path_cell = variable_cells[-1]

        values = {}
        for key in value_keys:
            col = column_map[key]["logical_col"]
            cell = by_col.get(col)
            if cell is None:
                raise ValueError(
                    f"table 5 row {row['row_index']}: missing value column {col}"
                )
            values[key] = make_item(
                table_id,
                cell["text"],
                row["row_index"],
                cell["origin_row"],
                cell["origin_cell_index"],
                col,
                column_map[key]["header"]["raw"],
            )

        rows.append(
            {
                "row_index": row["row_index"],
                "group_label": (
                    cell_desc(row["row_index"], group_cell)
                    if group_cell is not None
                    else None
                ),
                "path": cell_desc(row["row_index"], path_cell),
                "values": values,
            }
        )

    return {
        "id": table_id,
        "label_raw": table["label_raw"],
        "caption_raw": table["caption_raw"],
        "header_row_index": header_row_index,
        "headers": headers,
        "column_map": column_map,
        "rows": rows,
    }


def row_for_table4(rows, path_text, description):
    return find_one(
        rows,
        lambda row: row["path"]["normalized"] == path_text,
        description,
    )


def row_for_table5(rows, group_text, path_text, description):
    def matches(row):
        group = row["group_label"]["normalized"] if row["group_label"] else None
        return group == group_text and row["path"]["normalized"] == path_text

    return find_one(rows, matches, description)


def require_point(item, label):
    if item is None or item["point"] is None:
        raise ValueError(f"{label}: missing numeric point")
    return Fraction(item["point"]["rational"])


def require_interval(item, label):
    if item is None or item["interval"] is None:
        raise ValueError(f"{label}: missing interval")
    return (
        Fraction(item["interval"]["left"]["rational"]),
        Fraction(item["interval"]["right"]["rational"]),
    )


def interval_report(interval):
    if interval is None:
        return None
    return {
        "left": num_obj(interval[0]),
        "right": num_obj(interval[1]),
    }


def interval_add(left, right):
    return (left[0] + right[0], left[1] + right[1])


def interval_mul(left, right):
    products = [
        left[0] * right[0],
        left[0] * right[1],
        left[1] * right[0],
        left[1] * right[1],
    ]
    return (min(products), max(products))


def interval_mul_const(interval, constant):
    products = [interval[0] * constant, interval[1] * constant]
    return (min(products), max(products))


def interval_div(numerator, denominator):
    if denominator[0] <= 0 <= denominator[1]:
        raise ZeroDivisionError("interval denominator contains zero")
    quotients = [
        numerator[0] / denominator[0],
        numerator[0] / denominator[1],
        numerator[1] / denominator[0],
        numerator[1] / denominator[1],
    ]
    return (min(quotients), max(quotients))


def interval_intersection(left, right):
    low = max(left[0], right[0])
    high = min(left[1], right[1])
    if low <= high:
        return (low, high)
    return None


def round_half_up(value, places):
    scale = 10 ** places
    sign = -1 if value < 0 else 1
    scaled_abs = abs(value) * scale
    integer_part = scaled_abs.numerator // scaled_abs.denominator
    remainder = scaled_abs - integer_part
    if remainder >= Fraction(1, 2):
        integer_part += 1
    return Fraction(sign * integer_part, scale)


def fixed_decimal(value, places):
    value = round_half_up(value, places)
    scale = 10 ** places
    sign = "-" if value < 0 else ""
    scaled_abs = abs(value) * scale
    if scaled_abs.denominator != 1:
        raise ValueError("rounded value does not have the requested decimal places")
    integer_scaled = scaled_abs.numerator
    integer_part = integer_scaled // scale
    fractional_part = integer_scaled % scale
    if places == 0:
        body = str(integer_part)
    else:
        body = f"{integer_part}.{fractional_part:0{places}d}"
    if sign == "-" and integer_scaled != 0:
        return "-" + body
    return body


def point_estimate(expression, point, propagated, inputs):
    separate = {}
    for name, item in inputs.items():
        separate[name] = {
            "table_id": item["table_id"],
            "row_index": item["row_index"],
            "origin_row": item["origin_row"],
            "cell_index": item["cell_index"],
            "logical_col": item["logical_col"],
            "raw": item["raw"],
            "extracted_raw": item["extracted_raw"],
            "parenthetical_raw": item["parenthetical_raw"],
            "point": item["point"],
            "half_unit": item["half_unit"],
            "interval": item["interval"],
        }
    return {
        "expression": expression,
        "point": num_obj(point),
        "separate_input_errors": separate,
        "propagated_interval": interval_report(propagated),
    }


def raw_equal(left, right):
    return left["extracted_raw"] == right["extracted_raw"]


def point_equal(left, right):
    return Fraction(left["point"]["rational"]) == Fraction(right["point"]["rational"])


def make_check(check_id, lhs_expression, lhs_interval, rhs_expression, rhs_interval):
    intersection = interval_intersection(lhs_interval, rhs_interval)
    return {
        "id": check_id,
        "lhs_expression": lhs_expression,
        "rhs_expression": rhs_expression,
        "lhs_interval": interval_report(lhs_interval),
        "rhs_interval": interval_report(rhs_interval),
        "intersection": interval_report(intersection),
        "intersection_nonempty": intersection is not None,
    }


def main():
    tree = ET.parse(SOURCE)
    root = tree.getroot()

    bodies = [element for element in root.iter() if local_name(element.tag) == "body"]
    if not bodies:
        raise ValueError("body element not found")
    body = bodies[0]

    table_wraps = [
        element for element in body.iter() if local_name(element.tag) == "table-wrap"
    ]
    tables = [
        parse_table(table_wrap, table_index)
        for table_index, table_wrap in enumerate(table_wraps, start=1)
    ]

    table4_matches = [table for table in tables if table["id"].endswith(".t004")]
    table5_matches = [table for table in tables if table["id"].endswith(".t005")]
    if len(table4_matches) != 1:
        raise ValueError(f"table .t004: expected 1, got {len(table4_matches)}")
    if len(table5_matches) != 1:
        raise ValueError(f"table .t005: expected 1, got {len(table5_matches)}")

    table4_source = table4_matches[0]
    table5_source = table5_matches[0]
    table4_data = build_table4(table4_source)
    table5_data = build_table5(table5_source)

    relevant_table4 = []
    relevant_table5 = []

    table4_paths = {PATH_A}
    table5_group_names = {outcome["table5_group"] for outcome in OUTCOMES}
    table5_paths = {TABLE5_EXCLUSION_SELF, TABLE5_MEDIATOR_SELF}
    for outcome in OUTCOMES:
        table4_paths.add(f"Subjective exclusion → {outcome['table4_outcome']}")
        table4_paths.add(f"Perceived income inequality → {outcome['table4_outcome']}")
    for row in table4_data["rows"]:
        if row["path"]["normalized"] in table4_paths:
            relevant_table4.append(row)
    for row in table5_data["rows"]:
        if row["group_label"] is None:
            if row["path"]["normalized"] == PATH_A:
                relevant_table5.append(row)
        else:
            if (
                row["group_label"]["normalized"] in table5_group_names
                and row["path"]["normalized"] in table5_paths
            ):
                relevant_table5.append(row)

    selected_paths = []
    calculations = []

    for outcome in OUTCOMES:
        group_text = outcome["table5_group"]
        table4_outcome = outcome["table4_outcome"]

        table4_a_row = row_for_table4(
            table4_data["rows"], PATH_A, "table 4 A row"
        )
        table4_b_row = row_for_table4(
            table4_data["rows"],
            f"Perceived income inequality → {table4_outcome}",
            f"table 4 B row ({outcome['key']})",
        )
        table4_direct_row = row_for_table4(
            table4_data["rows"],
            f"Subjective exclusion → {table4_outcome}",
            f"table 4 direct row ({outcome['key']})",
        )
        table5_a_row = row_for_table5(
            table5_data["rows"], None, PATH_A, "table 5 a row"
        )
        table5_direct_row = row_for_table5(
            table5_data["rows"],
            group_text,
            TABLE5_EXCLUSION_SELF,
            f"table 5 direct row ({outcome['key']})",
        )
        table5_mediator_row = row_for_table5(
            table5_data["rows"],
            group_text,
            TABLE5_MEDIATOR_SELF,
            f"table 5 mediator row ({outcome['key']})",
        )

        item_a = table4_a_row["coefficient"]
        item_b = table4_b_row["coefficient"]
        item_table4_direct = table4_direct_row["coefficient"]
        item_table5_a_direct = table5_a_row["values"]["direct_effects"]
        item_d = table5_direct_row["values"]["direct_effects"]
        item_i = table5_direct_row["values"]["indirect_effects"]
        item_t = table5_direct_row["values"]["total_effects"]
        item_p = table5_direct_row["values"]["indirect_effect_pct"]
        item_table5_mediator_direct = table5_mediator_row["values"]["direct_effects"]

        selected_path = {
            "path_id": outcome["key"],
            "table5_group_label_raw": group_text,
            "table4_outcome_label_raw": table4_outcome,
            "table5_outcome_group": table5_direct_row["group_label"],
            "table5_exclusion_path": table5_direct_row["path"],
            "table5_mediator_path": table5_mediator_row["path"],
            "table4_A": item_a,
            "table4_B": item_b,
            "table4_direct": item_table4_direct,
            "table5_a_direct": item_table5_a_direct,
            "table5_D": item_d,
            "table5_I": item_i,
            "table5_T": item_t,
            "table5_P": item_p,
            "table5_mediator_direct": item_table5_mediator_direct,
            "checks": {
                "table4_A_vs_table5_a_direct": {
                    "point_equal": point_equal(item_a, item_table5_a_direct),
                    "extracted_raw_equal": raw_equal(item_a, item_table5_a_direct),
                },
                "table4_B_vs_table5_mediator_direct": {
                    "point_equal": point_equal(item_b, item_table5_mediator_direct),
                    "extracted_raw_equal": raw_equal(item_b, item_table5_mediator_direct),
                },
                "table4_direct_vs_table5_D": {
                    "point_equal": point_equal(item_table4_direct, item_d),
                    "extracted_raw_equal": raw_equal(item_table4_direct, item_d),
                },
            },
        }
        selected_paths.append(selected_path)

        p_a = require_point(item_a, f"{outcome['key']} A")
        p_b = require_point(item_b, f"{outcome['key']} B")
        p_d = require_point(item_d, f"{outcome['key']} D")
        p_i = require_point(item_i, f"{outcome['key']} I")
        p_t = require_point(item_t, f"{outcome['key']} T")
        p_p = require_point(item_p, f"{outcome['key']} P")

        iv_a = require_interval(item_a, f"{outcome['key']} A")
        iv_b = require_interval(item_b, f"{outcome['key']} B")
        iv_d = require_interval(item_d, f"{outcome['key']} D")
        iv_i = require_interval(item_i, f"{outcome['key']} I")
        iv_t = require_interval(item_t, f"{outcome['key']} T")
        iv_p = require_interval(item_p, f"{outcome['key']} P")

        point_ab = p_a * p_b
        iv_ab = interval_mul(iv_a, iv_b)
        point_di = p_d + p_i
        iv_di = interval_add(iv_d, iv_i)
        point_it = p_i / p_t * 100
        iv_it = interval_mul_const(interval_div(iv_i, iv_t), Fraction(100))
        iv_100abt = interval_div(
            interval_mul_const(iv_ab, Fraction(100)),
            iv_t,
        )
        p_over_100 = interval_mul_const(iv_p, Fraction(1, 100))
        one_minus_p_over_100 = (
            Fraction(1) - p_over_100[1],
            Fraction(1) - p_over_100[0],
        )
        iv_t_one_minus_p = interval_mul(iv_t, one_minus_p_over_100)

        interval_checks = [
            make_check("A*B_vs_I", "A*B", iv_ab, "I", iv_i),
            make_check("D+I_vs_T", "D+I", iv_di, "T", iv_t),
            make_check("I/T*100_vs_P", "I/T*100", iv_it, "P", iv_p),
            make_check("100*A*B/T_vs_P", "100*A*B/T", iv_100abt, "P", iv_p),
            make_check(
                "T*(1-P/100)_vs_D",
                "T*(1-P/100)",
                iv_t_one_minus_p,
                "D",
                iv_d,
            ),
        ]

        percentage_places = item_p["decimal_places"]
        ratio_from_printed = p_i / p_t * 100
        rounded_ratio = round_half_up(ratio_from_printed, percentage_places)
        rounded_decimal = fixed_decimal(rounded_ratio, percentage_places)
        printed_percentage_check = {
            "assumption": "percentage computed directly from printed I and T",
            "I_extracted_raw": item_i["extracted_raw"],
            "T_extracted_raw": item_t["extracted_raw"],
            "I_point": item_i["point"],
            "T_point": item_t["point"],
            "unrounded_I_over_T_times_100": num_obj(ratio_from_printed),
            "percentage_decimal_places": percentage_places,
            "rounding_mode": "half_up",
            "rounded_to_percentage_places": {
                "rational": frac_string(rounded_ratio),
                "decimal": rounded_decimal,
            },
            "printed_P": {
                "raw": item_p["raw"],
                "extracted_raw": item_p["extracted_raw"],
                "point": item_p["point"],
            },
            "matches_printed_P": rounded_ratio == p_p,
        }

        calculations.append(
            {
                "path_id": outcome["key"],
                "point_estimates": {
                    "A*B": point_estimate(
                        "A*B",
                        point_ab,
                        iv_ab,
                        {"A": item_a, "B": item_b},
                    ),
                    "D+I": point_estimate(
                        "D+I",
                        point_di,
                        iv_di,
                        {"D": item_d, "I": item_i},
                    ),
                    "I/T*100": point_estimate(
                        "I/T*100",
                        point_it,
                        iv_it,
                        {"I": item_i, "T": item_t},
                    ),
                },
                "interval_checks": interval_checks,
                "printed_IT_percentage_check": printed_percentage_check,
            }
        )

    table4_data["rows"] = relevant_table4
    table5_data["rows"] = relevant_table5

    table5_value_keys = (
        "direct_effects",
        "indirect_effects",
        "total_effects",
        "indirect_effect_pct",
    )
    table5_blank_values = sum(
        1
        for row in table5_data["rows"]
        for key in table5_value_keys
        if row["values"][key]["point"] is None
    )
    extracted_numeric_items = sum(
        1
        for row in table4_data["rows"]
        if row["coefficient"]["point"] is not None
    ) + sum(
        1
        for row in table5_data["rows"]
        for key in table5_value_keys
        if row["values"][key]["point"] is not None
    )
    counts = {
        "tables": len(tables),
        "table_rows": sum(table["row_count"] for table in tables),
        "table_cells": sum(
            len(row["cells"]) for table in tables for row in table["rows"]
        ),
        "table4_data_rows": len(table4_data["rows"]),
        "table5_data_rows": len(table5_data["rows"]),
        "table5_blank_values": table5_blank_values,
        "extracted_numeric_items": extracted_numeric_items,
        "selected_paths": len(selected_paths),
        "point_estimates": sum(
            len(calculation["point_estimates"]) for calculation in calculations
        ),
        "interval_checks": sum(
            len(calculation["interval_checks"]) for calculation in calculations
        ),
        "printed_percentage_checks": len(calculations),
    }

    report = {
        "source_file": SOURCE,
        "tables": tables,
        "table4": table4_data,
        "table5": table5_data,
        "selected_paths": selected_paths,
        "calculations": calculations,
        "counts": counts,
    }

    with open(OUTPUT, "x", encoding="utf-8", newline="\n") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    print(json.dumps(counts, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
