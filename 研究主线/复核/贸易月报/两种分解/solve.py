#!/usr/bin/env python3
"""Exact interval checks for words.json and annual rows from 2024-12.xlsx."""

import json
import posixpath
import re
import zipfile
import xml.etree.ElementTree as ET
from collections import defaultdict
from fractions import Fraction

WORDS_PATH = "words.json"
XLSX_PATH = "2024-12.xlsx"
OUTPUT_PATH = "output.json"

TARGET_COLS = ("B", "C", "D", "E", "H")
XLSX_COLS = ("B", "C", "D", "E", "F", "G", "H", "I", "J")
TARGET_YEARS = (2023, 2024)
SHEET_NAME = "1"

NS_MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
NS_REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"


class Interval:
    __slots__ = ("lo", "hi", "lo_closed", "hi_closed")

    def __init__(self, lo, hi, lo_closed, hi_closed):
        self.lo = lo
        self.hi = hi
        self.lo_closed = lo_closed
        self.hi_closed = hi_closed


def intersect(a, b):
    if a is None or b is None:
        return None

    if a.lo > b.lo:
        lo, lo_closed = a.lo, a.lo_closed
    elif b.lo > a.lo:
        lo, lo_closed = b.lo, b.lo_closed
    else:
        lo, lo_closed = a.lo, a.lo_closed and b.lo_closed

    if a.hi < b.hi:
        hi, hi_closed = a.hi, a.hi_closed
    elif b.hi < a.hi:
        hi, hi_closed = b.hi, b.hi_closed
    else:
        hi, hi_closed = a.hi, a.hi_closed and b.hi_closed

    if lo < hi or (lo == hi and lo_closed and hi_closed):
        return Interval(lo, hi, lo_closed, hi_closed)
    return None


def add_intervals(a, b):
    return Interval(
        a.lo + b.lo,
        a.hi + b.hi,
        a.lo_closed and b.lo_closed,
        a.hi_closed and b.hi_closed,
    )


def sub_intervals(a, b):
    return Interval(
        a.lo - b.hi,
        a.hi - b.lo,
        a.lo_closed and b.hi_closed,
        a.hi_closed and b.lo_closed,
    )


def value_interval(record):
    raw_amount = str(record.get("amount")).strip().replace(",", "")
    amount = Fraction(raw_amount) * 1000
    lt = bool(record.get("lt"))

    if lt:
        if amount <= 0:
            return None
        magnitude = Interval(Fraction(0), amount, False, False)
    else:
        magnitude = Interval(amount - 50, amount + 50, True, True)

    # Strictly exclude zero and keep only positive magnitudes before applying direction.
    if magnitude.hi <= 0:
        return None
    if magnitude.lo <= 0:
        magnitude = Interval(Fraction(0), magnitude.hi, False, magnitude.hi_closed)

    direction = int(record.get("direction"))
    if direction > 0:
        return magnitude
    if direction < 0:
        return Interval(
            -magnitude.hi,
            -magnitude.lo,
            magnitude.hi_closed,
            magnitude.lo_closed,
        )
    return None


def equation_triplet(x, a, b):
    # Original x=a-b, addition x=a+b, swapped subtraction x=b-a.
    return [
        intersect(x, sub_intervals(a, b)) is not None,
        intersect(x, add_intervals(a, b)) is not None,
        intersect(x, sub_intervals(b, a)) is not None,
    ]


def process_months(data):
    grouped = {month: defaultdict(list) for month in data}
    anomalies = []

    for month, records in data.items():
        if not isinstance(records, list):
            anomalies.append(f"{month}: 记录不是列表")
            continue

        for record in records:
            if not isinstance(record, dict):
                anomalies.append(f"{month}: 存在非对象记录")
                continue
            if record.get("kind") != "M" or record.get("col") not in TARGET_COLS:
                continue

            col = record.get("col")
            quotes = record.get("quotes")
            if (
                not isinstance(quotes, list)
                or not quotes
                or not isinstance(quotes[0], list)
                or not quotes[0]
            ):
                anomalies.append(f"{month}/{col}: 缺少第一条quotes段号")
                continue

            try:
                segment = int(quotes[0][0])
            except (TypeError, ValueError):
                anomalies.append(f"{month}/{col}: 首条quotes段号非整数")
                continue

            if month == "2024-12" and (segment == 5 or segment >= 69):
                continue

            grouped[month][col].append(record)

    months_out = {}
    for month in data:
        by_col = grouped[month]
        missing = [col for col in TARGET_COLS if len(by_col.get(col, ())) == 0]
        repeated = {
            col: len(by_col[col])
            for col in TARGET_COLS
            if len(by_col.get(col, ())) > 1
        }
        if missing or repeated:
            parts = []
            if missing:
                parts.append("缺" + ",".join(missing))
            if repeated:
                parts.append(
                    "多出" + ",".join(f"{c}:{n}" for c, n in repeated.items())
                )
            anomalies.append(f"{month}: " + "; ".join(parts))
            continue

        try:
            intervals = {
                col: value_interval(by_col[col][0]) for col in TARGET_COLS
            }
        except (TypeError, ValueError, ZeroDivisionError) as exc:
            anomalies.append(f"{month}: 金额或方向无效 ({exc})")
            continue

        if any(intervals[col] is None for col in TARGET_COLS):
            anomalies.append(f"{month}: 存在空区间")
            continue

        months_out[month] = {
            "CD": equation_triplet(
                intervals["B"], intervals["C"], intervals["D"]
            ),
            "HE": equation_triplet(
                intervals["B"], intervals["H"], intervals["E"]
            ),
        }

    return months_out, anomalies


def xml_text(element):
    return "".join((node.text or "") for node in element.iter(f"{{{NS_MAIN}}}t"))


def cell_value(cell, shared_strings):
    cell_type = cell.get("t")
    if cell_type == "inlineStr":
        inline = cell.find(f"{{{NS_MAIN}}}is")
        return xml_text(inline) if inline is not None else ""

    value_node = cell.find(f"{{{NS_MAIN}}}v")
    if value_node is None or value_node.text is None:
        return None

    text = value_node.text
    if cell_type == "s":
        return shared_strings[int(text)]
    return text


def find_sheet_path(archive):
    workbook = ET.fromstring(archive.read("xl/workbook.xml"))
    rels_root = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
    relationships = {}
    for rel in rels_root:
        rel_id = rel.get("Id")
        target = rel.get("Target")
        if rel_id is not None and target is not None:
            relationships[rel_id] = target

    sheets = workbook.find(f"{{{NS_MAIN}}}sheets")
    if sheets is None:
        raise ValueError("missing sheets")
    for sheet in sheets:
        if sheet.get("name") == SHEET_NAME:
            rel_id = sheet.get(f"{{{NS_REL}}}id")
            target = relationships[rel_id]
            if target.startswith("/"):
                return target.lstrip("/")
            return posixpath.normpath(posixpath.join("xl", target))
    raise ValueError(f"missing worksheet {SHEET_NAME!r}")


def is_summary_label(value):
    compact = re.sub(r"\s+", "", str(value))
    return compact.casefold() == "jan.-dec."


def read_years():
    with zipfile.ZipFile(XLSX_PATH, "r") as archive:
        names = set(archive.namelist())
        shared_strings = []
        if "xl/sharedStrings.xml" in names:
            ss_root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
            shared_strings = [
                xml_text(si)
                for si in ss_root.findall(f"{{{NS_MAIN}}}si")
            ]

        sheet_path = find_sheet_path(archive)
        sheet_root = ET.fromstring(archive.read(sheet_path))

    rows = {}
    for row in sheet_root.findall(f".//{{{NS_MAIN}}}sheetData/{{{NS_MAIN}}}row"):
        row_number = int(row.get("r"))
        cells = {}
        for cell in row.findall(f"{{{NS_MAIN}}}c"):
            ref = cell.get("r")
            match = re.fullmatch(r"([A-Z]+)(\d+)", ref or "")
            if match is None:
                continue
            column = match.group(1)
            if column not in ("A",) + XLSX_COLS:
                continue
            value = cell_value(cell, shared_strings)
            if value is not None and str(value).strip() != "":
                cells[column] = value
        if cells:
            rows[row_number] = cells

    found = {}
    current_year = None
    for row_number in sorted(rows):
        cells = rows[row_number]
        a_value = cells.get("A")
        if a_value is None:
            continue
        a_text = str(a_value).strip()
        year_match = re.fullmatch(r"(\d{4})", a_text)
        if year_match:
            current_year = int(year_match.group(1))
            continue

        if current_year in TARGET_YEARS and is_summary_label(a_text):
            values = []
            for col in XLSX_COLS:
                if col not in cells:
                    raise ValueError(
                        f"{current_year} 汇总行 {row_number} 缺列 {col}"
                    )
                number = Fraction(str(cells[col]).strip())
                if number.denominator != 1:
                    raise ValueError(
                        f"{current_year} 汇总行 {row_number} 列 {col} 非整数"
                    )
                values.append(number.numerator)
            if current_year in found:
                raise ValueError(f"{current_year} 存在多个 Jan.- Dec. 汇总行")
            found[current_year] = (row_number, values)

    return found


def main():
    with open(WORDS_PATH, "r", encoding="utf-8") as handle:
        data = json.load(handle)

    months_out, anomalies = process_months(data)
    years_out = {}

    try:
        found_years = read_years()
    except Exception as exc:  # keep reporting all other anomalies
        found_years = {}
        anomalies.append(f"xlsx: {type(exc).__name__}: {exc}")

    for year in TARGET_YEARS:
        if year not in found_years:
            anomalies.append(f"xlsx: 缺少年份 {year} 的 Jan.- Dec. 汇总行")
            continue
        row_number, values = found_years[year]
        if len(values) != 9:
            anomalies.append(f"xlsx: {year} 汇总行数值个数不是9")
            continue
        years_out[str(year)] = [row_number] + values

    output = {"months": months_out, "years": years_out}
    with open(OUTPUT_PATH, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(output, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    print(f"成功月数: {len(months_out)}")
    row_text = ", ".join(
        f"{year}: {years_out[str(year)][0]}"
        for year in TARGET_YEARS
        if str(year) in years_out
    )
    print(f"年度行号: {row_text}")
    print("异常: " + ("无" if not anomalies else "; ".join(anomalies)))


if __name__ == "__main__":
    main()
