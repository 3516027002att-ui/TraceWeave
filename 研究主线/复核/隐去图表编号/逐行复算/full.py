#!/usr/bin/env python
# -*- coding: utf-8 -*-

import itertools
import json
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter


SOURCE_FILE = "i0.xml"
OUTPUT_FILE = "full.json"
PHYSICAL_MIN_MIB = 1650.0

WS_RE = re.compile(r"\s+")
SIGN = r"[+\-\u2212\u2013\u2010\u2011]"
NUMBER_BODY = r"(?:(?:\d+(?:\.\d*)?)|(?:\.\d+))(?:[eE][+\-]?\d+)?"
COEFF_RE = re.compile(
    r"^" + SIGN + r"?" + NUMBER_BODY + r"(?:\s*\*+)?$"
)
PAREN_RE = re.compile(
    r"^\(\s*(" + SIGN + r"?" + NUMBER_BODY + r")\s*\)$"
)
STAT_NAMES = {
    "N",
    "OBS",
    "OBSERVATIONS",
    "R2",
    "R-SQUARED",
    "RSQUARED",
    "ADJR2",
    "ADJUSTEDR2",
    "PSEUDOR2",
    "F",
    "FSTAT",
    "FSTATISTIC",
    "F-STATISTIC",
    "WALD",
    "CHI2",
}


def local_name(tag):
    if "}" in tag:
        return tag.rsplit("}", 1)[1]
    if ":" in tag:
        return tag.rsplit(":", 1)[1]
    return tag


def normalize_ws(text):
    return WS_RE.sub(" ", text).strip()


def cell_text(cell):
    return normalize_ws("".join(cell.itertext()))


def cell_at(cells, index):
    if 0 <= index < len(cells):
        return cells[index]
    return ""


def is_statistical_name(name):
    compact = re.sub(r"\s+", "", name).upper()
    compact = compact.replace("\u00b2", "2").replace("^", "")
    return compact in STAT_NAMES


def available_physical_mib():
    if sys.platform != "win32":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", wintypes.DWORD),
                ("dwMemoryLoad", wintypes.DWORD),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        memory = MEMORYSTATUSEX()
        memory.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        kernel32 = ctypes.windll.kernel32
        kernel32.GlobalMemoryStatusEx.argtypes = [
            ctypes.POINTER(MEMORYSTATUSEX)
        ]
        kernel32.GlobalMemoryStatusEx.restype = wintypes.BOOL
        if not kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)):
            return None
        return memory.ullAvailPhys / (1024.0 * 1024.0)
    except Exception:
        return None


def add_exception(exceptions, exc_type, detail, **extra):
    item = {"type": exc_type, "detail": detail}
    item.update(extra)
    exceptions.append(item)


def table_rows(table_node):
    rows = []
    for child in table_node:
        if local_name(child.tag) != "tbody":
            continue
        for row in child:
            if local_name(row.tag) != "tr":
                continue
            cells = [
                cell_text(cell)
                for cell in row
                if local_name(cell.tag) == "td"
            ]
            rows.append(cells)
    return rows


def extract_table(table_wrap, exceptions):
    table_id = table_wrap.attrib.get("id")
    if not table_id:
        add_exception(
            exceptions,
            "missing_table_wrap_id",
            "table-wrap has no id attribute",
        )
        return {}

    table_node = next(
        (
            node
            for node in table_wrap.iter()
            if local_name(node.tag) == "table"
        ),
        None,
    )
    if table_node is None:
        add_exception(
            exceptions,
            "missing_table_element",
            "table-wrap has no table element",
            table_id=table_id,
        )
        return {}

    rows = table_rows(table_node)
    if not rows:
        return {}

    insur_gate = any(
        row
        and row[0] == "insur"
        and any(
            COEFF_RE.fullmatch(cell_at(row, col))
            for col in range(1, len(row))
        )
        for row in rows
    )
    if not insur_gate:
        return {}

    counts = Counter(row[0] for row in rows if row and row[0])
    coefficient_rows = []
    for index, row in enumerate(rows):
        if not row or not row[0]:
            continue
        name = row[0]
        if counts[name] != 1:
            continue
        if is_statistical_name(name):
            continue
        if index + 1 >= len(rows):
            continue
        next_row = rows[index + 1]
        next_name = next_row[0] if next_row else ""
        if next_name != "":
            continue
        if not any(
            PAREN_RE.fullmatch(cell) for cell in next_row
        ):
            continue
        if not any(
            COEFF_RE.fullmatch(cell_at(row, col))
            for col in range(1, len(row))
        ):
            continue
        coefficient_rows.append((index, row, next_row))

    if not coefficient_rows:
        return {}

    max_cells = max((len(row) for row in rows), default=1)
    column_count = max_cells - 1
    numeric_columns = [
        col
        for col in range(1, column_count + 1)
        if any(
            COEFF_RE.fullmatch(cell_at(row, col))
            for _, row, _ in coefficient_rows
        )
    ]

    table_id_tail = table_id[-4:]
    table_columns = {}
    for col in numeric_columns:
        mapping = {}
        for row_index, row, next_row in coefficient_rows:
            mapping[row[0]] = [
                row_index,
                cell_at(row, col),
                cell_at(next_row, col),
            ]
        table_columns[f"{table_id_tail}:{col}"] = mapping
    return table_columns


def build_pairs(columns):
    keys = sorted(columns)
    pairs = []
    for a, b in itertools.combinations(keys, 2):
        map_a = columns[a]
        map_b = columns[b]
        both = [
            name
            for name in sorted(set(map_a) & set(map_b))
            if map_a[name][1] != "" and map_b[name][1] != ""
        ]
        same = [
            name
            for name in both
            if map_a[name][1] == map_b[name][1]
        ]
        brackets = [
            name
            for name in both
            if map_a[name][2] != ""
            and map_b[name][2] != ""
            and map_a[name][2] == map_b[name][2]
        ]
        missing = sorted(
            (set(map_a) | set(map_b)) - set(both)
        )
        insur_a = map_a.get("insur")
        insur_b = map_b.get("insur")
        has_insur = bool(
            insur_a is not None
            and insur_b is not None
            and insur_a[1] != ""
            and insur_b[1] != ""
        )
        pairs.append(
            {
                "a": a,
                "b": b,
                "has_insur": has_insur,
                "both": both,
                "same": same,
                "brackets": brackets,
                "missing": missing,
            }
        )
    return pairs


def write_result(result):
    payload = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    with open(OUTPUT_FILE, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(payload)


def report(result):
    for item in result.get("exceptions", []):
        print(
            "EXCEPTION " + json.dumps(item, ensure_ascii=False),
            file=sys.stderr,
        )
    print(
        "columns={} pairs={} exceptions={}".format(
            len(result.get("columns", {})),
            len(result.get("pairs", [])),
            len(result.get("exceptions", [])),
        )
    )


def main():
    exceptions = []
    avail = available_physical_mib()
    if avail is not None and avail < PHYSICAL_MIN_MIB:
        result = {
            "columns": {},
            "pairs": [],
            "exceptions": [
                {
                    "type": "physical_memory_below_1650MiB",
                    "detail": f"available_physical_mib={avail:.3f}",
                }
            ],
        }
        write_result(result)
        report(result)
        return 0

    try:
        root = ET.parse(SOURCE_FILE).getroot()
    except Exception as exc:
        result = {
            "columns": {},
            "pairs": [],
            "exceptions": [
                {
                    "type": "xml_parse_error",
                    "detail": f"{type(exc).__name__}: {exc}",
                }
            ],
        }
        write_result(result)
        report(result)
        return 1

    columns = {}
    table_wraps = [
        node
        for node in root.iter()
        if local_name(node.tag) == "table-wrap"
    ]
    for table_wrap in table_wraps:
        table_id = table_wrap.attrib.get("id")
        try:
            table_columns = extract_table(table_wrap, exceptions)
            for key, mapping in table_columns.items():
                if key in columns:
                    add_exception(
                        exceptions,
                        "duplicate_column_key",
                        f"duplicate column key: {key}",
                        table_id=table_id,
                    )
                    continue
                columns[key] = mapping
        except Exception as exc:
            add_exception(
                exceptions,
                "table_extraction_error",
                f"{type(exc).__name__}: {exc}",
                table_id=table_id,
            )

    ordered_columns = {
        key: columns[key] for key in sorted(columns)
    }
    try:
        pairs = build_pairs(ordered_columns)
    except Exception as exc:
        pairs = []
        add_exception(
            exceptions,
            "pair_build_error",
            f"{type(exc).__name__}: {exc}",
        )

    result = {
        "columns": ordered_columns,
        "pairs": pairs,
        "exceptions": exceptions,
    }
    write_result(result)
    report(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
