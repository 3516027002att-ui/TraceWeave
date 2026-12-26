#!/usr/bin/env python
# -*- coding: utf-8 -*-

import itertools
import json
import re
import sys
import time
from collections import Counter
from decimal import Decimal
from xml.parsers import expat


SOURCE_FILE = "i0.xml"
OUTPUT_FILE = "result.json"
MEMORY_LIMIT_MIB = 200.0
PHYSICAL_MIN_MIB = 1700.0
TIME_LIMIT_SECONDS = 720.0
WHITESPACE_RE = re.compile(r"\s+")
NUMBER_RE = re.compile(
    r"^[+\-]?(?:(?:\d+(?:\.\d*)?)|(?:\.\d+))(?:[eE][+\-]?\d+)?$"
)
PAREN_NUMBER_RE = re.compile(
    r"^\(\s*([+\-]?(?:(?:\d+(?:\.\d*)?)|(?:\.\d+))(?:[eE][+\-]?\d+)?)\s*\)$"
)


class Node:
    __slots__ = (
        "tag",
        "attrs",
        "children",
        "content",
        "parent",
        "start_line",
        "end_line",
    )

    def __init__(self, tag, attrs, start_line, parent):
        self.tag = tag
        self.attrs = attrs
        self.children = []
        self.content = []
        self.parent = parent
        self.start_line = start_line
        self.end_line = start_line

    def itertext(self):
        parts = []

        def walk(node):
            for item in node.content:
                if isinstance(item, Node):
                    walk(item)
                else:
                    parts.append(item[1])

        walk(self)
        return "".join(parts)


def lname(tag):
    if ":" in tag:
        return tag.rsplit(":", 1)[1]
    return tag


def normalize_text(text):
    return WHITESPACE_RE.sub(" ", text).strip()


def node_text(node):
    return normalize_text(node.itertext())


def first_text_line(node):
    if node is None:
        return None
    for item in node.content:
        if isinstance(item, Node):
            found = first_text_line(item)
            if found is not None:
                return found
        else:
            line, text = item
            if text.strip():
                return line
    return None


def parse_xml_bytes(data):
    parser = expat.ParserCreate()
    holder = []
    stack = []

    def start_element(name, attrs):
        parent = stack[-1] if stack else None
        node = Node(name, attrs, parser.CurrentLineNumber, parent)
        if parent is None:
            holder.append(node)
        else:
            parent.children.append(node)
            parent.content.append(node)
        stack.append(node)

    def end_element(name):
        if stack:
            node = stack.pop()
            node.end_line = parser.CurrentLineNumber

    def character_data(data):
        if stack:
            stack[-1].content.append((parser.CurrentLineNumber, data))

    parser.StartElementHandler = start_element
    parser.EndElementHandler = end_element
    parser.CharacterDataHandler = character_data
    parser.Parse(data, True)
    if not holder:
        raise ValueError("XML document has no root element")
    return holder[0]


def descendants(node, tag=None):
    for child in node.children:
        if tag is None or lname(child.tag) == tag:
            yield child
        for sub in descendants(child, tag):
            yield sub


def first_descendant(node, tag):
    for item in descendants(node, tag):
        return item
    return None


def add_exception(exceptions, exception_type, detail, **extra):
    item = {"type": exception_type, "detail": detail}
    item.update(extra)
    exceptions.append(item)


def to_ascii_minus(text):
    return (
        text.replace("\u2212", "-")
        .replace("\u2013", "-")
        .replace("\u2010", "-")
        .replace("\u2011", "-")
    )


def parse_coefficient(raw):
    if raw is None:
        return False, None, None
    s = raw.strip()
    if s == "":
        return False, None, None
    stars = s.count("*")
    base = s.rstrip("*").strip()
    base_ascii = to_ascii_minus(base)
    if base_ascii and NUMBER_RE.fullmatch(base_ascii):
        try:
            return True, stars, Decimal(base_ascii)
        except Exception:
            return False, stars, None
    return False, stars, None


def parse_parenthetical(raw):
    if raw is None:
        return False, None
    s = raw.strip()
    if s == "":
        return False, None
    s_ascii = to_ascii_minus(s)
    match = PAREN_NUMBER_RE.fullmatch(s_ascii)
    if match:
        try:
            return True, Decimal(match.group(1))
        except Exception:
            return False, None
    return False, None


def is_statistical_name(name):
    compact = re.sub(r"\s+", "", name).upper()
    compact = compact.replace("\u00b2", "2").replace("^", "")
    if compact in {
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
    }:
        return True
    return False


def collect_rows(table_node):
    rows = []

    def walk(node):
        for child in node.children:
            tag = lname(child.tag)
            if tag == "tr":
                rows.append(child)
            elif tag == "table":
                continue
            else:
                walk(child)

    walk(table_node)
    return rows


def direct_cells(row_node):
    return [
        child
        for child in row_node.children
        if lname(child.tag) in ("td", "th")
    ]


def row_section(row_node, table_node):
    parent = row_node.parent
    while parent is not None and parent is not table_node:
        tag = lname(parent.tag)
        if tag in ("thead", "tbody", "tfoot"):
            return tag
        parent = parent.parent
    return "table"


def attr_positive_int(node, attr_name, default=1):
    value = node.attrs.get(attr_name)
    if value is None:
        return default
    try:
        number = int(value)
        if number > 0:
            return number
    except Exception:
        pass
    return default


def build_header_map(header_rows, total_cols):
    occupancy = {}
    for row_pos, row_node in enumerate(header_rows):
        cells = direct_cells(row_node)
        col_pos = 0
        for cell in cells:
            while (row_pos, col_pos) in occupancy:
                col_pos += 1
            rowspan = attr_positive_int(cell, "rowspan", 1)
            colspan = attr_positive_int(cell, "colspan", 1)
            text = node_text(cell)
            line = first_text_line(cell)
            if line is None:
                line = cell.start_line
            info = (text, line, id(cell))
            for dr in range(rowspan):
                for dc in range(colspan):
                    occupancy[(row_pos + dr, col_pos + dc)] = info
            col_pos += colspan

    headers = []
    header_lines = []
    for col in range(total_cols):
        items = []
        seen_ids = set()
        for row_pos in range(len(header_rows)):
            info = occupancy.get((row_pos, col))
            if info is None:
                continue
            text, line, cell_id = info
            if cell_id in seen_ids:
                continue
            seen_ids.add(cell_id)
            items.append((text, line))
        labels = []
        lines = []
        for text, line in items:
            if text:
                if not labels or labels[-1] != text:
                    labels.append(text)
                    lines.append(line)
        headers.append(" | ".join(labels) if labels else None)
        header_lines.append(lines)
    return headers, header_lines


def extract_table(table_wrap, exceptions):
    table_id = table_wrap.attrs.get("id")
    if table_id is None:
        add_exception(
            exceptions,
            "missing_table_wrap_id",
            "table-wrap has no id attribute",
            line=table_wrap.start_line,
        )
    caption_node = first_descendant(table_wrap, "caption")
    caption = node_text(caption_node) if caption_node is not None else None
    caption_line = None
    if caption_node is not None:
        caption_line = first_text_line(caption_node)
        if caption_line is None:
            caption_line = caption_node.start_line
    if caption_node is None:
        add_exception(
            exceptions,
            "missing_caption",
            "table-wrap has no caption element",
            table_id=table_id,
            line=table_wrap.start_line,
        )

    foot_nodes = list(descendants(table_wrap, "table-wrap-foot"))
    foot_parts = [node_text(foot) for foot in foot_nodes]
    foot_text = normalize_text(" ".join(part for part in foot_parts if part))
    foot_lines = [
        first_text_line(foot) if first_text_line(foot) is not None else foot.start_line
        for foot in foot_nodes
    ]

    table_node = first_descendant(table_wrap, "table")
    output = {
        "id": table_id,
        "start_line": table_wrap.start_line,
        "end_line": table_wrap.end_line,
        "caption": caption,
        "caption_line": caption_line,
        "foot_text": foot_text,
        "foot_lines": foot_lines,
        "raw_rows": [],
        "raw_row_lines": [],
        "first_data_row_index": None,
        "first_data_row_first_cell": None,
        "first_cell_has_insur": False,
        "numeric_insur_table": False,
        "coefficient_extraction": None,
    }

    if table_node is None:
        add_exception(
            exceptions,
            "missing_table_element",
            "table-wrap has no table element",
            table_id=table_id,
            line=table_wrap.start_line,
        )
        return {"id": table_id, "output": output, "column_maps": {}, "columns_meta": [], "start_line": table_wrap.start_line}

    row_nodes = collect_rows(table_node)
    row_cells_nodes = []
    raw_rows = []
    row_lines = []
    row_sections = []
    for row_node in row_nodes:
        cells = direct_cells(row_node)
        row_cells_nodes.append(cells)
        raw_rows.append([node_text(cell) for cell in cells])
        row_lines.append(row_node.start_line)
        row_sections.append(row_section(row_node, table_node))

    output["raw_rows"] = raw_rows
    output["raw_row_lines"] = row_lines

    if not row_nodes:
        add_exception(
            exceptions,
            "missing_table_rows",
            "table has no tr rows",
            table_id=table_id,
            line=table_node.start_line,
        )
        return {"id": table_id, "output": output, "column_maps": {}, "columns_meta": [], "start_line": table_wrap.start_line}

    header_indices = [i for i, section in enumerate(row_sections) if section == "thead"]
    if not header_indices:
        for i, cells in enumerate(row_cells_nodes):
            if cells and all(lname(cell.tag) == "th" for cell in cells):
                header_indices.append(i)
    tbody_indices = [i for i, section in enumerate(row_sections) if section == "tbody"]
    if tbody_indices:
        data_indices = list(tbody_indices)
    else:
        header_set = set(header_indices)
        data_indices = [
            i
            for i, section in enumerate(row_sections)
            if i not in header_set and section != "tfoot"
        ]

    if not data_indices:
        add_exception(
            exceptions,
            "missing_table_data_rows",
            "table has no data rows",
            table_id=table_id,
            line=table_node.start_line,
        )
        return {"id": table_id, "output": output, "column_maps": {}, "columns_meta": [], "start_line": table_wrap.start_line}

    first_idx = data_indices[0]
    first_cells = raw_rows[first_idx]
    first_cell = first_cells[0] if first_cells else None
    first_cell_has_insur = (
        first_cell is not None and "insur" in first_cell.lower()
    )
    output["first_data_row_index"] = first_idx
    output["first_data_row_first_cell"] = first_cell
    output["first_cell_has_insur"] = first_cell_has_insur

    first_numeric = False
    if len(first_cells) >= 2:
        for cell_text in first_cells[1:]:
            explicit, _, _ = parse_coefficient(cell_text)
            if explicit:
                first_numeric = True
                break
    numeric_insur_table = bool(
        first_cell_has_insur and len(first_cells) >= 2 and first_numeric
    )
    output["numeric_insur_table"] = numeric_insur_table

    if not numeric_insur_table:
        return {"id": table_id, "output": output, "column_maps": {}, "columns_meta": [], "start_line": table_wrap.start_line}

    max_data_cells = max(len(raw_rows[idx]) for idx in data_indices)
    coeff_count = max_data_cells - 1
    if coeff_count < 1:
        add_exception(
            exceptions,
            "no_coefficient_columns",
            "numeric insur table has no coefficient columns",
            table_id=table_id,
            line=table_wrap.start_line,
        )
        return {"id": table_id, "output": output, "column_maps": {}, "columns_meta": [], "start_line": table_wrap.start_line}

    header_rows = [row_nodes[i] for i in header_indices]
    header_labels, header_lines = build_header_map(
        header_rows, coeff_count + 1
    )
    columns_meta = []
    for col in range(1, coeff_count + 1):
        header_label = header_labels[col] if col < len(header_labels) else None
        h_lines = header_lines[col] if col < len(header_lines) else []
        columns_meta.append(
            {
                "table_id": table_id,
                "column": col,
                "column_key": f"{table_id}#col{col}",
                "header": header_label,
                "header_lines": h_lines,
            }
        )

    extraction_rows = []
    for data_pos, row_idx in enumerate(data_indices):
        cells_text = raw_rows[row_idx]
        cells_nodes = row_cells_nodes[row_idx]
        if not cells_text:
            continue
        row_name = cells_text[0]
        if row_name == "":
            continue

        row_name_line = None
        if cells_nodes:
            row_name_line = first_text_line(cells_nodes[0])
            if row_name_line is None:
                row_name_line = cells_nodes[0].start_line

        next_pos = data_pos + 1
        has_blank_next = False
        next_cells_text = []
        next_cells_nodes = []
        if next_pos < len(data_indices):
            next_idx = data_indices[next_pos]
            next_cells_text = raw_rows[next_idx]
            next_cells_nodes = row_cells_nodes[next_idx]
            if next_cells_text and next_cells_text[0] == "":
                has_blank_next = True

        values = []
        for col in range(1, coeff_count + 1):
            cell_exists = col < len(cells_text)
            raw_coeff = cells_text[col] if cell_exists else None
            cell_node = cells_nodes[col] if col < len(cells_nodes) else None
            explicit, stars, _ = parse_coefficient(raw_coeff)
            coeff_line = None
            if raw_coeff not in (None, ""):
                if cell_node is not None:
                    coeff_line = first_text_line(cell_node)
                    if coeff_line is None:
                        coeff_line = cell_node.start_line
            paren_raw = None
            paren_node = None
            if has_blank_next and col < len(next_cells_text):
                candidate = next_cells_text[col]
                if candidate != "":
                    paren_raw = candidate
                    paren_node = (
                        next_cells_nodes[col]
                        if col < len(next_cells_nodes)
                        else None
                    )
            paren_explicit, _ = parse_parenthetical(paren_raw)
            paren_line = None
            if paren_raw is not None and paren_node is not None:
                paren_line = first_text_line(paren_node)
                if paren_line is None:
                    paren_line = paren_node.start_line
            values.append(
                {
                    "column": col,
                    "raw_coefficient": raw_coeff,
                    "star_count": (
                        stars if raw_coeff not in (None, "") else None
                    ),
                    "explicit_numeric": explicit,
                    "parenthetical": paren_raw,
                    "parenthetical_explicit_numeric": paren_explicit,
                    "coefficient_line": coeff_line,
                    "parenthetical_line": paren_line,
                }
            )

        extraction_rows.append(
            {
                "row_index": row_idx,
                "body_row_index": data_pos,
                "identifier": row_name,
                "row_name": row_name,
                "is_statistical": is_statistical_name(row_name),
                "line": row_nodes[row_idx].start_line,
                "row_name_line": row_name_line,
                "values": values,
            }
        )

    alignable_counts = Counter(
        row["row_name"]
        for row in extraction_rows
        if not row["is_statistical"]
    )
    duplicate_names = sorted(
        name for name, count in alignable_counts.items() if count > 1
    )
    if duplicate_names:
        add_exception(
            exceptions,
            "duplicate_identifiers",
            "duplicate alignable row names: " + ", ".join(duplicate_names),
            table_id=table_id,
            line=table_wrap.start_line,
        )

    column_maps = {}
    for col in range(1, coeff_count + 1):
        mapping = {}
        for row in extraction_rows:
            name = row["row_name"]
            if name in duplicate_names or row["is_statistical"]:
                continue
            value = row["values"][col - 1]
            explicit, stars, numeric = parse_coefficient(
                value["raw_coefficient"]
            )
            paren_explicit, paren_numeric = parse_parenthetical(
                value["parenthetical"]
            )
            mapping[name] = {
                "name": name,
                "table_id": table_id,
                "column": col,
                "row_index": row["row_index"],
                "row_line": row["line"],
                "row_name_line": row["row_name_line"],
                "raw": value["raw_coefficient"],
                "star_count": stars
                if value["raw_coefficient"] not in (None, "")
                else None,
                "explicit": explicit,
                "numeric": numeric,
                "paren_raw": value["parenthetical"],
                "paren_explicit": paren_explicit,
                "paren_numeric": paren_numeric,
                "coefficient_line": value["coefficient_line"],
                "parenthetical_line": value["parenthetical_line"],
            }
        column_maps[col] = mapping

    for col_meta in columns_meta:
        mapping = column_maps[col_meta["column"]]
        candidates = [
            entry
            for name, entry in mapping.items()
            if "insur" in name.lower()
        ]
        insur_entry = None
        for entry in candidates:
            if entry["explicit"]:
                insur_entry = entry
                break
        if insur_entry is None and candidates:
            insur_entry = candidates[0]
        col_meta["insur_row_name"] = (
            insur_entry["name"] if insur_entry is not None else None
        )
        col_meta["insur_row_index"] = (
            insur_entry["row_index"] if insur_entry is not None else None
        )
        col_meta["insur_line"] = (
            insur_entry["row_line"] if insur_entry is not None else None
        )
        col_meta["insur_coefficient"] = (
            insur_entry["raw"] if insur_entry is not None else None
        )
        col_meta["insur_explicit_numeric"] = (
            bool(insur_entry["explicit"]) if insur_entry is not None else False
        )

    output["coefficient_extraction"] = {
        "column_count": coeff_count,
        "columns": columns_meta,
        "duplicate_identifiers": duplicate_names,
        "rows": extraction_rows,
    }

    return {
        "id": table_id,
        "output": output,
        "column_maps": column_maps,
        "columns_meta": columns_meta,
        "start_line": table_wrap.start_line,
    }


def make_column_ref(column_info):
    return {
        "table_id": column_info["table_id"],
        "column": column_info["column"],
        "column_key": column_info["column_key"],
        "header": column_info["header"],
        "insur_row_name": column_info["insur_row_name"],
        "insur_row_index": column_info["insur_row_index"],
        "insur_line": column_info["insur_line"],
        "insur_coefficient": column_info["insur_coefficient"],
        "insur_explicit_numeric": column_info["insur_explicit_numeric"],
    }


def location_from_entry(entry):
    if entry is None:
        return None
    return {
        "table_id": entry["table_id"],
        "column": entry["column"],
        "row_index": entry["row_index"],
        "row_line": entry["row_line"],
        "row_name_line": entry["row_name_line"],
        "raw_coefficient": entry["raw"],
        "star_count": entry["star_count"],
        "explicit_numeric": entry["explicit"],
        "coefficient_line": entry["coefficient_line"],
        "parenthetical": entry["paren_raw"],
        "parenthetical_line": entry["parenthetical_line"],
    }


def build_pair_comparison(column_a, column_b, exceptions):
    map_a = column_a["map"]
    map_b = column_b["map"]

    complete_variables = []
    seen = set()
    for name, entry in map_a.items():
        if entry["explicit"]:
            complete_variables.append(name)
            seen.add(name)
    for name, entry in map_b.items():
        if entry["explicit"] and name not in seen:
            complete_variables.append(name)
            seen.add(name)

    identical_with_stars = []
    numeric_only_same = []
    parenthetical_same = []
    different = []
    missing = []
    missing_sides = {}
    locations = {}

    for name in complete_variables:
        a = map_a.get(name)
        b = map_b.get(name)
        a_explicit = bool(a is not None and a["explicit"])
        b_explicit = bool(b is not None and b["explicit"])

        if a_explicit and b_explicit:
            if a["raw"] == b["raw"]:
                identical_with_stars.append(name)
            elif a["numeric"] == b["numeric"]:
                numeric_only_same.append(name)
            else:
                different.append(name)

            if a["paren_raw"] is not None and b["paren_raw"] is not None:
                if a["paren_explicit"] and b["paren_explicit"]:
                    if a["paren_numeric"] == b["paren_numeric"]:
                        parenthetical_same.append(name)
                elif a["paren_raw"] == b["paren_raw"]:
                    parenthetical_same.append(name)
        else:
            missing.append(name)
            sides = []
            if not a_explicit:
                sides.append("a")
            if not b_explicit:
                sides.append("b")
            missing_sides[name] = sides

        locations[name] = {
            "a": location_from_entry(a),
            "b": location_from_entry(b),
        }

    return {
        "column_a": make_column_ref(column_a["meta"]),
        "column_b": make_column_ref(column_b["meta"]),
        "complete_variables": complete_variables,
        "coefficient_identical_with_stars": identical_with_stars,
        "coefficient_numeric_only_same": numeric_only_same,
        "parenthetical_same": parenthetical_same,
        "coefficient_different": different,
        "missing": missing,
        "missing_sides": missing_sides,
        "locations": locations,
    }


def build_xref_entry(xref_node, exceptions):
    rid = xref_node.attrs.get("rid")
    if rid is None:
        add_exception(
            exceptions,
            "missing_xref_rid",
            "xref with ref-type=table has no rid attribute",
            line=xref_node.start_line,
        )

    ancestor_chain = []
    parent = xref_node.parent
    while parent is not None:
        ancestor_chain.append(lname(parent.tag))
        parent = parent.parent
    ancestor_chain.reverse()
    element_path = ancestor_chain + [lname(xref_node.tag)]

    paragraph = None
    p = xref_node.parent
    while p is not None:
        if lname(p.tag) == "p":
            paragraph = p
            break
        p = p.parent

    paragraph_prefix = None
    paragraph_line = None
    if paragraph is not None:
        paragraph_text = node_text(paragraph)
        paragraph_prefix = paragraph_text[:55]
        paragraph_line = first_text_line(paragraph)
        if paragraph_line is None:
            paragraph_line = paragraph.start_line
    else:
        add_exception(
            exceptions,
            "missing_parent_paragraph",
            "table xref has no ancestor p element",
            line=xref_node.start_line,
            rid=rid,
        )

    section = None
    sec = xref_node.parent
    while sec is not None:
        if lname(sec.tag) == "sec":
            section = sec
            break
        sec = sec.parent

    section_title = None
    section_title_line = None
    section_id = None
    if section is not None:
        section_id = section.attrs.get("id")
        title_node = None
        for child in section.children:
            if lname(child.tag) == "title":
                title_node = child
                break
        if title_node is not None:
            section_title = node_text(title_node)
            section_title_line = first_text_line(title_node)
            if section_title_line is None:
                section_title_line = title_node.start_line

    return {
        "rid": rid,
        "line": xref_node.start_line,
        "ancestor_chain": ancestor_chain,
        "element_path": element_path,
        "parent_paragraph_prefix_55": paragraph_prefix,
        "parent_paragraph_line": paragraph_line,
        "parent_section_id": section_id,
        "parent_section_title": section_title,
        "parent_section_title_line": section_title_line,
    }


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


def peak_working_set_mib():
    if sys.platform != "win32":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        kernel32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
            wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        handle = kernel32.GetCurrentProcess()
        if not psapi.GetProcessMemoryInfo(
            handle, ctypes.byref(counters), ctypes.sizeof(counters)
        ):
            return None
        return counters.PeakWorkingSetSize / (1024.0 * 1024.0)
    except Exception:
        return None


def write_result(result):
    payload = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    with open(OUTPUT_FILE, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(payload)
    return payload


def report_result(result):
    for exception in result.get("exceptions", []):
        print(
            "EXCEPTION " + json.dumps(exception, ensure_ascii=False),
            file=sys.stderr,
        )
    print(OUTPUT_FILE)


def main():
    started = time.monotonic()
    exceptions = []
    avail = available_physical_mib()
    if avail is not None and avail < PHYSICAL_MIN_MIB:
        result = {
            "source_file": SOURCE_FILE,
            "table_wraps": [],
            "table_xrefs": [],
            "pairwise_comparisons": [],
            "exceptions": [
                {
                    "type": "physical_memory_below_1700MiB",
                    "detail": f"available_physical_mib={avail:.3f}",
                }
            ],
        }
        write_result(result)
        report_result(result)
        return 0

    try:
        with open(SOURCE_FILE, "rb") as handle:
            xml_bytes = handle.read()
        root = parse_xml_bytes(xml_bytes)
    except Exception as exc:
        result = {
            "source_file": SOURCE_FILE,
            "table_wraps": [],
            "table_xrefs": [],
            "pairwise_comparisons": [],
            "exceptions": [
                {
                    "type": "xml_parse_error",
                    "detail": f"{type(exc).__name__}: {exc}",
                }
            ],
        }
        write_result(result)
        report_result(result)
        return 1

    body = first_descendant(root, "body")
    result = None
    if body is None:
        add_exception(
            exceptions,
            "missing_body",
            "XML document has no body element",
            line=root.start_line,
        )
        result = {
            "source_file": SOURCE_FILE,
            "table_wraps": [],
            "table_xrefs": [],
            "pairwise_comparisons": [],
            "exceptions": exceptions,
        }
    else:
        table_nodes = list(descendants(body, "table-wrap"))
        parsed_tables = []
        for table_wrap in table_nodes:
            try:
                parsed_tables.append(
                    extract_table(table_wrap, exceptions)
                )
            except Exception as exc:
                table_id = table_wrap.attrs.get("id")
                add_exception(
                    exceptions,
                    "table_extraction_error",
                    f"{type(exc).__name__}: {exc}",
                    table_id=table_id,
                    line=table_wrap.start_line,
                )

        parsed_tables.sort(
            key=lambda item: (item["id"] or "", item["start_line"])
        )
        table_outputs = [item["output"] for item in parsed_tables]

        pair_columns = []
        for item in parsed_tables:
            if not item.get("column_maps"):
                continue
            for col_meta in item.get("columns_meta", []):
                col = col_meta["column"]
                mapping = item["column_maps"].get(col, {})
                candidates = [
                    entry
                    for name, entry in mapping.items()
                    if "insur" in name.lower()
                ]
                if not candidates:
                    continue
                pair_columns.append(
                    {
                        "table_id": item["id"],
                        "column": col,
                        "column_key": col_meta["column_key"],
                        "header": col_meta["header"],
                        "map": mapping,
                        "meta": col_meta,
                    }
                )

        pairwise = []
        for column_a, column_b in itertools.combinations(
            pair_columns, 2
        ):
            try:
                pairwise.append(
                    build_pair_comparison(
                        column_a, column_b, exceptions
                    )
                )
            except Exception as exc:
                add_exception(
                    exceptions,
                    "pair_comparison_error",
                    f"{type(exc).__name__}: {exc}",
                    column_a=column_a["column_key"],
                    column_b=column_b["column_key"],
                )

        table_xrefs = []
        for xref_node in descendants(body, "xref"):
            if xref_node.attrs.get("ref-type") != "table":
                continue
            try:
                table_xrefs.append(
                    build_xref_entry(xref_node, exceptions)
                )
            except Exception as exc:
                add_exception(
                    exceptions,
                    "xref_extraction_error",
                    f"{type(exc).__name__}: {exc}",
                    line=xref_node.start_line,
                )

        result = {
            "source_file": SOURCE_FILE,
            "table_wraps": table_outputs,
            "table_xrefs": table_xrefs,
            "pairwise_comparisons": pairwise,
            "exceptions": exceptions,
        }

    elapsed = time.monotonic() - started
    if elapsed > TIME_LIMIT_SECONDS:
        add_exception(
            exceptions,
            "time_limit_exceeded",
            f"elapsed_seconds={elapsed:.3f}",
        )

    payload = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    peak = peak_working_set_mib()
    if peak is not None and peak > MEMORY_LIMIT_MIB:
        add_exception(
            exceptions,
            "peak_memory_exceeded",
            f"peak_working_set_mib={peak:.3f}",
        )
        payload = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    with open(OUTPUT_FILE, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(payload)
    report_result(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
