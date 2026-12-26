#!/usr/bin/env python3
"""Download the ten BEA attachments in links.json and extract the requested tables.

Constraints honored:
- only the ten URLs listed in links.json, all under the allowed BEA prefix;
- python requests, single threaded, one request at most about once per second;
- connect timeout 20 seconds, with at most one retry per file;
- original files are stored unchanged under their manifest filenames;
- xlsx is read with openpyxl(data_only=True), PDF only with pymupdf;
- all outputs stay in this working directory.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import openpyxl
import pymupdf
import requests
from openpyxl.utils import get_column_letter

WORKDIR = Path(__file__).resolve().parent
LINKS_PATH = WORKDIR / "links.json"
ALLOWED_PREFIX = "https://www.bea.gov/sites/default/files/"
MIN_INTERVAL = 1.05
CONNECT_TIMEOUT = 20
READ_TIMEOUT = 180

REGIONS = [
    "New England",
    "Mideast",
    "Great Lakes",
    "Plains",
    "Southeast",
    "Southwest",
    "Rocky Mountain",
    "Far West",
]
STATES = [
    "Alabama", "Alaska", "Arizona", "Arkansas", "California", "Colorado",
    "Connecticut", "Delaware", "Florida", "Georgia", "Hawaii", "Idaho",
    "Illinois", "Indiana", "Iowa", "Kansas", "Kentucky", "Louisiana", "Maine",
    "Maryland", "Massachusetts", "Michigan", "Minnesota", "Mississippi",
    "Missouri", "Montana", "Nebraska", "Nevada", "New Hampshire", "New Jersey",
    "New Mexico", "New York", "North Carolina", "North Dakota", "Ohio",
    "Oklahoma", "Oregon", "Pennsylvania", "Rhode Island", "South Carolina",
    "South Dakota", "Tennessee", "Texas", "Utah", "Vermont", "Virginia",
    "Washington", "West Virginia", "Wisconsin", "Wyoming",
]
STATE_SET = set(STATES)
REGION_SET = set(REGIONS)
Q_LABEL_RE = re.compile(r"^Q[1-4][pr]?$")


def load_links() -> dict[str, str]:
    with LINKS_PATH.open("r", encoding="utf-8") as fh:
        links = json.load(fh)
    if not isinstance(links, dict) or len(links) != 10:
        raise ValueError("links.json must contain exactly ten filename-to-URL entries")
    for name, url in links.items():
        if not isinstance(name, str) or not isinstance(url, str):
            raise ValueError("links.json keys and values must be strings")
        if Path(name).name != name:
            raise ValueError(f"unsafe filename in manifest: {name!r}")
        if not url.startswith(ALLOWED_PREFIX):
            raise ValueError(f"URL outside allowed BEA prefix: {url!r}")
        parsed = urlparse(url)
        if parsed.scheme != "https" or parsed.netloc != "www.bea.gov":
            raise ValueError(f"unexpected URL host in manifest: {url!r}")
    return links


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class Downloader:
    def __init__(self) -> None:
        self._last_request_start: float | None = None

    def _wait_for_slot(self) -> None:
        if self._last_request_start is not None:
            wait = MIN_INTERVAL - (time.monotonic() - self._last_request_start)
            if wait > 0:
                time.sleep(wait)
        self._last_request_start = time.monotonic()

    def download(self, url: str, dest: Path) -> tuple[bool, str | None]:
        last_error: str | None = None
        tmp = dest.with_name(dest.name + ".part")
        for _attempt in range(2):
            self._wait_for_slot()
            try:
                with requests.get(
                    url, stream=True, timeout=(CONNECT_TIMEOUT, READ_TIMEOUT)
                ) as response:
                    response.raise_for_status()
                    with tmp.open("wb") as fh:
                        for chunk in response.iter_content(chunk_size=128 * 1024):
                            if chunk:
                                fh.write(chunk)
                    tmp.replace(dest)
                    return True, None
            except Exception as exc:  # noqa: BLE001 - recorded in cells.json
                last_error = f"{type(exc).__name__}: {exc}"
                try:
                    if tmp.exists():
                        tmp.unlink()
                except OSError:
                    pass
        return False, last_error


def row_label(ws: Any, row: int) -> str:
    value = ws.cell(row=row, column=1).value
    if value is None:
        return ""
    return str(value).strip()


def find_row(
    ws: Any,
    target: str,
    start: int = 1,
    end: int | None = None,
    prefix: bool = False,
) -> int | None:
    if end is None:
        end = ws.max_row
    for row in range(start, end + 1):
        label = row_label(ws, row)
        if (label.startswith(target) if prefix else label == target):
            return row
    return None


def find_sheet(workbook: Any, canonical_name: str) -> Any:
    if canonical_name in workbook.sheetnames:
        return workbook[canonical_name]
    for name in workbook.sheetnames:
        if name.strip() == canonical_name:
            return workbook[name]
    raise KeyError(f"missing worksheet {canonical_name!r}")


def make_merged_lookup(ws: Any):
    merged = list(ws.merged_cells.ranges)

    def lookup(row: int, col: int) -> tuple[Any, str | None]:
        for rng in merged:
            if rng.min_row <= row <= rng.max_row and rng.min_col <= col <= rng.max_col:
                cell = ws.cell(row=rng.min_row, column=rng.min_col)
                return cell.value, cell.coordinate
        cell = ws.cell(row=row, column=col)
        if cell.value is None:
            return None, None
        return cell.value, cell.coordinate

    return lookup


def build_columns(
    ws: Any, header_start: int, data_start: int, data_end: int
) -> list[dict[str, Any]]:
    """Return non-empty data columns with exact merged-header paths and cell addresses."""
    lookup = make_merged_lookup(ws)
    columns: list[dict[str, Any]] = []
    for col in range(2, ws.max_column + 1):
        path: list[str] = []
        origins: list[str] = []
        last_origin: str | None = None
        for row in range(header_start, data_start):
            value, origin = lookup(row, col)
            if value is None or str(value).strip() == "":
                continue
            if origin == last_origin:
                continue
            path.append(str(value))
            origins.append(origin or "")
            last_origin = origin
        has_data = any(
            ws.cell(row=row, column=col).value is not None
            for row in range(data_start, data_end + 1)
        )
        if path and has_data:
            columns.append(
                {
                    "column": get_column_letter(col),
                    "_col": col,
                    "path": path,
                    "header_cells": origins,
                }
            )
    return columns


def public_columns(columns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "column": col["column"],
            "header": " | ".join(col["path"]),
            "path": col["path"],
            "header_cells": col["header_cells"],
        }
        for col in columns
    ]


def find_measure_column(
    columns: list[dict[str, Any]], predicate
) -> dict[str, Any] | None:
    for col in columns:
        if predicate(col["path"]):
            return col
    return None


def is_real_level(path: list[str]) -> bool:
    return (
        bool(path)
        and path[0].strip() == "Real gross domestic product"
        and any(part.strip().startswith("Millions of chained") for part in path)
        and bool(Q_LABEL_RE.match(path[-1].strip()))
    )


def is_real_percent(path: list[str]) -> bool:
    return (
        bool(path)
        and path[0].strip() == "Real gross domestic product"
        and any(part.strip().startswith("Percent change from") for part in path)
        and bool(Q_LABEL_RE.match(path[-1].strip()))
    )


def period_from_level_path(path: list[str]) -> str | None:
    year = None
    quarter = None
    for part in path:
        text = part.strip()
        if re.fullmatch(r"\d{4}[pr]?", text):
            year = text
        if Q_LABEL_RE.match(text):
            quarter = text
    if year and quarter:
        return f"{year}:{quarter}"
    return None


def parse_title_period(title: str) -> tuple[str | None, str | None, str | None]:
    match = re.search(
        r"(\d{4}:Q[1-4])\s*[–-]\s*(\d{4}:Q[1-4])", title
    )
    if not match:
        return None, None, None
    return match.group(1), match.group(2), match.group(0)


def extract_footnotes(ws: Any, start_row: int, source_row: int | None) -> list[str]:
    if source_row is None:
        return []
    notes: list[str] = []
    for row in range(start_row, source_row):
        value = ws.cell(row=row, column=1).value
        if value is not None and str(value).strip():
            notes.append(str(value))
    return notes


def map_state_rows(
    ws: Any,
    us_row: int,
    washington_row: int,
    sheet_name: str,
    errors: list[str],
) -> dict[str, int]:
    mapping: dict[str, int] = {}
    current_region: str | None = None
    for row in range(us_row + 1, washington_row + 1):
        label = row_label(ws, row)
        if label in REGION_SET:
            current_region = label
        elif label in STATE_SET:
            mapping[label] = row
        elif label == "District of Columbia":
            continue
        else:
            errors.append(f"{sheet_name} row {row}: unexpected row label {label!r}")
    return mapping


def is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def parse_xlsx(path: Path) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    errors: list[str] = []
    workbook = openpyxl.load_workbook(path, data_only=True)
    try:
        table1 = find_sheet(workbook, "Table 1")
        table2 = find_sheet(workbook, "Table 2")
        table2c = find_sheet(workbook, "Table 2 continued")

        # ---------- Table 1: levels and percent change ----------
        us1 = find_row(table1, "United States")
        if us1 is None:
            raise ValueError("Table 1 has no United States row")
        wa1 = find_row(table1, "Washington", us1 + 1)
        if wa1 is None:
            raise ValueError("Table 1 has no Washington row")
        overseas1 = find_row(table1, "Overseas activity", wa1 + 1, prefix=True)
        source1_row = find_row(table1, "U.S. Bureau of Economic Analysis", wa1 + 1, prefix=True)
        if source1_row is None:
            errors.append("Table 1: source row not found")

        cols1 = build_columns(table1, 2, us1, wa1)
        q_levels = [col for col in cols1 if is_real_level(col["path"])]
        q_percents = [col for col in cols1 if is_real_percent(col["path"])]
        if len(q_levels) < 2:
            errors.append(f"Table 1: expected at least two quarterly real GDP level columns, found {len(q_levels)}")
        if len(q_percents) < 2:
            errors.append(f"Table 1: expected at least two quarterly real percent-change columns, found {len(q_percents)}")
        prev_level = q_levels[-2] if len(q_levels) >= 2 else None
        cur_level = q_levels[-1] if len(q_levels) >= 1 else None
        prev_percent = q_percents[-2] if len(q_percents) >= 2 else None
        cur_percent = q_percents[-1] if len(q_percents) >= 1 else None

        title1 = str(table1.cell(row=1, column=1).value or "")
        current_dollar_unit = find_measure_column(
            cols1, lambda p: any(x.strip() == "Millions of dollars" for x in p)
        )
        real_unit = find_measure_column(
            cols1, lambda p: any(x.strip().startswith("Millions of chained") for x in p)
        )
        percent_unit = find_measure_column(
            cols1, lambda p: any(x.strip().startswith("Percent change from") for x in p)
        )
        basis1 = None
        for col in cols1:
            for part in col["path"]:
                if part.strip() == "Seasonally adjusted at annual rates":
                    basis1 = part
                    break
            if basis1:
                break

        def first_path_part(col: dict[str, Any] | None, predicate) -> str | None:
            if col is None:
                return None
            for part in col["path"]:
                if predicate(part.strip()):
                    return part
            return None

        unit_current_text = first_path_part(
            current_dollar_unit, lambda s: s == "Millions of dollars"
        )
        unit_real_text = first_path_part(
            real_unit, lambda s: s.startswith("Millions of chained")
        )
        unit_percent_text = first_path_part(
            percent_unit, lambda s: s.startswith("Percent change from")
        )
        if not unit_current_text or not unit_real_text or not unit_percent_text:
            errors.append("Table 1: one or more unit headers were not found")

        table1_meta = {
            "sheet": table1.title,
            "title": title1,
            "units": {
                "current_dollar_gdp": unit_current_text,
                "real_gdp": unit_real_text,
                "percent_change": unit_percent_text,
            },
            "period": {
                "previous": period_from_level_path(prev_level["path"]) if prev_level else None,
                "current": period_from_level_path(cur_level["path"]) if cur_level else None,
                "basis": basis1,
            },
            "columns": public_columns(cols1),
            "footnotes": extract_footnotes(
                table1,
                (overseas1 + 1) if overseas1 is not None else (wa1 + 1),
                source1_row,
            ),
            "source": (
                str(table1.cell(row=source1_row, column=1).value)
                if source1_row is not None
                else None
            ),
            "regions": {},
            "excluded_from_states": [
                "United States",
                "District of Columbia",
                "Overseas activity2",
            ],
        }

        state_rows: dict[str, int] = {}
        state_regions: dict[str, str] = {}
        region_states: dict[str, list[str]] = {}
        current_region: str | None = None
        for row in range(us1 + 1, wa1 + 1):
            label = row_label(table1, row)
            if label in REGION_SET:
                current_region = label
                region_states.setdefault(label, [])
            elif label in STATE_SET:
                if current_region is None:
                    errors.append(f"Table 1 row {row}: state {label} has no preceding region")
                state_rows[label] = row
                state_regions[label] = current_region or ""
                if current_region is not None:
                    region_states.setdefault(current_region, []).append(label)
            elif label == "District of Columbia":
                continue
            else:
                errors.append(f"Table 1 row {row}: unexpected row label {label!r}")
        table1_meta["regions"] = region_states
        missing_states_t1 = [state for state in STATES if state not in state_rows]
        if missing_states_t1:
            errors.append("Table 1 missing states: " + ", ".join(missing_states_t1))

        # ---------- Table 2 and continued: total percent and 23 contributions ----------
        us2 = find_row(table2, "United States")
        if us2 is None:
            raise ValueError("Table 2 has no United States row")
        wa2 = find_row(table2, "Washington", us2 + 1)
        if wa2 is None:
            raise ValueError("Table 2 has no Washington row")
        us2c = find_row(table2c, "United States")
        if us2c is None:
            raise ValueError("Table 2 continued has no United States row")
        wa2c = find_row(table2c, "Washington", us2c + 1)
        if wa2c is None:
            raise ValueError("Table 2 continued has no Washington row")
        source2_row = find_row(table2, "U.S. Bureau of Economic Analysis", wa2 + 1, prefix=True)
        source2c_row = find_row(table2c, "U.S. Bureau of Economic Analysis", wa2c + 1, prefix=True)
        if source2_row is None:
            errors.append("Table 2: source row not found")
        if source2c_row is None:
            errors.append("Table 2 continued: source row not found")

        cols2 = build_columns(table2, 3, us2, wa2)
        cols2c = build_columns(table2c, 3, us2c, wa2c)
        total_cols = [
            col for col in cols2
            if col["path"]
            and col["path"][0].strip().startswith(
                "Percent change in real gross domestic product by state"
            )
        ]
        if len(total_cols) != 1:
            errors.append(
                f"Table 2: expected exactly one total percent-change column, found {len(total_cols)}"
            )
        total_col = total_cols[0] if total_cols else None
        contrib_specs: list[tuple[Any, dict[str, Any], dict[str, int]]] = []
        if total_col is not None:
            contrib_specs.extend(
                (table2, col, {})
                for col in cols2
                if col["column"] != total_col["column"]
            )
        contrib_specs.extend((table2c, col, {}) for col in cols2c)
        if len(contrib_specs) != 23:
            errors.append(
                f"Table 2 plus continued: expected 23 contribution columns, found {len(contrib_specs)}"
            )
        percentage_points_unit = None
        for _ws, col, _mapping in contrib_specs:
            for part in col["path"]:
                if part.strip() == "Percentage points":
                    percentage_points_unit = part
                    break
            if percentage_points_unit:
                break
        if percentage_points_unit is None:
            errors.append("Table 2: 'Percentage points' unit header not found")

        rows2 = map_state_rows(table2, us2, wa2, "Table 2", errors)
        rows2c = map_state_rows(table2c, us2c, wa2c, "Table 2 continued", errors)
        missing_states_t2 = [state for state in STATES if state not in rows2]
        missing_states_t2c = [state for state in STATES if state not in rows2c]
        if missing_states_t2:
            errors.append("Table 2 missing states: " + ", ".join(missing_states_t2))
        if missing_states_t2c:
            errors.append("Table 2 continued missing states: " + ", ".join(missing_states_t2c))

        title2 = str(table2.cell(row=1, column=1).value or "")
        title2c = str(table2c.cell(row=1, column=1).value or "")
        prev2, cur2, label2 = parse_title_period(title2)
        prev2c, cur2c, label2c = parse_title_period(title2c)
        if not label2:
            errors.append("Table 2: title period not found")
        if not label2c:
            errors.append("Table 2 continued: title period not found")
        if label2 and label2c and (prev2, cur2) != (prev2c, cur2c):
            errors.append("Table 2 and continued title periods differ")
        basis2 = table2.cell(row=2, column=1).value
        basis2c = table2c.cell(row=2, column=1).value

        total_header = total_col["path"][0] if total_col else None
        table2_meta = {
            "sheet": table2.title,
            "title": title2,
            "units": {
                "percent_change": total_header,
                "industry_contributions": percentage_points_unit,
            },
            "period": {
                "previous": prev2,
                "current": cur2,
                "label": label2,
                "basis": str(basis2) if basis2 is not None else None,
            },
            "columns": public_columns(cols2),
            "footnotes": extract_footnotes(table2, wa2 + 1, source2_row),
            "source": (
                str(table2.cell(row=source2_row, column=1).value)
                if source2_row is not None
                else None
            ),
        }
        table2c_meta = {
            "sheet": table2c.title,
            "title": title2c,
            "units": {"industry_contributions": percentage_points_unit},
            "period": {
                "previous": prev2c,
                "current": cur2c,
                "label": label2c,
                "basis": str(basis2c) if basis2c is not None else None,
            },
            "columns": public_columns(cols2c),
            "footnotes": extract_footnotes(table2c, wa2c + 1, source2c_row),
            "source": (
                str(table2c.cell(row=source2c_row, column=1).value)
                if source2c_row is not None
                else None
            ),
        }

        headers = {
            "Table 1": table1_meta,
            "Table 2": table2_meta,
            "Table 2 continued": table2c_meta,
        }

        # ---------- Per-state values and exact cell addresses ----------
        states_out: dict[str, Any] = {}
        missing_values: list[str] = []
        # Attach each contribution column to the correct worksheet and state-row map.
        contrib_entries: list[tuple[Any, dict[str, Any], dict[str, int]]] = []
        if total_col is not None:
            contrib_entries.extend(
                (table2, col, rows2)
                for col in cols2
                if col["column"] != total_col["column"]
            )
        contrib_entries.extend((table2c, col, rows2c) for col in cols2c)

        for state, row1 in state_rows.items():
            prev_raw = (
                table1.cell(row=row1, column=prev_level["_col"]).value
                if prev_level is not None
                else None
            )
            cur_raw = (
                table1.cell(row=row1, column=cur_level["_col"]).value
                if cur_level is not None
                else None
            )
            row2 = rows2.get(state)
            pct_raw = (
                table2.cell(row=row2, column=total_col["_col"]).value
                if (row2 is not None and total_col is not None)
                else None
            )
            cross_raw = (
                table1.cell(row=row1, column=cur_percent["_col"]).value
                if cur_percent is not None
                else None
            )
            point_values: list[Any] = []
            point_addresses: list[str] = []
            for ws_src, col, rowmap in contrib_entries:
                row_src = rowmap.get(state)
                addr = (
                    f"{ws_src.title}!{col['column']}{row_src}"
                    if row_src is not None
                    else f"{ws_src.title}!{col['column']}?"
                )
                point_addresses.append(addr)
                raw = (
                    ws_src.cell(row=row_src, column=col["_col"]).value
                    if row_src is not None
                    else None
                )
                if is_number(raw):
                    point_values.append(raw)
                else:
                    point_values.append(None)
                    missing_values.append(f"{state} {addr}={raw!r}")

            for label, raw, addr in (
                ("previous", prev_raw, f"Table 1!{prev_level['column']}{row1}" if prev_level else "Table 1!?"),
                ("current", cur_raw, f"Table 1!{cur_level['column']}{row1}" if cur_level else "Table 1!?"),
                ("percent", pct_raw, f"Table 2!{total_col['column']}{row2}" if (row2 is not None and total_col) else "Table 2!?"),
            ):
                if not is_number(raw):
                    missing_values.append(f"{state} {label} {addr}={raw!r}")

            same_sheet_percent_addr = (
                f"Table 2!{total_col['column']}{row2}"
                if (row2 is not None and total_col is not None)
                else "Table 2!?"
            )
            prev_addr = f"Table 1!{prev_level['column']}{row1}" if prev_level else "Table 1!?"
            cur_addr = f"Table 1!{cur_level['column']}{row1}" if cur_level else "Table 1!?"
            cross_addr = (
                f"Table 1!{cur_percent['column']}{row1}"
                if cur_percent is not None
                else "Table 1!?"
            )
            where = (
                f"地区={state_regions.get(state, '')}；"
                f"同页总增长率={same_sheet_percent_addr}；"
                f"前季实际GDP={prev_addr}；"
                f"当季实际GDP={cur_addr}；"
                f"表1当季总增长率={cross_addr}；"
                f"23项贡献（按表顺序）=" + ",".join(point_addresses)
            )
            states_out[state] = {
                "previous": prev_raw if is_number(prev_raw) else None,
                "current": cur_raw if is_number(cur_raw) else None,
                "percent": pct_raw if is_number(pct_raw) else None,
                "points": point_values,
                "where": where,
            }
            if is_number(cross_raw) and is_number(pct_raw) and cross_raw != pct_raw:
                errors.append(
                    f"{state}: Table 1 current percent {cross_raw!r} differs from Table 2 {pct_raw!r}"
                )

        if missing_values:
            errors.append("missing/non-numeric values: " + "; ".join(missing_values))
        if len(states_out) != 50:
            errors.append(f"expected 50 states, extracted {len(states_out)}")
        for state, item in states_out.items():
            if len(item["points"]) != 23:
                errors.append(
                    f"{state}: expected 23 contribution points, got {len(item['points'])}"
                )
        return headers, states_out, errors
    finally:
        workbook.close()


def parse_pdf(path: Path) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    errors: list[str] = []
    document = pymupdf.open(path)
    try:
        pages_out: list[dict[str, Any]] = []
        reference_pages: list[int] = []
        complete_pages: list[int] = []
        required_industry_markers = [
            "Agriculture, forestry, fishing, and hunting",
            "Mining, quarrying, and oil and gas extraction",
            "Utilities",
            "Construction",
            "Durable goods",
            "Nondurable goods",
            "Wholesale trade",
            "Retail trade",
            "Transportation and warehousing",
            "Information",
            "Finance and insurance",
            "Real estate and rental and leasing",
            "Professional, scientific, and technical services",
            "Management of companies and enterprises",
            "Administrative and support and waste management and remediation services",
            "Educational services",
            "Health care and social assistance",
            "Arts, entertainment, and recreation",
            "Accommodation and food services",
            "Other services (except government and government enterprises)",
            "Federal civilian",
            "Military",
            "State and local",
        ]
        for index, page in enumerate(document, start=1):
            text = page.get_text("text")
            normalized = re.sub(r"\s+", " ", text)
            states_present = sum(
                1
                for state in STATES
                if re.search(r"\b" + re.escape(state) + r"\b", normalized)
            )
            has_percentage_points = "Percentage points" in normalized
            has_required_industries = all(
                (
                    marker in normalized
                    or (
                        marker == "Arts, entertainment, and recreation"
                        and "Arts, entertain-ment, and recreation" in normalized
                    )
                )
                for marker in required_industry_markers
            )
            has_table_title = (
                "Contributions to Percent Change in Real Gross Domestic Product"
                in normalized
            )
            complete = (
                states_present == 50
                and has_percentage_points
                and has_required_industries
                and has_table_title
            )
            if complete:
                complete_pages.append(index)
            if "SQGDP11" in normalized:
                reference_pages.append(index)
            pages_out.append(
                {
                    "page": index,
                    "has_complete_state_industry_contributions": complete,
                    "states_present": states_present,
                    "has_percentage_points_header": has_percentage_points,
                    "has_required_industry_headers": has_required_industries,
                    "has_table_title": has_table_title,
                    "references_SQGDP11_only": (
                        "SQGDP11" in normalized and not complete
                    ),
                }
            )
        page_count = document.page_count
        notes = [f"PDF 共 {page_count} 页。"]
        if complete_pages:
            notes.append(
                "含完整分州行业贡献原表的页："
                + ", ".join(str(page) for page in complete_pages)
                + "。"
            )
        else:
            notes.append(
                "逐页检查：无任何一页含完整分州行业贡献原表（需同时含50州、23项行业贡献及 Percentage points 表头）；"
                "本 PDF 为发布稿正文，不是统计附表。"
            )
        if reference_pages:
            notes.append(
                "第 "
                + ", ".join(str(page) for page in reference_pages)
                + " 页仅出现 Table SQGDP11 名称/交互式数据应用指引，未列出分州贡献数值；不推断缺失数字。"
            )
        return pages_out, notes, errors
    finally:
        document.close()


def main() -> int:
    links = load_links()
    downloader = Downloader()
    cells: dict[str, Any] = {}
    for name, url in links.items():
        dest = WORKDIR / name
        download_error: str | None = None
        if not dest.exists():
            ok, download_error = downloader.download(url, dest)
        if not dest.exists():
            suffix = Path(name).suffix.lower()
            if suffix == ".xlsx":
                record = {
                    "sha256": None,
                    "error": download_error or "file missing",
                    "headers": {},
                    "states": {},
                }
            else:
                record = {
                    "sha256": None,
                    "error": download_error or "file missing",
                    "pages": [],
                    "notes": ["file missing; no PDF pages inspected"],
                }
            cells[name] = record
            continue

        digest = sha256_file(dest)
        suffix = dest.suffix.lower()
        if suffix == ".xlsx":
            try:
                headers, states, errors = parse_xlsx(dest)
            except Exception as exc:  # noqa: BLE001 - recorded in cells.json
                headers, states, errors = {}, {}, [f"{type(exc).__name__}: {exc}"]
            cells[name] = {
                "sha256": digest,
                "error": "; ".join(errors) if errors else None,
                "headers": headers,
                "states": states,
            }
        elif suffix == ".pdf":
            try:
                pages, notes, errors = parse_pdf(dest)
            except Exception as exc:  # noqa: BLE001 - recorded in cells.json
                pages, notes, errors = [], [f"PDF parse error: {exc}"], [f"{type(exc).__name__}: {exc}"]
            cells[name] = {
                "sha256": digest,
                "error": "; ".join(errors) if errors else None,
                "pages": pages,
                "notes": notes,
            }
        else:
            cells[name] = {
                "sha256": digest,
                "error": f"unsupported file type: {suffix}",
            }

    out_path = WORKDIR / "cells.json"
    out_path.write_text(
        json.dumps(cells, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    bad = [name for name, item in cells.items() if item.get("error")]
    print(f"wrote {out_path.name} with {len(cells)} entries; errors={len(bad)}")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
