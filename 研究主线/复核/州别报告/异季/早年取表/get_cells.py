#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Download the BEA workbooks listed in links.json and extract same-quarter
real-GDP and industry-contribution cells into cells.json.

Only files in the current working directory are read or written.  No macros
are executed and no web content other than the URLs in links.json is read.
"""
from __future__ import annotations

import gc
import hashlib
import json
import re
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import openpyxl
from openpyxl.utils import get_column_letter
import requests

BASE_DIR = Path(__file__).resolve().parent
LINKS_PATH = BASE_DIR / "links.json"
OUT_PATH = BASE_DIR / "cells.json"

STATES = sorted({
    "Alabama", "Alaska", "Arizona", "Arkansas", "California", "Colorado",
    "Connecticut", "Delaware", "District of Columbia", "Florida", "Georgia",
    "Hawaii", "Idaho", "Illinois", "Indiana", "Iowa", "Kansas", "Kentucky",
    "Louisiana", "Maine", "Maryland", "Massachusetts", "Michigan", "Minnesota",
    "Mississippi", "Missouri", "Montana", "Nebraska", "Nevada", "New Hampshire",
    "New Jersey", "New Mexico", "New York", "North Carolina", "North Dakota",
    "Ohio", "Oklahoma", "Oregon", "Pennsylvania", "Rhode Island",
    "South Carolina", "South Dakota", "Tennessee", "Texas", "Utah", "Vermont",
    "Virginia", "Washington", "West Virginia", "Wisconsin", "Wyoming",
})
STATE_SET = set(STATES)
MISSING_TOKENS = {"", ".......", "--", "—", "–", "n/a", "na", "null"}
EXCEL_ERROR_PREFIX = "#"


def norm_text(value: Any) -> str:
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def strip_brackets(text: str) -> str:
    return text.strip().strip("[]").strip()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def has_macro_project(path: Path) -> bool:
    try:
        with zipfile.ZipFile(path) as zf:
            return any(name.lower().endswith("vbaproject.bin") for name in zf.namelist())
    except Exception:
        return False


class OneRequestPerSecond:
    """Serialise requests and keep request starts at least one second apart."""

    def __init__(self) -> None:
        self._last_start: Optional[float] = None

    def before_request(self) -> None:
        now = time.monotonic()
        if self._last_start is not None:
            wait = 1.0 - (now - self._last_start)
            if wait > 0:
                time.sleep(wait)
        self._last_start = time.monotonic()


def download_if_missing(name: str, url: str, session: requests.Session,
                        limiter: OneRequestPerSecond) -> Optional[str]:
    """Download name from url if absent.  One retry only.  Returns error text."""
    path = BASE_DIR / name
    if path.exists() and path.stat().st_size > 0:
        return None
    last_error: Optional[str] = None
    for attempt in range(2):
        limiter.before_request()
        try:
            response = session.get(
                url,
                timeout=25,
                headers={"User-Agent": "Mozilla/5.0 (compatible; BEA-table-extractor/1.0)"},
            )
        except Exception as exc:  # network, timeout, TLS, etc.
            last_error = f"attempt {attempt + 1}: {type(exc).__name__}: {exc}"
            continue
        if response.status_code == 200 and response.content:
            path.write_bytes(response.content)
            return None
        last_error = f"attempt {attempt + 1}: HTTP {response.status_code}, {len(response.content)} bytes"
        # A refused page is reported, not bypassed.
    return last_error


class HeaderContext:
    """Propagated header cells for the rows above the first state row."""

    def __init__(self, ws, data_start: int, max_col: int) -> None:
        self.ws = ws
        self.data_start = data_start
        self.max_col = max_col
        self.merges = []
        self.lookup: Dict[Tuple[int, int], Any] = {}
        last_header_row = data_start - 1
        for rng in ws.merged_cells.ranges:
            if rng.min_row <= last_header_row:
                self.merges.append(rng)
                for r in range(rng.min_row, min(rng.max_row, last_header_row) + 1):
                    for c in range(rng.min_col, min(rng.max_col, max_col) + 1):
                        self.lookup[(r, c)] = rng
        self.grid: List[List[Any]] = [
            [None] * (max_col + 1) for _ in range(data_start)
        ]
        for r in range(1, data_start):
            for c in range(1, max_col + 1):
                rng = self.lookup.get((r, c))
                if rng is not None:
                    self.grid[r][c] = ws.cell(rng.min_row, rng.min_col).value
                else:
                    self.grid[r][c] = ws.cell(r, c).value

    def cell_coord(self, r: int, c: int) -> str:
        rng = self.lookup.get((r, c))
        if rng is not None:
            return f"{get_column_letter(rng.min_col)}{rng.min_row}"
        return f"{get_column_letter(c)}{r}"

    def values_in_col(self, c: int) -> List[Tuple[int, str]]:
        result: List[Tuple[int, str]] = []
        for r in range(2, self.data_start):
            txt = norm_text(self.grid[r][c])
            if txt:
                result.append((r, txt))
        return result


def state_rows_for(ws) -> Tuple[Dict[str, int], List[dict]]:
    rows: Dict[str, int] = {}
    errors: List[dict] = []
    for r in range(1, ws.max_row + 1):
        raw = ws.cell(r, 1).value
        if not isinstance(raw, str):
            continue
        name = norm_text(raw)
        if name in STATE_SET:
            if name in rows:
                errors.append({
                    "table": "state rows", "sheet": ws.title,
                    "cell": f"A{rows[name]} and A{r}",
                    "raw_value": name, "reason": "duplicate state row",
                })
            else:
                rows[name] = r
    return rows, errors


def sheet_title(ws) -> str:
    return norm_text(ws.cell(1, 1).value)


def first_data_row(ws, state_rows: Dict[str, int]) -> int:
    """The first data row is the United States aggregate; it precedes the states."""
    for r in range(1, ws.max_row + 1):
        if norm_text(ws.cell(r, 1).value) == "United States":
            return r
    return min(state_rows.values())


def trailing_notes(ws, last_state_row: int) -> Tuple[List[str], Optional[str]]:
    """Return notes below the last state row, excluding rows that contain data."""
    notes: List[str] = []
    for r in range(last_state_row + 1, ws.max_row + 1):
        nonempty = [ws.cell(r, c).value for c in range(1, ws.max_column + 1)
                    if ws.cell(r, c).value not in (None, "")]
        if not nonempty:
            continue
        # Overseas activity is a data row, not a note.
        if any(isinstance(v, (int, float)) and not isinstance(v, bool)
               for v in nonempty[1:]):
            continue
        first = norm_text(ws.cell(r, 1).value)
        if first:
            notes.append(first)
    source = None
    for note in reversed(notes):
        low = note.lower()
        if low.startswith("source") or "bureau of economic analysis" in low:
            source = note
            break
    return notes, source


def numeric_or_none(value: Any, sheet: str, cell: str, table: str,
                    field: str, errors: List[dict]) -> Optional[float]:
    if value is None:
        errors.append({
            "table": table, "sheet": sheet, "cell": cell, "field": field,
            "raw_value": None, "reason": "blank cell preserved as null",
        })
        return None
    if isinstance(value, bool):
        errors.append({
            "table": table, "sheet": sheet, "cell": cell, "field": field,
            "raw_value": value, "reason": "boolean is not a numeric observation",
        })
        return None
    if isinstance(value, (int, float)):
        return value
    text = norm_text(value)
    if text.lower() in MISSING_TOKENS:
        errors.append({
            "table": table, "sheet": sheet, "cell": cell, "field": field,
            "raw_value": text, "reason": "missing-value marker preserved as null",
        })
        return None
    errors.append({
        "table": table, "sheet": sheet, "cell": cell, "field": field,
        "raw_value": text, "reason": "non-numeric or spreadsheet error value preserved as null",
    })
    return None


def generic_table2_header(text: str) -> bool:
    low = norm_text(text).lower()
    if not low:
        return True
    if low.startswith("table 2."):
        return True
    if "seasonally adjusted at annual rates" in low:
        return True
    if low == "percentage points":
        return True
    if low.startswith("percent change in real gross domestic product by state"):
        return True
    if low.startswith("percent change in real gdp by state"):
        return True
    return False


def column_texts(ctx: HeaderContext, c: int) -> List[str]:
    vals: List[str] = []
    for _, txt in ctx.values_in_col(c):
        if txt not in vals:
            vals.append(txt)
    return vals


def period_info(texts: List[str]) -> Tuple[set, List[Tuple[int, str]]]:
    joined = " | ".join(texts)
    years = set(re.findall(r"(?<!\d)((?:19|20)\d{2})(?!\d)", joined))
    qmatches = re.findall(r"\bQ([1-4])([rp]?)\b", joined, flags=re.IGNORECASE)
    qs = [(int(q), suffix.lower()) for q, suffix in qmatches]
    return years, qs


def matches_period(texts: List[str], year: int, quarter: int) -> Tuple[bool, str]:
    years, qs = period_info(texts)
    if str(year) not in years:
        return False, ""
    for q, suffix in qs:
        if q == quarter:
            return True, f"{year}:Q{quarter}{suffix}"
    return False, ""


def first_cell_with_quarter(ctx: HeaderContext, c: int) -> str:
    for r in range(2, ctx.data_start):
        txt = norm_text(ctx.grid[r][c])
        if re.search(r"\bQ[1-4][rp]?\b", txt, flags=re.IGNORECASE):
            return ctx.cell_coord(r, c)
    return ""


def column_meta(ws, ctx: HeaderContext, c: int, label: str, unit: str,
                period: str) -> dict:
    letter = get_column_letter(c)
    header_cells = []
    for r in range(2, ctx.data_start):
        if norm_text(ctx.grid[r][c]):
            header_cells.append(ctx.cell_coord(r, c))
    # preserve order, remove duplicates
    header_cells = list(dict.fromkeys(header_cells))
    return {
        "sheet": ws.title,
        "column": letter,
        "column_address": letter,
        "header": label,
        "period": period,
        "unit": unit,
        "header_cells": header_cells,
    }


def parse_table1(ws, target_year: int, target_quarter: int,
                 errors: List[dict]) -> dict:
    page_errors: List[dict] = []
    state_rows, row_errors = state_rows_for(ws)
    page_errors.extend(row_errors)
    if not state_rows:
        raise ValueError("Table 1 contains no U.S. state rows")
    data_start = first_data_row(ws, state_rows)
    last_state_row = max(state_rows.values())
    ctx = HeaderContext(ws, data_start, ws.max_column)
    title = sheet_title(ws)

    all_texts = " | ".join(
        norm_text(ctx.grid[r][c])
        for r in range(2, data_start)
        for c in range(2, ws.max_column + 1)
    )
    has_levels = "millions of chained" in all_texts.lower()
    kind = "level_and_percent_change_real_gdp" if has_levels else "percent_change_real_gdp"
    season = "Seasonally adjusted at annual rates"
    low_all = all_texts.lower()
    if "seasonally adjusted at annual rates" not in low_all:
        season = ""

    real_cols: List[int] = []
    for c in range(2, ws.max_column + 1):
        texts = column_texts(ctx, c)
        low = " | ".join(texts).lower()
        if "real gross domestic product" in low:
            real_cols.append(c)

    # Fallback for percent-only tables: no section header cells, use non-rank data columns.
    candidate_cols = real_cols if has_levels else list(range(2, ws.max_column + 1))

    def pick(cands: List[int], field: str) -> Optional[int]:
        if len(cands) == 1:
            return cands[0]
        if len(cands) > 1:
            page_errors.append({
                "table": "Table 1", "sheet": ws.title, "field": field,
                "raw_value": [get_column_letter(c) for c in cands],
                "reason": "multiple matching columns; first selected and all addresses retained",
            })
            return cands[0]
        return None

    level_unit = ""
    for c in candidate_cols:
        for txt in column_texts(ctx, c):
            m = re.search(r"Millions of chained[^|]*?dollars", txt, flags=re.IGNORECASE)
            if m:
                level_unit = norm_text(m.group(0))
                break
        if level_unit:
            break
    percent_unit = "Percent change from preceding period"
    if has_levels:
        percent_unit += ", seasonally adjusted at annual rates (annualized)"
    elif season:
        percent_unit += ", seasonally adjusted at annual rates"

    previous_col: Optional[int] = None
    current_col: Optional[int] = None
    percent_col: Optional[int] = None
    meta_previous = None
    meta_current = None
    meta_percent = None

    if has_levels:
        prev_year = target_year if target_quarter > 1 else target_year - 1
        prev_quarter = target_quarter - 1 if target_quarter > 1 else 4
        prev_cands: List[int] = []
        curr_cands: List[int] = []
        pct_cands: List[int] = []
        for c in candidate_cols:
            texts = column_texts(ctx, c)
            low = " | ".join(texts).lower()
            if "rank" in low:
                continue
            is_level = "millions of chained" in low
            is_pct = "percent change from preceding" in low
            if is_level and matches_period(texts, prev_year, prev_quarter)[0]:
                prev_cands.append(c)
            if is_level and matches_period(texts, target_year, target_quarter)[0]:
                curr_cands.append(c)
            if is_pct and matches_period(texts, target_year, target_quarter)[0]:
                pct_cands.append(c)
        previous_col = pick(prev_cands, "previous")
        current_col = pick(curr_cands, "current")
        percent_col = pick(pct_cands, "percent")
        if previous_col is not None:
            _, label = matches_period(column_texts(ctx, previous_col), prev_year, prev_quarter)
            meta_previous = column_meta(
                ws, ctx, previous_col, label,
                level_unit + (", " + season if season else ""),
                f"{prev_year}:Q{prev_quarter}",
            )
            meta_previous["header_cell"] = first_cell_with_quarter(ctx, previous_col)
        if current_col is not None:
            _, label = matches_period(column_texts(ctx, current_col), target_year, target_quarter)
            meta_current = column_meta(
                ws, ctx, current_col, label,
                level_unit + (", " + season if season else ""),
                f"{target_year}:Q{target_quarter}",
            )
            meta_current["header_cell"] = first_cell_with_quarter(ctx, current_col)
        if percent_col is not None:
            _, label = matches_period(column_texts(ctx, percent_col), target_year, target_quarter)
            meta_percent = column_meta(
                ws, ctx, percent_col, label, percent_unit,
                f"{target_year}:Q{target_quarter}",
            )
            meta_percent["header_cell"] = first_cell_with_quarter(ctx, percent_col)
        if previous_col is None or current_col is None:
            page_errors.append({
                "table": "Table 1", "sheet": ws.title,
                "field": "previous/current real GDP level",
                "raw_value": None,
                "reason": "previous or current quarter real GDP level column not found",
            })
    else:
        pct_cands: List[int] = []
        for c in candidate_cols:
            texts = column_texts(ctx, c)
            if "rank" in " | ".join(texts).lower():
                continue
            if matches_period(texts, target_year, target_quarter)[0]:
                pct_cands.append(c)
        percent_col = pick(pct_cands, "percent")
        if percent_col is not None:
            _, label = matches_period(column_texts(ctx, percent_col), target_year, target_quarter)
            meta_percent = column_meta(
                ws, ctx, percent_col, label, percent_unit,
                f"{target_year}:Q{target_quarter}",
            )
            meta_percent["header_cell"] = first_cell_with_quarter(ctx, percent_col)
        page_errors.append({
            "table": "Table 1", "sheet": ws.title,
            "field": "previous/current real GDP level",
            "raw_value": None,
            "reason": "Table 1 reports percent changes only; no real GDP level columns are present in this workbook, so previous and current levels are preserved as null",
        })

    if percent_col is None:
        page_errors.append({
            "table": "Table 1", "sheet": ws.title, "field": "percent",
            "raw_value": None,
            "reason": "current-quarter annualized real GDP percent column not found",
        })

    state_values: Dict[str, dict] = {}
    for state in STATES:
        row = state_rows.get(state)
        if row is None:
            page_errors.append({
                "table": "Table 1", "sheet": ws.title, "field": "state",
                "raw_value": state, "reason": "state row missing from table",
            })
            state_values[state] = {
                "previous": None, "current": None, "percent": None,
                "_row": None, "_refs": [],
            }
            continue
        prev_val = None
        curr_val = None
        pct_val = None
        refs: List[str] = []
        if previous_col is not None:
            cell = f"{get_column_letter(previous_col)}{row}"
            prev_val = numeric_or_none(ws.cell(row, previous_col).value, ws.title,
                                       cell, "Table 1", "previous", page_errors)
            refs.append(f"previous=Table 1!{cell}")
        if current_col is not None:
            cell = f"{get_column_letter(current_col)}{row}"
            curr_val = numeric_or_none(ws.cell(row, current_col).value, ws.title,
                                       cell, "Table 1", "current", page_errors)
            refs.append(f"current=Table 1!{cell}")
        if percent_col is not None:
            cell = f"{get_column_letter(percent_col)}{row}"
            pct_val = numeric_or_none(ws.cell(row, percent_col).value, ws.title,
                                      cell, "Table 1", "percent", page_errors)
            refs.append(f"percent=Table 1!{cell}")
        state_values[state] = {
            "previous": prev_val, "current": curr_val, "percent": pct_val,
            "_row": row, "_refs": refs,
        }

    notes, source = trailing_notes(ws, last_state_row)
    page = {
        "table": "Table 1",
        "sheet": ws.title,
        "title": title,
        "unit": percent_unit if not has_levels else "Mixed: real GDP levels in millions of chained (2012) dollars and percent changes",
        "units": {
            "previous": (level_unit + (", " + season if season else "")) if has_levels else None,
            "current": (level_unit + (", " + season if season else "")) if has_levels else None,
            "percent": percent_unit,
        },
        "seasonal_adjustment": season or None,
        "columns": {
            "previous": meta_previous,
            "current": meta_current,
            "percent": meta_percent,
        },
        "footnotes": notes,
        "source": source,
        "errors": page_errors,
    }
    summary = {
        "sheets": [ws.title],
        "kind": kind,
        "units": page["units"],
        "columns": page["columns"],
    }
    return {
        "states": state_values,
        "page": page,
        "summary": summary,
        "errors": page_errors,
    }


def parse_table2(wb, errors: List[dict]) -> dict:
    sheets = []
    for ws in wb.worksheets:
        title = sheet_title(ws)
        if ws.title.startswith("Table 2") and title.startswith("Table 2."):
            sheets.append(ws)
    if not sheets:
        raise ValueError("no Table 2 sheets found")

    pages: List[dict] = []
    all_page_errors: List[dict] = []
    all_headers: List[dict] = []
    sheet_info: List[dict] = []
    gov_note = ""
    group_notes: List[str] = []

    for ws in sheets:
        page_errors: List[dict] = []
        state_rows, row_errors = state_rows_for(ws)
        page_errors.extend(row_errors)
        if not state_rows:
            raise ValueError(f"{ws.title} contains no U.S. state rows")
        data_start = first_data_row(ws, state_rows)
        last_state_row = max(state_rows.values())
        ctx = HeaderContext(ws, data_start, ws.max_column)

        unit_row = None
        for r in range(2, data_start):
            if any(norm_text(ctx.grid[r][c]).lower() == "percentage points"
                   for c in range(2, ws.max_column + 1)):
                unit_row = r
                break
        if unit_row is None:
            raise ValueError(f"{ws.title}: 'Percentage points' header row not found")
        contrib_cols = [
            c for c in range(2, ws.max_column + 1)
            if "percentage points" in norm_text(ctx.grid[unit_row][c]).lower()
        ]
        if not contrib_cols:
            raise ValueError(f"{ws.title}: no contribution columns found")

        seasonal = ""
        for r in range(2, data_start):
            for c in range(2, ws.max_column + 1):
                txt = norm_text(ctx.grid[r][c])
                if "seasonally adjusted at annual rates" in txt.lower():
                    seasonal = strip_brackets(txt)
                    break
            if seasonal:
                break

        page_headers: List[dict] = []
        for c in contrib_cols:
            candidates: List[Tuple[int, str]] = []
            for r in range(2, data_start):
                if r == unit_row:
                    continue
                raw = ctx.grid[r][c]
                txt = norm_text(raw)
                if not txt or generic_table2_header(txt):
                    continue
                # merged vertically: avoid duplicate adjacent copies
                if candidates and candidates[-1][1] == txt:
                    continue
                candidates.append((r, txt))
            if not candidates:
                leaf_row, leaf = 0, ""
            else:
                leaf_row, leaf = candidates[-1]
            leaf_addr = ctx.cell_coord(leaf_row, c) if leaf_row else ""

            group = None
            group_addr = None
            best_span = None
            for rng in ctx.merges:
                if rng.min_col <= c <= rng.max_col and rng.min_col < rng.max_col:
                    gtxt = norm_text(ctx.grid[rng.min_row][rng.min_col])
                    if not gtxt or generic_table2_header(gtxt):
                        continue
                    # innermost (smallest width; then lowest row) non-generic group
                    span = rng.max_col - rng.min_col + 1
                    key = (span, -rng.min_row)
                    if best_span is None or key < best_span:
                        best_span = key
                        group = gtxt
                        group_addr = f"{get_column_letter(rng.min_col)}{rng.min_row}"
            if group and leaf and group.lower() in leaf.lower():
                # A leaf already naming the group is not a subitem.
                group_for_entry = None
            else:
                group_for_entry = group
            qualified = f"{group_for_entry} — {leaf}" if group_for_entry else leaf
            entry = {
                "index": len(all_headers) + 1,
                "sheet": ws.title,
                "column": get_column_letter(c),
                "column_address": get_column_letter(c),
                "header": leaf,
                "qualified_header": qualified,
                "group": group_for_entry,
                "header_cell": leaf_addr,
                "group_cell": group_addr if group_for_entry else None,
            }
            page_headers.append(entry)
            all_headers.append(entry)
        sheet_info.append({
            "ws": ws,
            "state_rows": state_rows,
            "contrib_cols": contrib_cols,
            "headers": page_headers,
            "page_errors": page_errors,
        })
        pages.append({
            "table": "Table 2",
            "sheet": ws.title,
            "title": sheet_title(ws),
            "unit": "Percentage points",
            "units": {
                "contributions": "Percentage points",
                "seasonal_adjustment": seasonal or None,
            },
            "seasonal_adjustment": seasonal or None,
            "industry_headers": page_headers,
            "column_addresses": [get_column_letter(c) for c in contrib_cols],
            "overall_percent_column": (
                {"column": "B", "header": norm_text(ctx.grid[unit_row][2])}
                if unit_row is not None and 2 not in contrib_cols else None
            ),
            "footnotes": [],
            "source": None,
            "errors": page_errors,
        })

    # Notes and state point values per page.
    for page, info in zip(pages, sheet_info):
        ws = info["ws"]
        last_state_row = max(info["state_rows"].values()) if info["state_rows"] else 0
        notes, source = trailing_notes(ws, last_state_row)
        page["footnotes"] = notes
        page["source"] = source
        all_page_errors.extend(info["page_errors"])

    # Government/group annotations, based only on raw headers.
    def is_government_column(h: dict) -> bool:
        header = h["header"].lower()
        group = (h["group"] or "").lower()
        if "other services" in header:
            return False
        if group == "government":
            return True
        return header == "government" or header.startswith("government and government enterprises")

    gov_headers = [h for h in all_headers if is_government_column(h)]
    if len(gov_headers) == 1:
        gov_note = (
            "This workbook reports government as one contribution column "
            f"('{gov_headers[0]['qualified_header']}'); no Federal civilian/Military/"
            "State and local split is present. It is retained as-is, with no rows added."
        )
    elif (len(gov_headers) == 3 and
          all((h["group"] or "").lower() == "government" for h in gov_headers)):
        gov_note = (
            "This workbook has a 'Government' group header spanning three retained "
            "contribution columns: Federal civilian, Military, and State and local. "
            "The group header is not a separate data column and is not counted or "
            "repeated; all three subcolumns are kept (23 industry columns total)."
        )
    elif gov_headers:
        gov_note = (
            f"This workbook contains {len(gov_headers)} government-related columns; "
            "every data column is retained once, and group headers are not counted as data columns."
        )
    else:
        gov_note = "No government-related contribution column was found."

    mfg_groups = [
        h for h in all_headers
        if (h["group"] or "").lower() == "manufacturing"
    ]
    if mfg_groups:
        group_notes.append(
            "A 'Manufacturing' group header spans the retained Durable goods and "
            "Nondurable goods contribution columns; the group header is not a separate "
            "data column and is not counted again."
        )
    for note in [gov_note] + group_notes:
        if note and note not in group_notes:
            group_notes.append(note)

    # Extract contribution points for every state.
    state_points: Dict[str, dict] = {}
    for state in STATES:
        points: List[Any] = []
        refs: List[str] = []
        for info in sheet_info:
            ws = info["ws"]
            row = info["state_rows"].get(state)
            cols = info["contrib_cols"]
            if not cols:
                continue
            first_col = get_column_letter(cols[0])
            last_col = get_column_letter(cols[-1])
            if row is None:
                for _ in cols:
                    points.append(None)
                refs.append(f"{ws.title}!{first_col}?:{last_col}?")
                all_page_errors.append({
                    "table": "Table 2", "sheet": ws.title, "field": "state",
                    "raw_value": state, "reason": "state row missing; contribution values preserved as null",
                })
                continue
            for entry, c in zip(info["headers"], cols):
                cell = f"{get_column_letter(c)}{row}"
                val = numeric_or_none(ws.cell(row, c).value, ws.title, cell,
                                      "Table 2", f"points[{len(points) + 1}]",
                                      all_page_errors)
                points.append(val)
            ref = f"{ws.title}!{first_col}{row}:{last_col}{row}"
            refs.append(ref)
        state_points[state] = {"points": points, "refs": refs}

    summary = {
        "sheets": [ws.title for ws in sheets],
        "unit": "Percentage points",
        "industry_count": len(all_headers),
        "industry_headers": all_headers,
        "government_note": gov_note,
        "group_notes": group_notes,
    }
    return {
        "states": state_points,
        "pages": pages,
        "summary": summary,
        "errors": all_page_errors,
    }


def parse_workbook(path: Path, name: str, url: str) -> dict:
    sha = sha256_file(path)
    top_error: Optional[str] = None
    all_errors: List[dict] = []
    pages: List[dict] = []
    headers: Dict[str, Any] = {
        "source_url": url,
        "original_filename": Path(url.split("?")[0]).name,
        "local_filename": name,
        "pages": [],
        "table1": None,
        "table2": None,
        "footnotes": [],
        "errors": [],
    }
    states_out: Dict[str, dict] = {}

    match = re.match(r"^(\d{4})Q([1-4])\.xlsx$", name, flags=re.IGNORECASE)
    if not match:
        return {
            "sha256": sha, "error": "filename does not identify a year and quarter",
            "headers": headers, "states": {},
        }
    target_year, target_quarter = int(match.group(1)), int(match.group(2))

    if has_macro_project(path):
        return {
            "sha256": sha,
            "error": "workbook contains a VBA macro project; refused without opening",
            "headers": headers, "states": {},
        }

    wb = None
    try:
        wb = openpyxl.load_workbook(
            filename=str(path), data_only=True, read_only=False,
            keep_vba=False, keep_links=False,
        )
        t1_sheets = [ws for ws in wb.worksheets
                     if sheet_title(ws).startswith("Table 1.")]
        if not t1_sheets:
            raise ValueError("Table 1 sheet not found")
        t1_ws = t1_sheets[0]
        t1_errors: List[dict] = []
        try:
            t1 = parse_table1(t1_ws, target_year, target_quarter, t1_errors)
        except Exception as exc:
            t1_errors.append({
                "table": "Table 1", "sheet": t1_ws.title,
                "raw_value": None, "reason": f"{type(exc).__name__}: {exc}",
            })
            top_error = f"Table 1 parse error: {type(exc).__name__}: {exc}"
            t1 = {"states": {s: {"previous": None, "current": None, "percent": None,
                                 "_row": None, "_refs": []} for s in STATES},
                  "page": {"table": "Table 1", "sheet": t1_ws.title,
                           "title": sheet_title(t1_ws), "footnotes": [], "source": None,
                           "errors": t1_errors},
                  "summary": {"sheets": [t1_ws.title], "errors": t1_errors},
                  "errors": t1_errors}

        t2_errors: List[dict] = []
        try:
            t2 = parse_table2(wb, t2_errors)
        except Exception as exc:
            t2_errors.append({
                "table": "Table 2", "raw_value": None,
                "reason": f"{type(exc).__name__}: {exc}",
            })
            top_error = ((top_error + "; ") if top_error else "") + \
                        f"Table 2 parse error: {type(exc).__name__}: {exc}"
            t2 = {"states": {s: {"points": [], "refs": []} for s in STATES},
                  "pages": [], "summary": {"sheets": [], "industry_count": 0,
                                           "industry_headers": [], "errors": t2_errors},
                  "errors": t2_errors}

        pages.extend(t1.get("pages", []) if "pages" in t1 else [t1["page"]])
        pages.extend(t2.get("pages", []))
        headers["table1"] = t1.get("summary")
        headers["table2"] = t2.get("summary")

        all_errors.extend(t1.get("errors", []))
        all_errors.extend(t2.get("errors", []))
        # Page error lists are the same objects as table-level errors; keep one copy.
        unique_errors = []
        seen = set()
        for err in all_errors:
            key = json.dumps(err, ensure_ascii=False, sort_keys=True)
            if key not in seen:
                seen.add(key)
                unique_errors.append(err)
        headers["errors"] = unique_errors

        footnotes: List[str] = []
        for page in pages:
            for note in page.get("footnotes", []):
                if note not in footnotes:
                    footnotes.append(note)
        headers["footnotes"] = footnotes
        headers["pages"] = pages

        for state in STATES:
            t1v = t1["states"].get(state, {})
            t2v = t2["states"].get(state, {})
            refs = list(t1v.get("_refs", []))
            refs.extend(t2v.get("refs", []))
            states_out[state] = {
                "previous": t1v.get("previous"),
                "current": t1v.get("current"),
                "percent": t1v.get("percent"),
                "points": t2v.get("points", []),
                "where": "; ".join(refs),
            }
    except Exception as exc:
        top_error = ((top_error + "; ") if top_error else "") + \
                    f"{type(exc).__name__}: {exc}"
        headers["errors"] = [{"raw_value": None, "reason": top_error}]
        states_out = {
            state: {"previous": None, "current": None, "percent": None,
                    "points": [], "where": ""}
            for state in STATES
        }
    finally:
        if wb is not None:
            try:
                wb.close()
            except Exception:
                pass

    return {"sha256": sha, "error": top_error, "headers": headers, "states": states_out}


def main(only: Optional[List[str]] = None) -> int:
    links = json.loads(LINKS_PATH.read_text(encoding="utf-8"))
    names = list(links.keys())
    if only:
        names = [n for n in names if n in set(only)]
    session = requests.Session()
    limiter = OneRequestPerSecond()
    results: Dict[str, Any] = {}
    for name in names:
        url = links[name]
        path = BASE_DIR / name
        dl_error = download_if_missing(name, url, session, limiter)
        if dl_error:
            results[name] = {
                "sha256": sha256_file(path) if path.exists() else None,
                "error": "download failed after one retry: " + dl_error,
                "headers": {
                    "source_url": url,
                    "original_filename": Path(url.split("?")[0]).name,
                    "local_filename": name,
                    "pages": [], "table1": None, "table2": None,
                    "footnotes": [], "errors": [{"reason": dl_error}],
                },
                "states": {},
            }
            continue
        try:
            results[name] = parse_workbook(path, name, url)
        except Exception as exc:
            results[name] = {
                "sha256": sha256_file(path) if path.exists() else None,
                "error": f"{type(exc).__name__}: {exc}",
                "headers": {
                    "source_url": url,
                    "original_filename": Path(url.split("?")[0]).name,
                    "local_filename": name,
                    "pages": [], "table1": None, "table2": None,
                    "footnotes": [], "errors": [{"reason": f"{type(exc).__name__}: {exc}"}],
                },
                "states": {},
            }
        # Release workbook allocations before the next file (keep memory low).
        gc.collect()
    OUT_PATH.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    ok = sum(1 for v in results.values() if not v.get("error"))
    err = len(results) - ok
    print(f"wrote {OUT_PATH} ({len(results)} files: {ok} without file-level error, {err} with error)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
