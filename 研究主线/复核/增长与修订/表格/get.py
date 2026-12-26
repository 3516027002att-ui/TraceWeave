import hashlib
import json
import os
import re
import sys
import time
import zipfile
from pathlib import Path

import openpyxl
from openpyxl.utils import column_index_from_string, get_column_letter
import requests


ROOT = Path(__file__).resolve().parent
LINKS_FILE = ROOT / "links.json"
OUTPUT_FILE = ROOT / "cells.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_valid_xlsx(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        with zipfile.ZipFile(path) as zf:
            return "xl/workbook.xml" in set(zf.namelist())
    except (OSError, zipfile.BadZipFile):
        return False


def download_all(links: dict) -> dict:
    session = requests.Session()
    results = {}
    last_request_end = None

    for name, url in links.items():
        target = ROOT / name
        if is_valid_xlsx(target):
            results[name] = {"sha256": sha256_file(target), "error": ""}
            continue

        error = ""
        for attempt in range(2):
            if last_request_end is not None:
                wait = 1.0 - (time.monotonic() - last_request_end)
                if wait > 0:
                    time.sleep(wait)

            part = ROOT / (name + ".part")
            try:
                with session.get(
                    url,
                    timeout=20,
                    allow_redirects=False,
                    stream=True,
                ) as response:
                    if response.status_code != 200:
                        raise RuntimeError(f"HTTP {response.status_code}")
                    with part.open("wb") as out:
                        for chunk in response.iter_content(chunk_size=65536):
                            if chunk:
                                out.write(chunk)
                if not is_valid_xlsx(part):
                    raise RuntimeError("response is not a valid xlsx")
                os.replace(part, target)
                error = ""
                break
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                try:
                    part.unlink(missing_ok=True)
                except OSError:
                    pass
            finally:
                last_request_end = time.monotonic()

        results[name] = {
            "sha256": sha256_file(target) if is_valid_xlsx(target) else "",
            "error": error,
        }
        if error:
            print(f"{name}: {error}", file=sys.stderr)

    return results


def grid_value(grid: list, row: int, col: int):
    if row < 1 or row > len(grid):
        return None
    values = grid[row - 1]
    if col < 1 or col > len(values):
        return None
    return values[col - 1]


def parse_table(grid: list, sheet_name: str, year: str, quarter: str) -> dict:
    max_cols = max((len(row) for row in grid), default=0)
    matches = []
    for col in range(3, max_cols + 1):
        year_value = grid_value(grid, 3, col)
        quarter_value = grid_value(grid, 4, col)
        if year_value is None or quarter_value is None:
            continue
        if isinstance(year_value, (int, float)) and not isinstance(year_value, bool):
            year_ok = int(year_value) == int(year)
        else:
            year_ok = bool(re.search(rf"(?<!\d){re.escape(year)}(?!\d)", str(year_value)))
        parts = str(quarter_value).strip().split()
        quarter_ok = bool(parts) and parts[0].upper() == quarter
        if year_ok and quarter_ok:
            matches.append(col)

    if len(matches) != 1:
        raise ValueError(
            f"{sheet_name}: expected one column for {year} {quarter}, found {len(matches)}"
        )
    col = matches[0]
    column_letter = get_column_letter(col)

    title = grid_value(grid, 1, 1)
    if not isinstance(title, str) or not title.strip():
        raise ValueError(f"{sheet_name}: missing table title")

    year_value = grid_value(grid, 3, col)
    if isinstance(year_value, float) and year_value.is_integer():
        year_text = str(int(year_value))
    else:
        year_text = str(year_value).strip()
    period = f"{year_text} {str(grid_value(grid, 4, col)).strip()}"

    header_row = None
    for row in range(1, min(10, len(grid)) + 1):
        value = grid_value(grid, row, 1)
        if isinstance(value, str) and value.strip() == "Line":
            header_row = row
    if header_row is None:
        raise ValueError(f"{sheet_name}: missing column header rows")

    start_row = header_row + 1
    end_row = None
    for row in range(start_row, len(grid) + 1):
        line_value = grid_value(grid, row, 1)
        name_value = grid_value(grid, row, 2)
        if (
            isinstance(line_value, (int, float))
            and not isinstance(line_value, bool)
            and isinstance(name_value, str)
            and name_value.strip()
        ):
            end_row = row
    if end_row is None:
        raise ValueError(f"{sheet_name}: missing data rows")

    rows = []
    for row in range(start_row, end_row + 1):
        line_value = grid_value(grid, row, 1)
        name_value = grid_value(grid, row, 2)
        value = grid_value(grid, row, col)
        line_label = "" if line_value is None else str(line_value)
        row_name = "" if name_value is None else str(name_value)
        rows.append([row, line_label, row_name, value])

    return {
        "sheet": sheet_name,
        "column": column_letter,
        "title": title,
        "period": period,
        "rows": rows,
    }


def parse_workbook(path: Path) -> tuple[list, str]:
    match = re.match(r"^(\d{4})Q([1-4])_", path.name)
    if not match:
        raise ValueError(f"cannot parse year/quarter from {path.name}")
    year, quarter = match.group(1), f"Q{match.group(2)}"

    tables = []
    errors = []
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        for sheet_name in ("Table 1", "Table 2"):
            if sheet_name not in wb.sheetnames:
                errors.append(f"{sheet_name}: sheet not found")
                continue
            try:
                ws = wb[sheet_name]
                grid = [list(row) for row in ws.iter_rows(values_only=True)]
                tables.append(parse_table(grid, sheet_name, year, quarter))
            except Exception as exc:
                errors.append(f"{sheet_name}: {type(exc).__name__}: {exc}")
    finally:
        wb.close()
    return tables, "; ".join(errors)


def self_check(result: dict, links: dict) -> None:
    if list(result.keys()) != list(links.keys()):
        raise AssertionError("output file order or membership differs from links.json")

    for name, entry in result.items():
        if entry["sha256"] != sha256_file(ROOT / name):
            raise AssertionError(f"{name}: sha256 mismatch")
        tables = entry["tables"]
        if [table["sheet"] for table in tables] != ["Table 1", "Table 2"]:
            raise AssertionError(f"{name}: table order mismatch")
        expected_heights = {"Table 1": 45, "Table 2": 62}
        for table in tables:
            if table["column"] != "U":
                raise AssertionError(f"{name} {table['sheet']}: unexpected column")
            if len(table["rows"]) != expected_heights[table["sheet"]]:
                raise AssertionError(f"{name} {table['sheet']}: unexpected row count")
            row_numbers = [row[0] for row in table["rows"]]
            if row_numbers != list(range(5, 5 + len(row_numbers))):
                raise AssertionError(f"{name} {table['sheet']}: row addresses not contiguous")

    on_disk = json.loads(OUTPUT_FILE.read_text(encoding="utf-8"))
    if on_disk != result:
        raise AssertionError("cells.json does not round-trip")

    samples = [
        ("2024Q1_2.xlsx", "Table 1"),
        ("2025Q2_3.xlsx", "Table 2"),
    ]
    for name, sheet_name in samples:
        table = next(t for t in result[name]["tables"] if t["sheet"] == sheet_name)
        col = column_index_from_string(table["column"])
        wb = openpyxl.load_workbook(ROOT / name, read_only=True, data_only=True)
        try:
            ws = wb[sheet_name]
            grid = [list(row) for row in ws.iter_rows(values_only=True)]
        finally:
            wb.close()
        if table["title"] != grid_value(grid, 1, 1):
            raise AssertionError(f"{name} {sheet_name}: title mismatch")
        for row_number, line_label, row_name, value in table["rows"]:
            expected_label = grid_value(grid, row_number, 1)
            expected_name = grid_value(grid, row_number, 2)
            expected_value = grid_value(grid, row_number, col)
            if line_label != ("" if expected_label is None else str(expected_label)):
                raise AssertionError(f"{name} {sheet_name} row {row_number}: line label")
            if row_name != ("" if expected_name is None else str(expected_name)):
                raise AssertionError(f"{name} {sheet_name} row {row_number}: row name")
            if value != expected_value:
                raise AssertionError(f"{name} {sheet_name} row {row_number}: value")


def main() -> int:
    with LINKS_FILE.open("r", encoding="utf-8") as f:
        links = json.load(f)

    downloads = download_all(links)
    result = {}
    for name in links:
        download = downloads[name]
        entry = {
            "sha256": download["sha256"],
            "error": download["error"],
            "tables": [],
        }
        if not download["error"] and is_valid_xlsx(ROOT / name):
            try:
                tables, parse_error = parse_workbook(ROOT / name)
                entry["tables"] = tables
                entry["error"] = parse_error
            except Exception as exc:
                entry["error"] = f"{type(exc).__name__}: {exc}"
        result[name] = entry

    OUTPUT_FILE.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    self_check(result, links)

    total_tables = sum(len(entry["tables"]) for entry in result.values())
    total_rows = sum(
        len(table["rows"])
        for entry in result.values()
        for table in entry["tables"]
    )
    missing_markers = sum(
        1
        for entry in result.values()
        for table in entry["tables"]
        for row in table["rows"]
        if row[3] == "...."
    )
    null_cells = sum(
        1
        for entry in result.values()
        for table in entry["tables"]
        for row in table["rows"]
        if row[3] is None
    )
    error_files = [name for name, entry in result.items() if entry["error"]]
    print(
        f"files={len(result)} tables={total_tables} rows={total_rows} "
        f"missing_markers={missing_markers} null_cells={null_cells} "
        f"error_files={len(error_files)}"
    )
    return 1 if error_files else 0


if __name__ == "__main__":
    raise SystemExit(main())
