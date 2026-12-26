from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import time
from datetime import date, datetime, time as dt_time, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

import requests
from openpyxl import load_workbook

ROOT = Path.cwd()
LINKS_FILE = ROOT / "links.json"
REQUESTS_LOG = ROOT / "requests.jsonl"
SHEET_FILE = ROOT / "sheet.json"
MISSING_FILE = ROOT / "missing.json"

REQUEST_TIMEOUT_SECONDS = 30
REQUEST_START_INTERVAL = 1.6  # strictly greater than the required 1.5 seconds
MAX_ATTEMPTS_PER_FILE = 2  # one initial request plus at most one retry


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def append_request_log(record: dict[str, Any]) -> None:
    with REQUESTS_LOG.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        fh.flush()


def load_attempt_counts() -> dict[str, int]:
    counts: dict[str, int] = {}
    if not REQUESTS_LOG.exists():
        return counts
    try:
        with REQUESTS_LOG.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(record, dict):
                    continue
                name = record.get("file")
                if isinstance(name, str) and name:
                    counts[name] = counts.get(name, 0) + 1
    except OSError:
        return counts
    return counts


def safe_key(name: Any) -> bool:
    return (
        isinstance(name, str)
        and bool(name)
        and Path(name).name == name
        and "/" not in name
        and "\\" not in name
        and name not in {".", ".."}
    )


def make_log_record(
    *,
    started_utc: str,
    url: str,
    name: str,
    status_code: int | None,
    sha256: str | None,
    byte_count: int | None,
    error: str,
) -> dict[str, Any]:
    return {
        "time": started_utc,
        "url": url,
        "file": name,
        "status_code": status_code,
        "sha256": sha256,
        "bytes": byte_count,
        "error": error,
    }


def request_and_store(
    session: requests.Session,
    *,
    url: str,
    name: str,
    last_request_start: float | None,
) -> tuple[bool, str, float]:
    """Perform one request without following redirects, log it, and save on HTTP 200."""
    if last_request_start is not None:
        wait_for = (last_request_start + REQUEST_START_INTERVAL) - time.monotonic()
        if wait_for > 0:
            time.sleep(wait_for)

    last_request_start = time.monotonic()
    started_utc = utc_now_iso()

    response: requests.Response | None = None
    status_code: int | None = None
    sha256_hex: str | None = None
    byte_count: int | None = None
    error = ""
    target = ROOT / name
    part = ROOT / (name + ".part")
    try:
        response = session.get(
            url,
            timeout=REQUEST_TIMEOUT_SECONDS,
            allow_redirects=False,
            stream=True,
        )
        status_code = response.status_code

        if status_code == 200:
            digest = hashlib.sha256()
            total = 0
            try:
                with part.open("wb") as fh:
                    for chunk in response.iter_content(chunk_size=1024 * 128):
                        if not chunk:
                            continue
                        fh.write(chunk)
                        digest.update(chunk)
                        total += len(chunk)
            except Exception:
                try:
                    part.unlink(missing_ok=True)
                except OSError:
                    pass
                raise
            os.replace(part, target)
            sha256_hex = digest.hexdigest()
            byte_count = total
            return True, "", last_request_start

        # Non-200 responses are failures and are logged but never saved as originals.
        digest = hashlib.sha256()
        total = 0
        for chunk in response.iter_content(chunk_size=1024 * 128):
            if chunk:
                digest.update(chunk)
                total += len(chunk)
        sha256_hex = digest.hexdigest()
        byte_count = total
        if 300 <= status_code < 400:
            location = response.headers.get("Location", "")
            error = f"HTTP {status_code} redirect not followed"
            if location:
                error += f": {location}"
        else:
            error = f"HTTP {status_code}"
        return False, error, last_request_start
    except Exception as exc:
        try:
            part.unlink(missing_ok=True)
        except OSError:
            pass
        error = f"{type(exc).__name__}: {exc}"
        return False, error, last_request_start
    finally:
        if response is not None:
            response.close()
        record = make_log_record(
            started_utc=started_utc,
            url=url,
            name=name,
            status_code=status_code,
            sha256=sha256_hex,
            byte_count=byte_count,
            error=error,
        )
        append_request_log(record)


def download_originals(links: dict[str, str], limit: int | None) -> dict[str, str]:
    items = list(links.items())
    if limit is not None:
        items = items[: max(0, limit)]

    attempts = load_attempt_counts()
    download_errors: dict[str, str] = {}
    session = requests.Session()
    session.max_redirects = 0
    adapter = requests.adapters.HTTPAdapter(max_retries=0)
    session.mount("https://", adapter)
    session.mount("http://", adapter)

    last_request_start: float | None = None
    try:
        for name, url in items:
            if not safe_key(name) or not isinstance(url, str) or not url:
                download_errors[str(name)] = "invalid links.json entry"
                continue

            target = ROOT / name
            if target.is_file() and target.stat().st_size > 0:
                # Existing successful original: never download it again.
                continue

            used = attempts.get(name, 0)
            remaining = max(0, MAX_ATTEMPTS_PER_FILE - used)
            if remaining == 0:
                download_errors[name] = (
                    f"missing after {MAX_ATTEMPTS_PER_FILE} logged attempts; no request made"
                )
                continue

            last_error = ""
            succeeded = False
            for _ in range(remaining):
                attempts[name] = attempts.get(name, 0) + 1
                ok, err, last_request_start = request_and_store(
                    session,
                    url=url,
                    name=name,
                    last_request_start=last_request_start,
                )
                if ok:
                    succeeded = True
                    break
                last_error = err
            if not succeeded:
                download_errors[name] = last_error or "download failed"
    finally:
        session.close()
    return download_errors


def _normalise_cell_value(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, dt_time):
        return value.isoformat()
    if isinstance(value, timedelta):
        total_microseconds = (
            value.days * 86400 * 1_000_000
            + value.seconds * 1_000_000
            + value.microseconds
        )
        sign = "-" if total_microseconds < 0 else ""
        total_microseconds = abs(total_microseconds)
        whole_seconds, micros = divmod(total_microseconds, 1_000_000)
        days, rem = divmod(whole_seconds, 86400)
        hours, rem = divmod(rem, 3600)
        minutes, seconds = divmod(rem, 60)
        hours += days * 24
        fraction = f".{micros:06d}".rstrip("0").rstrip(".") if micros else ""
        return f"{sign}P{hours}H{minutes}M{seconds}{fraction}S"
    if isinstance(value, Decimal):
        return format(value, "f")
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, (str, int, float)):
        return value
    return str(value)


def _name_looks_like_exhibit1(name: str) -> bool:
    if name.strip().lower() in {"1", "01"}:
        return True
    normal = re.sub(r"\s+", " ", name.strip()).lower()
    normal = normal.replace(".", " ").replace(":", " ").replace("-", " ")
    normal = re.sub(r"\s+", " ", normal).strip()
    return bool(re.match(r"^(?:exhibit|exh|ex)\s*0*1(?:\b|$)", normal))


def _sheet_contains_exhibit1_text(ws: Any) -> bool:
    try:
        max_row = min(int(ws.max_row or 1), 40)
        max_col = min(int(ws.max_column or 1), 30)
        for row in ws.iter_rows(
            min_row=1, max_row=max_row, min_col=1, max_col=max_col, values_only=True
        ):
            for value in row:
                if isinstance(value, str) and re.search(r"\bexhibit\s*0*1\b", value, re.I):
                    return True
    except Exception:
        return False
    return False


def choose_exhibit1_sheet(wb: Any) -> str:
    visible = [name for name in wb.sheetnames if wb[name].sheet_state == "visible"]
    for name in visible:
        if _name_looks_like_exhibit1(name):
            return name
    for name in visible:
        if _sheet_contains_exhibit1_text(wb[name]):
            return name
    return ""


def extract_xlsx(path: Path, download_error: str | None) -> dict[str, Any]:
    sheets: list[str] = []
    selected = ""
    cells: list[list[Any]] = []
    error = ""
    wb = None
    try:
        if not path.is_file():
            raise FileNotFoundError(f"missing original: {download_error or 'file not found'}")
        wb = load_workbook(filename=path, read_only=True, data_only=False, keep_links=False)
        sheets = list(wb.sheetnames)
        selected = choose_exhibit1_sheet(wb)
        if not selected:
            raise LookupError("no visible Exhibit 1 worksheet found")
        ws = wb[selected]
        for row in ws.iter_rows():
            for cell in row:
                value = cell.value
                if value is None:
                    continue
                cells.append(
                    [cell.coordinate, _normalise_cell_value(value), cell.number_format]
                )
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    finally:
        if wb is not None:
            try:
                wb.close()
            except Exception:
                pass
    return {
        "sheets": sheets,
        "sheet": selected,
        "cells": cells,
        "error": error,
    }


def build_sheet_json(
    links: dict[str, str], limit: int | None, download_errors: dict[str, str]
) -> list[dict[str, str]]:
    items = list(links.items())
    if limit is not None:
        items = items[: max(0, limit)]

    report: dict[str, Any] = {}
    missing: list[dict[str, str]] = []
    for name, url in items:
        if not isinstance(name, str) or not name.lower().endswith(".xlsx"):
            if safe_key(name) and not (ROOT / name).is_file():
                missing.append(
                    {"file": name, "url": str(url), "error": download_errors.get(name, "missing")}
                )
            continue
        report[name] = extract_xlsx(ROOT / name, download_errors.get(name))
        if not (ROOT / name).is_file():
            missing.append(
                {
                    "file": name,
                    "url": str(url),
                    "error": download_errors.get(name, report[name].get("error", "missing")),
                }
            )

    # Include failed PDFs in missing.json as well.
    for name, url in items:
        if not isinstance(name, str) or name.lower().endswith(".xlsx"):
            continue
        if not safe_key(name):
            missing.append({"file": str(name), "url": str(url), "error": "invalid file name"})
        elif not (ROOT / name).is_file():
            already = any(item.get("file") == name for item in missing)
            if not already:
                missing.append(
                    {
                        "file": name,
                        "url": str(url),
                        "error": download_errors.get(name, "missing"),
                    }
                )

    temp = ROOT / "sheet.json.tmp"
    with temp.open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2, allow_nan=False)
        fh.write("\n")
    os.replace(temp, SHEET_FILE)

    if missing:
        with MISSING_FILE.open("w", encoding="utf-8", newline="\n") as fh:
            json.dump(missing, fh, ensure_ascii=False, indent=2, allow_nan=False)
            fh.write("\n")
    else:
        try:
            MISSING_FILE.unlink(missing_ok=True)
        except OSError:
            pass
    return missing


def main() -> int:
    parser = argparse.ArgumentParser(description="Download BEA originals and extract Exhibit 1.")
    parser.add_argument("--limit", type=int, default=None, help="process only first N links")
    args = parser.parse_args()

    with LINKS_FILE.open("r", encoding="utf-8") as fh:
        links = json.load(fh)
    if not isinstance(links, dict) or not links:
        raise SystemExit("links.json must be a non-empty object")

    download_errors = download_originals(links, args.limit)
    missing = build_sheet_json(links, args.limit, download_errors)
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
