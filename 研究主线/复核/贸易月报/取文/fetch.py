#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fetch BEA trade releases under the stated offline-fetch constraints."""

import argparse
import hashlib
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent
LOG_PATH = ROOT / "requests.jsonl"
ARCHIVE_DIR = ROOT / "archive"
RAW_DIR = ROOT / "raw"

ARCHIVES = {
    "2024": "https://www.bea.gov/news/archive?field_related_product_target_id=496&created_1=3",
    "2025": "https://www.bea.gov/news/archive?field_related_product_target_id=496&created_1=2",
}
REPORT_PREFIXES = (
    "https://www.bea.gov/news/2024/",
    "https://www.bea.gov/news/2025/",
)
MONTHS = {
    "January": 1,
    "February": 2,
    "March": 3,
    "April": 4,
    "May": 5,
    "June": 6,
    "July": 7,
    "August": 8,
    "September": 9,
    "October": 10,
    "November": 11,
    "December": 12,
}
WANTED_MONTHS = [
    "2024-04", "2024-05", "2024-06", "2024-07", "2024-08", "2024-09",
    "2024-10", "2024-11", "2024-12",
    "2025-01", "2025-02", "2025-03", "2025-04", "2025-05", "2025-06",
]
TITLE_RE = re.compile(
    r"^U\.S\. International Trade in Goods and Services,\s+"
    r"(January|February|March|April|May|June|July|August|September|October|November|December)"
    r"(?:\s+and\s+Annual)?\s+(\d{4})$"
)

MAX_PAGE = 3 * 1024 * 1024
MAX_TOTAL = 20 * 1024 * 1024
TIMEOUT = 25
MIN_GAP = 1.05
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Connection": "close",
}


def utc_now():
    return datetime.now(timezone.utc)


def iso(dt):
    return dt.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def read_log():
    if not LOG_PATH.exists():
        return []
    entries = []
    raw = LOG_PATH.read_text(encoding="utf-8")
    for line in raw.splitlines():
        if not line.strip():
            continue
        try:
            entries.append(json.loads(line))
        except json.JSONDecodeError:
            # Keep the original log untouched; unreadable legacy lines are ignored.
            continue
    return entries


def append_log(entry):
    with LOG_PATH.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n")
        fh.flush()
        try:
            import os

            os.fsync(fh.fileno())
        except OSError:
            pass


def logged_bytes(entries):
    return sum(int(e.get("bytes") or 0) for e in entries if e.get("ok"))


def last_request_end(entries):
    for entry in reversed(entries):
        stamp = entry.get("ts")
        if not stamp:
            continue
        try:
            return datetime.fromisoformat(stamp.replace("Z", "+00:00"))
        except ValueError:
            continue
    return None


def wait_for_gap(entries):
    last = last_request_end(entries)
    if last is None:
        return
    delay = MIN_GAP - (utc_now() - last).total_seconds()
    if delay > 0:
        time.sleep(delay)


def checked_url(url):
    parts = urlsplit(url)
    if parts.scheme != "https" or parts.netloc != "www.bea.gov":
        raise ValueError("disallowed host/scheme")
    return url


def save_bytes(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def fetch_one(url, dest, phase, entries):
    """Perform at most one GET for url; never follow redirects or retry."""
    checked_url(url)
    seen = {e.get("url") for e in entries}
    if url in seen:
        return {"skipped": True, "url": url}

    used_total = logged_bytes(entries)
    if used_total >= MAX_TOTAL:
        return {"skipped": True, "url": url, "error": "total_size_limit_reached"}

    wait_for_gap(entries)
    started = utc_now()
    status = None
    content_type = ""
    location = ""
    body = b""
    error = ""
    try:
        resp = requests.get(
            url,
            headers=HEADERS,
            timeout=TIMEOUT,
            allow_redirects=False,
            stream=True,
        )
        status = resp.status_code
        content_type = resp.headers.get("Content-Type", "")
        location = resp.headers.get("Location", "")
        if status == 200:
            if "text/html" not in content_type.lower() and "application/xhtml+xml" not in content_type.lower():
                error = "unexpected_content_type:" + content_type[:120]
            else:
                chunks = []
                size = 0
                for chunk in resp.iter_content(chunk_size=65536):
                    if not chunk:
                        continue
                    size += len(chunk)
                    if size > MAX_PAGE:
                        error = "page_size_limit_exceeded"
                        break
                    if used_total + size > MAX_TOTAL:
                        error = "total_size_limit_exceeded"
                        break
                    chunks.append(chunk)
                if not error:
                    body = b"".join(chunks)
        elif 300 <= status < 400:
            error = "redirect_not_followed:" + str(status)
            if location:
                error += ":" + location[:200]
        else:
            error = "http_status:" + str(status)
        resp.close()
    except requests.RequestException as exc:
        error = "request_error:" + exc.__class__.__name__
    except Exception as exc:  # keep the log truthful for unexpected local errors
        error = "local_error:" + exc.__class__.__name__

    ended = utc_now()
    ok = bool(not error and status == 200 and body)
    if not ok and not error:
        error = "empty_body"
    sha = hashlib.sha256(body).hexdigest() if ok else ""
    if ok:
        save_bytes(dest, body)

    entry = {
        "ts": iso(ended),
        "start": iso(started),
        "phase": phase,
        "url": url,
        "status_code": status,
        "content_type": content_type,
        "ok": ok,
        "bytes": len(body) if ok else 0,
        "sha256": sha,
        "elapsed_ms": int((ended - started).total_seconds() * 1000),
        "error": error,
    }
    if location:
        entry["location"] = location
    append_log(entry)
    entries.append(entry)
    return entry


def fetch_archives():
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    entries = read_log()
    results = {}
    for year in ("2024", "2025"):
        url = ARCHIVES[year]
        dest = ARCHIVE_DIR / (year + ".html")
        if any(e.get("url") == url for e in entries):
            results[year] = {"skipped": True}
            continue
        results[year] = fetch_one(url, dest, "archive", entries)
    return results


def parse_archive_candidates():
    candidates = {}
    for year in ("2024", "2025"):
        path = ARCHIVE_DIR / (year + ".html")
        if not path.exists():
            continue
        soup = BeautifulSoup(path.read_bytes(), "html.parser")
        for a in soup.find_all("a", href=True):
            label = a.get_text(" ", strip=True)
            match = TITLE_RE.match(label)
            if not match:
                continue
            url = urljoin(ARCHIVES[year], a["href"])
            if not url.startswith(REPORT_PREFIXES):
                continue
            parts = urlsplit(url)
            if parts.scheme != "https" or parts.netloc != "www.bea.gov":
                continue
            month = "%04d-%02d" % (int(match.group(2)), MONTHS[match.group(1)])
            candidates.setdefault(month, []).append(
                {"url": url, "title": label, "archive": year}
            )
    selected = {}
    for month in WANTED_MONTHS:
        items = candidates.get(month, [])
        if not items:
            selected[month] = {"url": "", "title": "", "error": "not_found_in_archives"}
            continue
        # Prefer an unambiguous direct archive link; identical links are harmless.
        unique = []
        seen = set()
        for item in items:
            if item["url"] not in seen:
                seen.add(item["url"])
                unique.append(item)
        if len(unique) != 1:
            selected[month] = {
                "url": "",
                "title": "",
                "error": "ambiguous_archive_links",
                "candidates": unique,
            }
        else:
            selected[month] = unique[0]
    return selected


def fetch_reports():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    selected = parse_archive_candidates()
    entries = read_log()
    results = {}
    for month in WANTED_MONTHS:
        item = selected[month]
        url = item.get("url", "")
        if not url:
            results[month] = {"skipped": True, "error": item.get("error", "missing_url")}
            continue
        dest = RAW_DIR / (month + ".html")
        if any(e.get("url") == url for e in entries):
            results[month] = {"skipped": True, "url": url}
            continue
        results[month] = fetch_one(url, dest, "report", entries)
    return {"selected": selected, "results": results}


def extract_assets(raw, page_url):
    soup = BeautifulSoup(raw, "html.parser")
    article = soup.find("article")
    scope = None
    if article is not None:
        scope = article.select_one("div.tab-content") or article
    if scope is None:
        scope = soup
    assets = []
    for a in scope.find_all("a", href=True):
        href = a["href"].strip()
        if not href or href.startswith("#"):
            continue
        absolute = urljoin(page_url, href)
        if urlsplit(absolute).scheme.lower() not in ("http", "https"):
            continue
        text = a.get_text(" ", strip=True)
        assets.append([text, absolute])
    return assets


def extract_report_title(raw, fallback):
    soup = BeautifulSoup(raw, "html.parser")
    article = soup.find("article")
    if article is not None:
        for h1 in article.find_all("h1"):
            text = h1.get_text(" ", strip=True)
            if TITLE_RE.match(text):
                return text
    if soup.title is not None:
        text = soup.title.get_text(" ", strip=True)
        text = re.sub(r"\s*\|\s*U\.S\. Bureau of Economic Analysis \(BEA\)\s*$", "", text)
        if text:
            return text
    return fallback


def build_index():
    selected = parse_archive_candidates()
    log_by_url = {}
    for entry in read_log():
        if entry.get("url"):
            log_by_url[entry["url"]] = entry
    index = {}
    for month in WANTED_MONTHS:
        item = selected.get(month, {})
        url = item.get("url", "")
        archive_title = item.get("title", "")
        record = {
            "url": url,
            "title": archive_title,
            "sha256": "",
            "assets": [],
            "error": "",
        }
        if not url:
            record["error"] = item.get("error", "not_found_in_archives")
            index[month] = record
            continue
        entry = log_by_url.get(url)
        if entry is None:
            record["error"] = "not_fetched"
            index[month] = record
            continue
        if not entry.get("ok"):
            record["error"] = entry.get("error") or "fetch_failed"
            index[month] = record
            continue
        raw_path = RAW_DIR / (month + ".html")
        if not raw_path.exists():
            record["error"] = "raw_missing"
            index[month] = record
            continue
        raw = raw_path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != entry.get("sha256"):
            record["sha256"] = digest
            record["error"] = "sha256_mismatch_with_log"
            index[month] = record
            continue
        try:
            record["title"] = extract_report_title(raw, archive_title)
            record["assets"] = extract_assets(raw, url)
        except Exception as exc:
            record["sha256"] = digest
            record["error"] = "parse_error:" + exc.__class__.__name__
            index[month] = record
            continue
        record["sha256"] = digest
        index[month] = record
    return index


def write_index(index):
    dest = ROOT / "index.json"
    dest.write_text(
        json.dumps(index, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return dest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode", choices=("archives", "reports", "index", "all"), nargs="?", default="all"
    )
    args = parser.parse_args()
    if args.mode == "archives":
        print(json.dumps(fetch_archives(), ensure_ascii=False))
    elif args.mode == "reports":
        print(json.dumps(fetch_reports(), ensure_ascii=False))
    elif args.mode == "index":
        result = build_index()
        write_index(result)
        print(json.dumps({"months": len(result), "path": "index.json"}, ensure_ascii=False))
    else:
        fetch_archives()
        fetch_reports()
        result = build_index()
        write_index(result)
        print(json.dumps({"months": len(result), "path": "index.json"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
