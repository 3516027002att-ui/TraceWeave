#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fetch and extract BEA state GDP quarterly news releases (2019Q1-2022Q4)."""

import argparse
import hashlib
import json
import re
import sys
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode, urljoin, urlparse, urlunparse

import requests
from bs4 import BeautifulSoup

BASE = "https://www.bea.gov"
ARCHIVE_URL = BASE + "/news/archive"
DATA_URL = BASE + "/data/gdp/gdp-state"

YEARS = [2019, 2020, 2021, 2022, 2023]
TARGET_QUARTERS = [f"{y}Q{q}" for y in range(2019, 2023) for q in range(1, 5)]
MAX_ARCHIVE_PAGES_PER_YEAR = 4
MAX_REQUESTS = 65
TIMEOUT_SECONDS = 16
MIN_INTERVAL_SECONDS = 1.05

ROOT = Path(__file__).resolve().parent
RAW_ROOT = ROOT / "raw"
ARCHIVE_RAW = RAW_ROOT / "archive"
RELEASE_RAW = RAW_ROOT / "releases"
LOG_PATH = ROOT / "fetched.json"

ATTACHMENT_SUFFIXES = (
    ".pdf", ".xlsx", ".xls", ".xlsm", ".csv", ".zip",
    ".jpg", ".jpeg", ".png", ".gif", ".svg", ".doc", ".docx",
)

QUARTER_WORDS = {
    "first": 1, "1st": 1,
    "second": 2, "2nd": 2,
    "third": 3, "3rd": 3,
    "fourth": 4, "4th": 4,
}

NUMBER_WORDS = (
    "one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    "thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|"
    "twenty|thirty|forty|fifty"
)

CATEGORY_PATTERNS = [
    (
        "state_count",
        re.compile(
            r"\b(?:"
            r"(?:\d+|" + NUMBER_WORDS + r")\s+(?:of\s+the\s+)?states?"
            r"|(?:all|most|every|many|several|some|few)\s+(?:\d+\s+)?states?"
            r"|number\s+of\s+states?"
            r"|states?\s+and\s+(?:the\s+)?district\s+of\s+columbia"
            r"|district\s+of\s+columbia"
            r")\b",
            re.IGNORECASE,
        ),
    ),
    (
        "industry",
        re.compile(
            r"\b(?:"
            r"industr(?:y|ies)"
            r"|mining|quarrying|oil\s+and\s+gas|agriculture|forestry|fishing|hunting"
            r"|construction|manufacturing|wholesale|retail|transportation|warehousing"
            r"|utilities|information|finance|insurance|real\s+estate|rental|leasing"
            r"|professional|scientific|technical|management|administrative|waste"
            r"|educational\s+services|health\s+care|social\s+assistance|arts"
            r"|entertainment|recreation|accommodation|food\s+services|government|sector"
            r")\b",
            re.IGNORECASE,
        ),
    ),
    (
        "growth",
        re.compile(
            r"\b(?:"
            r"grow|grows|grew|growing|growth"
            r"|increas(?:e|es|ed|ing)"
            r"|rise|rises|rose|rising"
            r"|gain|gains|gained|gaining"
            r"|expand|expands|expanded|expanding|expansion"
            r"|advanc(?:e|es|ed|ing)"
            r"|higher|upward|up"
            r")\b",
            re.IGNORECASE,
        ),
    ),
    (
        "decline",
        re.compile(
            r"\b(?:"
            r"declin(?:e|es|ed|ing)"
            r"|decreas(?:e|es|ed|ing)"
            r"|fell|fall|falls|falling"
            r"|drop|drops|dropped|dropping"
            r"|lower|downward|down"
            r"|contract|contracts|contracted|contracting|contraction"
            r"|loss|losses|lost"
            r")\b",
            re.IGNORECASE,
        ),
    ),
    (
        "leading",
        re.compile(
            r"\b(?:"
            r"lead|leads|leading|led"
            r"|largest|biggest|greatest|highest|top"
            r"|primarily|mainly|mostly|primary"
            r"|contribut(?:e|es|ed|ing|ion)"
            r"|account(?:ed|s)?\s+for"
            r")\b",
            re.IGNORECASE,
        ),
    ),
    (
        "offset",
        re.compile(
            r"\b(?:"
            r"offset|offsets|offsetting|offsetted"
            r"|partially\s+offset|partly\s+offset"
            r"|counterbalanc(?:e|es|ed|ing)"
            r")\b",
            re.IGNORECASE,
        ),
    ),
]


def normalize_text(value):
    if value is None:
        return ""
    text = unicodedata.normalize("NFKC", str(value))
    text = re.sub(r"\s+", " ", text).strip()
    return text


def canonical_www(url):
    parsed = urlparse(url)
    if parsed.netloc.lower() == "bea.gov":
        parsed = parsed._replace(netloc="www.bea.gov")
    return urlunparse(parsed)


def is_allowed_url(url):
    try:
        parsed = urlparse(url)
    except ValueError:
        return False
    if parsed.scheme != "https":
        return False
    if parsed.netloc.lower() not in ("www.bea.gov", "bea.gov"):
        return False
    path = parsed.path
    if path.lower().endswith(ATTACHMENT_SUFFIXES):
        return False
    if path == "/news/archive":
        return True
    if path.startswith("/news/archive/"):
        return False
    if path == "/data/gdp/gdp-state":
        return True
    if path.startswith("/news/") and path != "/news/":
        return True
    return False


def archive_query_url(created_value, page):
    params = [
        ("field_related_product_target_id", "461"),
        ("created_1", str(created_value)),
        ("title", ""),
    ]
    if page > 0:
        params.append(("page", str(page)))
    return ARCHIVE_URL + "?" + urlencode(params)


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, obj):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(obj, handle, ensure_ascii=False, indent=2)


def read_json(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def raw_path_for(purpose, meta):
    if purpose == "archive":
        return ARCHIVE_RAW / f"archive_{meta['year']}_p{meta['page']}.html"
    if purpose == "data":
        return RAW_ROOT / "data_gdp_state.html"
    if purpose == "release":
        return RELEASE_RAW / f"{meta['quarter']}.html"
    digest = hashlib.sha256(str(meta).encode("utf-8")).hexdigest()[:16]
    return RAW_ROOT / "misc" / f"{digest}.html"


class SimpleResponse:
    def __init__(self, content, status_code, url, headers=None):
        self.content = content
        self.status_code = status_code
        self.url = url
        self.headers = headers or {}


class Fetcher:
    def __init__(self, reparse=False):
        self.reparse = reparse
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/124.0 Safari/537.36"
            ),
            "Accept": "text/html,application/xhtml+xml",
        })
        self.log = []
        self.count = 0
        self.last_start = None
        if reparse:
            if not LOG_PATH.exists():
                raise RuntimeError("--reparse requires existing fetched.json")
            self.log = read_json(LOG_PATH)
            self.count = len(self.log)

    def _save_log(self):
        write_json(LOG_PATH, self.log)

    def _wait_for_interval(self):
        now = time.monotonic()
        if self.last_start is not None:
            delay = MIN_INTERVAL_SECONDS - (now - self.last_start)
            if delay > 0:
                time.sleep(delay)
        self.last_start = time.monotonic()

    def _cached(self, url):
        for entry in reversed(self.log):
            if entry.get("url") != url:
                continue
            raw_file = entry.get("raw_file")
            if entry.get("status_code") != 200 or not raw_file:
                return None, entry
            path = ROOT / raw_file
            if not path.exists():
                entry = dict(entry)
                entry["error"] = "cached raw file missing: " + raw_file
                return None, entry
            return SimpleResponse(
                path.read_bytes(),
                entry.get("status_code", 200),
                entry.get("final_url", url),
                {"Content-Type": entry.get("content_type", "text/html")},
            ), entry
        return None, None

    def fetch(self, url, purpose, meta=None):
        meta = meta or {}
        url = canonical_www(url)
        if not is_allowed_url(url):
            raise RuntimeError("disallowed URL: " + url)

        if self.reparse:
            response, entry = self._cached(url)
            if entry is not None:
                return response, entry

        if self.count >= MAX_REQUESTS:
            raise RuntimeError("request limit reached (65)")

        current_url = url
        for _hop in range(4):
            if not is_allowed_url(current_url):
                raise RuntimeError("disallowed redirect URL: " + current_url)
            self._wait_for_interval()
            if self.count >= MAX_REQUESTS:
                raise RuntimeError("request limit reached (65)")
            self.count += 1
            request_index = self.count
            started = time.monotonic()
            timestamp = datetime.now(timezone.utc).isoformat()
            entry = {
                "request": request_index,
                "url": current_url,
                "purpose": purpose,
                "meta": meta,
                "timestamp": timestamp,
                "status_code": None,
                "content_type": "",
                "bytes": 0,
                "elapsed_ms": None,
                "final_url": current_url,
                "raw_file": "",
                "error": "",
            }
            try:
                response = self.session.get(
                    current_url,
                    timeout=TIMEOUT_SECONDS,
                    allow_redirects=False,
                )
                elapsed_ms = round((time.monotonic() - started) * 1000, 1)
                content = response.content
                content_type = response.headers.get("Content-Type", "")
                entry.update({
                    "status_code": response.status_code,
                    "content_type": content_type,
                    "bytes": len(content),
                    "elapsed_ms": elapsed_ms,
                    "final_url": response.url or current_url,
                })

                if response.status_code in (301, 302, 303, 307, 308):
                    location = response.headers.get("Location", "")
                    next_url = canonical_www(urljoin(current_url, location)) if location else ""
                    entry["error"] = "redirect: " + (next_url or "missing Location")
                    self.log.append(entry)
                    self._save_log()
                    if not next_url or not is_allowed_url(next_url):
                        entry["error"] = "redirect to disallowed URL: " + (next_url or "missing Location")
                        self._save_log()
                        return None, entry
                    current_url = next_url
                    continue

                if response.status_code != 200:
                    entry["error"] = f"HTTP {response.status_code}"
                    self.log.append(entry)
                    self._save_log()
                    return None, entry

                if content_type and "html" not in content_type.lower():
                    entry["error"] = "unexpected content type: " + content_type
                    self.log.append(entry)
                    self._save_log()
                    return None, entry

                raw_path = raw_path_for(purpose, meta)
                raw_path.parent.mkdir(parents=True, exist_ok=True)
                raw_path.write_bytes(content)
                entry["raw_file"] = str(raw_path.relative_to(ROOT)).replace("\\", "/")
                self.log.append(entry)
                self._save_log()
                return SimpleResponse(content, response.status_code, current_url, dict(response.headers)), entry

            except requests.RequestException as exc:
                entry["elapsed_ms"] = round((time.monotonic() - started) * 1000, 1)
                entry["error"] = f"{type(exc).__name__}: {exc}"
                self.log.append(entry)
                self._save_log()
                return None, entry

        return None, entry


def extract_news_entries(html_bytes, page_url):
    soup = BeautifulSoup(html_bytes, "html.parser")
    diag = {
        "article_count": len(soup.select("article")),
        "release_body_count": len(soup.select(".release-body")),
        "field_name_body_count": len(soup.select(".field--name-body")),
        "view_content_count": len(soup.select(".view-content")),
        "views_row_count": len(soup.select(".views-row")),
        "main_count": len(soup.select("main")),
        "used_container_selector": "",
        "container_count": 0,
        "anchor_count": 0,
        "news_anchor_count": 0,
        "entry_count": 0,
    }

    container_selectors = [
        ".view-release-archive .views-row",
        ".view-release-archive .views-field-title",
        ".view-release-archive",
        ".view-news-archive .views-row",
        ".view-id-news_archive .views-row",
        ".view-content .views-row",
        ".views-row",
        "article",
    ]
    containers = []
    for selector in container_selectors:
        found = soup.select(selector)
        if found:
            containers = found
            diag["used_container_selector"] = selector
            break
    if not containers:
        main = soup.select_one("main") or soup.body or soup
        containers = [main]
        diag["used_container_selector"] = "main/body fallback"

    diag["container_count"] = len(containers)
    entries = []
    seen = {}
    order = []

    for container in containers:
        for anchor in container.find_all("a", href=True):
            diag["anchor_count"] += 1
            href = (anchor.get("href") or "").strip()
            if not href or href.startswith(("#", "javascript:", "mailto:")):
                continue
            full = canonical_www(urljoin(page_url, href))
            parsed = urlparse(full)
            if parsed.netloc.lower() not in ("www.bea.gov", "bea.gov"):
                continue
            path = parsed.path
            if not path.startswith("/news/"):
                continue
            if path == "/news/archive" or path.startswith("/news/archive/"):
                continue
            if path.lower().endswith(ATTACHMENT_SUFFIXES):
                continue
            if path == "/news/":
                continue

            text = normalize_text(anchor.get_text(" ", strip=True))
            if not text:
                image = anchor.find("img")
                if image:
                    text = normalize_text(image.get("alt", ""))
            if len(text) < 8:
                continue
            if not re.search(r"(?i)(gross domestic product|gdp|personal income|state)", text):
                continue

            full = urlunparse((
                parsed.scheme,
                parsed.netloc,
                parsed.path,
                parsed.params,
                parsed.query,
                "",
            ))
            diag["news_anchor_count"] += 1
            if full not in seen:
                seen[full] = {"url": full, "title": text}
                order.append(full)
            elif len(text) > len(seen[full]["title"]):
                seen[full]["title"] = text

    entries = [seen[key] for key in order]
    diag["entry_count"] = len(entries)
    return entries, diag


def parse_year_options(html_bytes):
    soup = BeautifulSoup(html_bytes, "html.parser")
    select = soup.find("select", attrs={"name": "created_1"})
    if select is None:
        select = soup.find("select", id="edit-created-1")
    mapping = {}
    if select is None:
        return mapping
    for option in select.find_all("option"):
        text = normalize_text(option.get_text(" ", strip=True))
        value = normalize_text(option.get("value"))
        if re.fullmatch(r"20\d{2}", text) and value and value.lower() != "all":
            mapping[int(text)] = value
    return mapping


def detect_quarter(title):
    text = normalize_text(title)
    match = re.search(
        r"\b(first|second|third|fourth|1st|2nd|3rd|4th)\s+quarter\b",
        text,
        re.IGNORECASE,
    )
    if match:
        quarter_number = QUARTER_WORDS[match.group(1).lower()]
        tail = text[match.end():]
        year_match = re.search(r"\b(20\d{2})\b", tail)
        if not year_match:
            year_match = re.search(r"\b(20\d{2})\b", text)
        if year_match:
            return f"{int(year_match.group(1))}Q{quarter_number}"

    match = re.search(r"\b(20\d{2})\s*[:\-]?\s*Q([1-4])\b", text, re.IGNORECASE)
    if match:
        return f"{int(match.group(1))}Q{int(match.group(2))}"
    match = re.search(r"\bQ([1-4])\s*[:\-]?\s*(20\d{2})\b", text, re.IGNORECASE)
    if match:
        return f"{int(match.group(2))}Q{int(match.group(1))}"
    return None


def target_kind(title):
    text = normalize_text(title).lower()
    if re.search(
        r"\b(?:advance|second estimate|third estimate|revised|revision|"
        r"prototype|experimental|benchmark)\b",
        text,
        re.IGNORECASE,
    ):
        return "", "excluded: not an initial release (advance/estimate/revised/prototype/benchmark wording)"
    has_state_gdp = (
        "gross domestic product by state" in text
        or "gdp by state" in text
        or "state gdp" in text
    )
    has_personal_income = "personal income" in text
    if "gross domestic product by state" in text or "gdp by state" in text:
        return ("joint" if has_personal_income else "single"), ""
    if "state gdp" in text and has_personal_income:
        return "joint", ""
    return "", "excluded: title is not GDP by State or State GDP plus Personal Income"


def classify_title(title):
    quarter = detect_quarter(title)
    kind, kind_error = target_kind(title)
    if kind_error:
        return quarter, kind, kind_error
    if not quarter:
        return None, kind, "excluded: no quarterly designation in title"
    if quarter not in TARGET_QUARTERS:
        return quarter, kind, f"excluded: quarter {quarter} outside 2019Q1-2022Q4"
    return quarter, kind, "included: official initial quarterly release for target quarter"


def parse_release_page(html_bytes, page_url, archive_title):
    soup = BeautifulSoup(html_bytes, "html.parser")
    diag = {
        "article_count": len(soup.select("article")),
        "release_body_count": len(soup.select(".release-body")),
        "field_name_body_count": len(soup.select(".field--name-body")),
        "body_container_count": 0,
        "selected_tag_counts": {"p": 0, "li": 0, "h3": 0, "h4": 0},
        "paragraph_count": 0,
        "title": "",
        "title_source": "",
        "error": "",
    }

    title = ""
    title_source = ""
    title_tag = soup.find("title")
    if title_tag is not None:
        page_title = normalize_text(title_tag.get_text(" ", strip=True))
        page_title = re.sub(
            r"\s*\|\s*U\.S\. Bureau of Economic Analysis \(BEA\)\s*$",
            "",
            page_title,
        )
        if re.search(r"(?i)(gross domestic product|gdp|state|personal income)", page_title):
            title = page_title
            title_source = "title_tag"

    h1_candidates = []
    if not title:
        for selector in ("article h1", "h1.page-title", "main h1", "h1"):
            for heading in soup.select(selector):
                heading_copy = BeautifulSoup(str(heading), "html.parser")
                for lead in heading_copy.select(".lead"):
                    lead.decompose()
                text = normalize_text(heading_copy.get_text(" ", strip=True))
                if text:
                    h1_candidates.append((selector, text))
        for selector, text in h1_candidates:
            if re.search(r"(?i)(gross domestic product|gdp|state|personal income)", text):
                title = text
                title_source = selector
                break
    if not title and h1_candidates:
        title_source, title = h1_candidates[0]
    if not title:
        title = normalize_text(archive_title)
        title_source = "archive_title"

    body_containers = soup.select("article .release-body .field--name-body")
    diag["body_container_count"] = len(body_containers)
    body = []
    error = ""

    if not body_containers:
        error = (
            "structure_change: selector 'article .release-body .field--name-body' "
            "not found; full page HTML retained"
        )
    else:
        container = body_containers[0]
        nodes = container.find_all(["p", "li", "h3", "h4"])
        diag["selected_tag_counts"] = {
            tag: len(container.find_all(tag)) for tag in ("p", "li", "h3", "h4")
        }
        for node in nodes:
            text = normalize_text(node.get_text(" ", strip=True))
            if text:
                body.append(text)
        if not body:
            error = (
                "structure_change: body container found but no non-empty "
                "p/li/h3/h4 nodes; full page HTML retained"
            )

    xlsx = []
    pdf = []
    seen_xlsx = set()
    seen_pdf = set()
    for anchor in soup.find_all("a", href=True):
        href = (anchor.get("href") or "").strip()
        if not href or href.startswith(("#", "javascript:", "mailto:")):
            continue
        full = urljoin(page_url, href)
        parsed = urlparse(full)
        path = parsed.path.lower()
        if path.endswith(".xlsx"):
            if full not in seen_xlsx:
                seen_xlsx.add(full)
                xlsx.append(full)
        elif path.endswith(".pdf"):
            if full not in seen_pdf:
                seen_pdf.add(full)
                pdf.append(full)

    diag.update({
        "paragraph_count": len(body),
        "title": title,
        "title_source": title_source,
        "error": error,
    })
    return {
        "title": title,
        "body": body,
        "xlsx": xlsx,
        "pdf": pdf,
        "error": error,
        "structure": diag,
    }


def select_quotes(index):
    quotes = []
    for item in index:
        quarter = item["quarter"]
        for number, text in enumerate(item["body"], start=1):
            matches = []
            for category, pattern in CATEGORY_PATTERNS:
                if pattern.search(text):
                    matches.append(category)
            if matches:
                quotes.append({
                    "quarter": quarter,
                    "paragraph_number": number,
                    "text": text,
                    "matches": matches,
                })
    return quotes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reparse", action="store_true")
    args = parser.parse_args()

    if not args.reparse and LOG_PATH.exists():
        print(
            "fetched.json already exists; use --reparse to rebuild from downloaded originals",
            file=sys.stderr,
        )
        return 2

    RAW_ROOT.mkdir(parents=True, exist_ok=True)
    ARCHIVE_RAW.mkdir(parents=True, exist_ok=True)
    RELEASE_RAW.mkdir(parents=True, exist_ok=True)

    fetcher = Fetcher(reparse=args.reparse)
    if not args.reparse:
        write_json(LOG_PATH, [])

    example_url = archive_query_url("2022", 0)
    year_filter_map = {}
    for log_entry in fetcher.log:
        if log_entry.get("purpose") in ("archive", "archive_year_map") and log_entry.get("raw_file"):
            cached_path = ROOT / log_entry["raw_file"]
            if cached_path.exists():
                year_filter_map = parse_year_options(cached_path.read_bytes())
                if year_filter_map:
                    break
    example_entry = next(
        (entry for entry in reversed(fetcher.log) if entry.get("url") == example_url),
        None,
    )
    if not year_filter_map:
        example_response, example_entry = fetcher.fetch(
            example_url,
            "archive_year_map",
            {"kind": "archive_year_map", "year": 2022, "page": 0},
        )
        if example_response is not None:
            year_filter_map = parse_year_options(example_response.content)
    if not year_filter_map:
        raise RuntimeError("could not parse Year filter option values from archive HTML")

    example_validation = ""
    if example_entry and example_entry.get("raw_file"):
        example_path = ROOT / example_entry["raw_file"]
        if example_path.exists():
            example_soup = BeautifulSoup(example_path.read_bytes(), "html.parser")
            example_text = normalize_text(example_soup.get_text(" ", strip=True))
            match = re.search(r"The submitted value .*? is not allowed\.", example_text)
            if match:
                example_validation = normalize_text(match.group(0))

    filter_discovery = {
        "example_url": example_url,
        "status_code": example_entry.get("status_code") if example_entry else None,
        "raw_file": example_entry.get("raw_file", "") if example_entry else "",
        "error": example_entry.get("error", "") if example_entry else "",
        "validation_message": example_validation,
        "year_filter_option_values": {
            str(year): year_filter_map[year] for year in sorted(year_filter_map)
        },
        "note": (
            "The archive Year select uses option values rather than calendar years; "
            "the supplied created_1=2022 URL returned a Year validation error and no results. "
            "The option values above were parsed from the downloaded archive HTML."
        ),
    }

    archive_pages = []
    all_candidates = []
    candidate_id = 0

    data_entries = []
    data_diag = {
        "url": DATA_URL,
        "status_code": None,
        "raw_file": "",
        "error": "",
        "entry_count": 0,
        "structure": {},
    }
    data_response, data_entry = fetcher.fetch(DATA_URL, "data", {"kind": "data"})
    if data_response is not None:
        data_entries, data_structure = extract_news_entries(data_response.content, DATA_URL)
        data_diag.update({
            "status_code": data_response.status_code,
            "raw_file": data_entry.get("raw_file", ""),
            "entry_count": len(data_entries),
            "structure": data_structure,
        })
    else:
        data_diag.update({
            "status_code": data_entry.get("status_code") if data_entry else None,
            "raw_file": data_entry.get("raw_file", "") if data_entry else "",
            "error": data_entry.get("error", "") if data_entry else "request failed",
            "structure": {},
        })

    for year in YEARS:
        created_value = year_filter_map.get(year)
        if not created_value:
            archive_pages.append({
                "year": year,
                "page": 0,
                "created_1_value": None,
                "url": "",
                "status_code": None,
                "raw_file": "",
                "error": "year option value not found in archive Year select",
                "entry_count": 0,
                "structure": {},
            })
            continue
        seen_for_year = set()
        for page in range(MAX_ARCHIVE_PAGES_PER_YEAR):
            page_url = archive_query_url(created_value, page)
            response, entry = fetcher.fetch(
                page_url,
                "archive",
                {"kind": "archive", "year": year, "page": page},
            )
            page_record = {
                "year": year,
                "page": page,
                "created_1_value": created_value,
                "url": page_url,
                "status_code": entry.get("status_code") if entry else None,
                "raw_file": entry.get("raw_file", "") if entry else "",
                "error": entry.get("error", "") if entry else "request failed",
                "entry_count": 0,
                "structure": {},
            }
            if response is None:
                archive_pages.append(page_record)
                break
            entries, structure = extract_news_entries(response.content, page_url)
            page_record.update({
                "status_code": response.status_code,
                "entry_count": len(entries),
                "structure": structure,
            })
            archive_pages.append(page_record)

            if not entries:
                break
            new_entries = [item for item in entries if item["url"] not in seen_for_year]
            if not new_entries:
                break
            for item in new_entries:
                seen_for_year.add(item["url"])
                candidate_id += 1
                all_candidates.append({
                    "id": candidate_id,
                    "source": "archive",
                    "archive_year": year,
                    "archive_page": page,
                    "title": item["title"],
                    "url": item["url"],
                    "quarter": None,
                    "release_kind": "",
                    "decision": "",
                    "reason": "",
                })

    for item in data_entries:
        candidate_id += 1
        all_candidates.append({
            "id": candidate_id,
            "source": "data_page",
            "archive_year": None,
            "archive_page": None,
            "title": item["title"],
            "url": item["url"],
            "quarter": None,
            "release_kind": "",
            "decision": "",
            "reason": "",
        })

    for candidate in all_candidates:
        quarter, kind, reason = classify_title(candidate["title"])
        candidate["quarter"] = quarter
        candidate["release_kind"] = kind
        if reason.startswith("included:"):
            candidate["decision"] = "candidate"
            candidate["reason"] = reason
        else:
            candidate["decision"] = "excluded"
            candidate["reason"] = reason

    selected_by_quarter = {}
    for candidate in all_candidates:
        if candidate["decision"] != "candidate":
            continue
        quarter = candidate["quarter"]
        if quarter not in selected_by_quarter:
            selected_by_quarter[quarter] = candidate
            candidate["decision"] = "selected"
            candidate["reason"] = (
                "selected: first listed target-quarter candidate; "
                "no content comparison used to choose a version"
            )
        else:
            candidate["decision"] = "duplicate_quarter"
            candidate["reason"] = (
                f"duplicate quarter {quarter}: listed separately; not selected because "
                f"candidate {selected_by_quarter[quarter]['id']} appeared first; "
                "no content comparison used to choose a version"
            )

    release_results = {}
    structure_checks = []
    for quarter in TARGET_QUARTERS:
        candidate = selected_by_quarter.get(quarter)
        if candidate is None:
            continue
        response, entry = fetcher.fetch(
            candidate["url"],
            "release",
            {"kind": "release", "quarter": quarter},
        )
        if response is None:
            error = entry.get("error", "") if entry else "request failed"
            structure_checks.append({
                "quarter": quarter,
                "url": candidate["url"],
                "status_code": entry.get("status_code") if entry else None,
                "raw_file": entry.get("raw_file", "") if entry else "",
                "error": error,
            })
            release_results[quarter] = {
                "url": candidate["url"],
                "sha256": "",
                "title": candidate["title"],
                "body": [],
                "xlsx": [],
                "pdf": [],
                "error": f"fetch failed: {error}",
                "structure": {"error": error},
            }
            continue

        parsed = parse_release_page(response.content, candidate["url"], candidate["title"])
        parsed["url"] = candidate["url"]
        parsed["sha256"] = sha256_bytes(response.content)
        release_results[quarter] = parsed
        structure_checks.append({
            "quarter": quarter,
            "url": candidate["url"],
            "status_code": response.status_code,
            "raw_file": entry.get("raw_file", ""),
            "sha256": parsed["sha256"],
            "title": parsed["title"],
            "title_source": parsed["structure"].get("title_source", ""),
            "article_count": parsed["structure"].get("article_count", 0),
            "release_body_count": parsed["structure"].get("release_body_count", 0),
            "field_name_body_count": parsed["structure"].get("field_name_body_count", 0),
            "body_container_count": parsed["structure"].get("body_container_count", 0),
            "selected_tag_counts": parsed["structure"].get("selected_tag_counts", {}),
            "paragraph_count": len(parsed["body"]),
            "error": parsed["error"],
        })

    index = []
    missing = []
    for quarter in TARGET_QUARTERS:
        candidate = selected_by_quarter.get(quarter)
        if candidate is None:
            reason = (
                "missing: no official initial quarterly GDP by State / State GDP plus "
                "Personal Income release for this quarter was found in archive searches "
                "for product 461, years 2019-2023, or on the GDP by State data page"
            )
            index.append({
                "quarter": quarter,
                "url": "",
                "sha256": "",
                "title": "",
                "body": [],
                "xlsx": [],
                "pdf": [],
                "error": reason,
            })
            missing.append({"quarter": quarter, "reason": reason})
            continue

        result = release_results.get(quarter)
        if result is None:
            index.append({
                "quarter": quarter,
                "url": candidate["url"],
                "sha256": "",
                "title": candidate["title"],
                "body": [],
                "xlsx": [],
                "pdf": [],
                "error": "release was selected but not fetched",
            })
            missing.append({"quarter": quarter, "reason": "selected but not fetched"})
            continue

        index.append({
            "quarter": quarter,
            "url": result["url"],
            "sha256": result["sha256"],
            "title": result["title"],
            "body": result["body"],
            "xlsx": result["xlsx"],
            "pdf": result["pdf"],
            "error": result["error"],
        })

    quotes = select_quotes(index)

    candidates_payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "search": {
            "site": BASE,
            "product": 461,
            "years": YEARS,
            "target_quarters": TARGET_QUARTERS,
            "archive_url_template": (
                BASE + "/news/archive?field_related_product_target_id=461"
                "&created_1={created_value}&title=&page={page}"
            ),
            "year_filter_option_values": {
                str(year): year_filter_map[year] for year in sorted(year_filter_map)
            },
            "data_page": DATA_URL,
            "max_archive_pages_per_year": MAX_ARCHIVE_PAGES_PER_YEAR,
            "request_limit": MAX_REQUESTS,
            "interval_seconds": MIN_INTERVAL_SECONDS,
            "timeout_seconds": TIMEOUT_SECONDS,
        },
        "data_page": data_diag,
        "filter_discovery": filter_discovery,
        "archive_pages": archive_pages,
        "candidates": all_candidates,
        "selected": [
            {
                "quarter": quarter,
                "candidate_id": selected_by_quarter[quarter]["id"],
                "url": selected_by_quarter[quarter]["url"],
                "title": selected_by_quarter[quarter]["title"],
                "release_kind": selected_by_quarter[quarter]["release_kind"],
            }
            for quarter in TARGET_QUARTERS
            if quarter in selected_by_quarter
        ],
        "missing": missing,
        "structure_checks": structure_checks,
    }

    write_json(ROOT / "index.json", index)
    write_json(ROOT / "candidates.json", candidates_payload)
    write_json(ROOT / "quotes.json", quotes)

    print(json.dumps({
        "requests": fetcher.count,
        "index_quarters": len(index),
        "missing": [item["quarter"] for item in missing],
        "quotes": len(quotes),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
