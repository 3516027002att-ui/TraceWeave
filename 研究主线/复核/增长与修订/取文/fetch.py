#!/usr/bin/env python3
"""Download the specified BEA national GDP second/third estimate releases.

Constraints implemented here:
  * only https://www.bea.gov
  * requests + bs4, single-threaded
  * >= 1.05 s between HTTP requests
  * 20 s timeout per HTTP request
  * at most 60 HTTP requests in total (urls.json is the persistent ledger)
  * existing successful files/log entries are reused on a rerun
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple
from urllib.parse import parse_qs, urljoin, urlsplit

import requests
from bs4 import BeautifulSoup

BASE = "https://www.bea.gov"
ROOT = Path(__file__).resolve().parent
ARCHIVE_DIR = ROOT / "archive"
RAW_DIR = ROOT / "raw"
URL_LOG = ROOT / "urls.json"
INDEX = ROOT / "index.json"

MAX_REQUESTS = 60
MIN_INTERVAL = 1.05
TIMEOUT = 20.0

# The supplied entry page gives created=1 for 2026, 2 for 2025, 3 for 2024.
ARCHIVE_CODES = {2026: 1, 2025: 2, 2024: 3}
ARCHIVE_ENTRY = (
    BASE
    + "/news/archive?field_related_product_target_id=451&created_1={code}"
)

QUARTER_NAMES = {"First": 1, "Second": 2, "Third": 3, "Fourth": 4}
TARGET_QUARTERS = [
    "2024Q1",
    "2024Q2",
    "2024Q3",
    "2024Q4",
    "2025Q1",
    "2025Q2",
    "2025Q3",
    "2025Q4",
    "2026Q1",
    "2026Q2",
]
TARGETS: List[Tuple[str, int]] = [
    (q, e) for q in TARGET_QUARTERS for e in (2, 3)
]
TARGET_SET = set(TARGETS)


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def is_bea(url: str) -> bool:
    p = urlsplit(url)
    return p.scheme == "https" and p.netloc.lower() == "www.bea.gov"


def allowed_url(url: str, kind: str) -> bool:
    if not is_bea(url):
        return False
    p = urlsplit(url)
    path = p.path or "/"
    if kind == "archive":
        return path.rstrip("/") == "/news/archive"
    if kind == "release":
        return bool(re.match(r"^/news/\d{4}/[^/]+/?$", path)) and not path.startswith(
            "/news/archive"
        )
    if kind == "file":
        return path.startswith("/sites/default/files/")
    return False


@dataclass
class FetchResult:
    ok: bool
    status: int
    error: str
    url: str
    path: Optional[Path]
    cached: bool = False


class Fetcher:
    def __init__(self) -> None:
        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/124.0 Safari/537.36"
                ),
                "Accept": "text/html,application/xhtml+xml,application/pdf,*/*;q=0.8",
            }
        )
        URL_LOG.parent.mkdir(parents=True, exist_ok=True)
        if URL_LOG.exists():
            try:
                loaded = json.loads(URL_LOG.read_text(encoding="utf-8"))
                self.log = loaded if isinstance(loaded, list) else []
            except Exception:
                self.log = []
        else:
            self.log = []
        # Make the inter-request spacing hold across separate process runs too.
        self.last_request = URL_LOG.stat().st_mtime if URL_LOG.exists() else 0.0
        self.sent = 0

    def save_log(self) -> None:
        tmp = URL_LOG.with_suffix(".json.part")
        tmp.write_text(
            json.dumps(self.log, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp, URL_LOG)

    def _wait(self) -> None:
        elapsed = time.monotonic() - self.last_request
        if elapsed < MIN_INTERVAL:
            time.sleep(MIN_INTERVAL - elapsed)
        self.last_request = time.monotonic()

    def _append_log(self, url: str, status: int, error: str) -> None:
        self.log.append({"url": url, "status": status, "error": error})
        self.save_log()

    def fetch(
        self,
        url: str,
        dest: Path,
        kind: str,
        *,
        reuse_existing_file: bool = True,
    ) -> FetchResult:
        if reuse_existing_file and dest.exists() and dest.stat().st_size > 0:
            return FetchResult(True, 200, "", url, dest, cached=True)
        if not allowed_url(url, kind):
            return FetchResult(False, 0, "URL outside allowed BEA path", url, None)

        current = url
        tmp: Optional[Path] = None
        for _hop in range(4):
            if len(self.log) >= MAX_REQUESTS:
                return FetchResult(False, 0, "request budget exceeded", current, None)
            self._wait()
            status = 0
            try:
                with self.session.get(
                    current,
                    stream=True,
                    timeout=TIMEOUT,
                    allow_redirects=False,
                ) as resp:
                    status = resp.status_code
                    if status in (301, 302, 303, 307, 308):
                        location = resp.headers.get("Location")
                        if not location:
                            err = "redirect without Location"
                            self._append_log(current, status, err)
                            return FetchResult(False, status, err, current, None)
                        target = urljoin(current, location)
                        self._append_log(current, status, "")
                        if not allowed_url(target, kind):
                            err = "redirect outside allowed BEA path"
                            return FetchResult(False, status, err, target, None)
                        current = target
                        continue
                    if status != 200:
                        err = f"HTTP {status}"
                        self._append_log(current, status, err)
                        return FetchResult(False, status, err, current, None)

                    dest.parent.mkdir(parents=True, exist_ok=True)
                    tmp = dest.with_name(dest.name + ".part")
                    started = time.monotonic()
                    total = 0
                    with tmp.open("wb") as fh:
                        for chunk in resp.iter_content(chunk_size=64 * 1024):
                            if time.monotonic() - started > TIMEOUT:
                                raise TimeoutError("total request timeout 20s")
                            if chunk:
                                fh.write(chunk)
                                total += len(chunk)
                    if total <= 0:
                        raise ValueError("empty response body")
                    os.replace(tmp, dest)
                    self.sent += 1
                    self._append_log(current, 200, "")
                    return FetchResult(True, 200, "", current, dest, cached=False)
            except Exception as exc:  # noqa: BLE001 - record every failure
                if tmp is not None and tmp.exists():
                    try:
                        tmp.unlink()
                    except OSError:
                        pass
                err = f"{type(exc).__name__}: {exc}"
                self._append_log(current, status, err)
                return FetchResult(False, status, err, current, None)
        return FetchResult(False, status, "too many redirects", current, None)


def archive_option_summary(soup: BeautifulSoup) -> Dict[str, str]:
    summary: Dict[str, str] = {}
    for select in soup.find_all("select"):
        name = select.get("name", "")
        if "created" not in name.lower():
            continue
        for opt in select.find_all("option"):
            label = norm(opt.get_text(" ", strip=True))
            value = str(opt.get("value", ""))
            if label:
                summary[f"{value}:{label}"] = "selected" if opt.has_attr("selected") else ""
    return summary


def listing_links(soup: BeautifulSoup, page_url: str) -> Dict[str, str]:
    """Return release URL -> best (longest) anchor title found on an archive page."""
    found: Dict[str, str] = {}
    for anchor in soup.find_all("a", href=True):
        raw = anchor.get("href", "")
        if not raw:
            continue
        url = urljoin(page_url, raw)
        url = url.split("#", 1)[0]
        p = urlsplit(url)
        if not is_bea(url):
            continue
        if not re.match(r"^/news/\d{4}/[^/]+/?$", p.path or ""):
            continue
        if (p.path or "").startswith("/news/archive"):
            continue
        text = norm(anchor.get_text(" ", strip=True))
        for attr in ("title", "aria-label"):
            val = norm(anchor.get(attr, ""))
            if val:
                text = (text + " " + val).strip()
        if not text:
            continue
        if url not in found or len(text) > len(found[url]):
            found[url] = text
    return found


def next_archive_page(soup: BeautifulSoup, page_url: str, current_page: int) -> Optional[str]:
    p = urlsplit(page_url)
    base_qs = parse_qs(p.query)
    created_key = "created_1" if "created_1" in base_qs else "created"
    current_page_num = 0
    try:
        current_page_num = int(base_qs.get("page", [str(current_page)])[0])
    except Exception:
        current_page_num = current_page

    candidates: List[Tuple[int, str]] = []
    for anchor in soup.find_all("a", href=True):
        raw = anchor.get("href", "")
        if not raw:
            continue
        url = urljoin(page_url, raw).split("#", 1)[0]
        if not allowed_url(url, "archive"):
            continue
        qs = parse_qs(urlsplit(url).query)
        # Keep only the same product filter and created filter.
        if qs.get("field_related_product_target_id") != base_qs.get(
            "field_related_product_target_id"
        ):
            continue
        if qs.get(created_key) != base_qs.get(created_key):
            continue
        if "page" not in qs:
            continue
        try:
            num = int(qs["page"][0])
        except Exception:
            continue
        if num > current_page_num:
            candidates.append((num, url))
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0])
    return candidates[0][1]


def match_target(text: str) -> Optional[Tuple[str, int]]:
    t = norm(text)
    if not (
        re.search(r"\bGross Domestic Product\b", t, re.I)
        or re.search(r"\bGDP\b", t)
    ):
        return None
    # Exclude the separate GDP-by-state release, while retaining a national
    # release that also covers state data in its title.
    if re.search(r"\bGross Domestic Product\s+by\s+State\b", t, re.I):
        return None
    qm = re.search(
        r"\b(1st|2nd|3rd|4th|First|Second|Third|Fourth)[\s-]+Quarter"
        r"(?:\s+and\s+(?:Year|Annual))?\s+(\d{4})\b",
        t,
        re.I,
    )
    if not qm:
        return None
    qword = qm.group(1).lower()
    qmap = {
        "1st": 1,
        "2nd": 2,
        "3rd": 3,
        "4th": 4,
        "first": 1,
        "second": 2,
        "third": 3,
        "fourth": 4,
    }
    quarter = f"{qm.group(2)}Q{qmap[qword]}"
    if re.search(r"\bAdvance\s+Estimate\b", t, re.I):
        return None
    em = re.search(r"\b(Second|Third)\s+Estimate\b", t, re.I)
    if em:
        estimate = 2 if em.group(1).title() == "Second" else 3
        return quarter, estimate
    # The delayed 3rd-quarter 2025 releases were titled Initial/Updated
    # Estimate rather than Advance/Second/Third.  Keep them as the two
    # candidate slots for later content verification.
    sm = re.search(r"\b(Initial|Updated)\s+Estimate\b", t, re.I)
    if sm and quarter == "2025Q3":
        estimate = 2 if sm.group(1).title() == "Initial" else 3
        return quarter, estimate
    return None


def title_from_release(soup: BeautifulSoup) -> str:
    h1 = soup.find("h1")
    if h1:
        text = norm(h1.get_text(" ", strip=True))
        if text:
            return text
    og = soup.find("meta", attrs={"property": "og:title"})
    if og and og.get("content"):
        return norm(og.get("content"))
    if soup.title:
        return norm(soup.title.get_text(" ", strip=True))
    return ""


def link_list(soup: BeautifulSoup, page_url: str) -> List[Tuple[str, str]]:
    out: List[Tuple[str, str]] = []
    for anchor in soup.find_all("a", href=True):
        raw = anchor.get("href", "")
        if not raw:
            continue
        url = urljoin(page_url, raw).split("#", 1)[0]
        if not is_bea(url):
            continue
        if not allowed_url(url, "file"):
            continue
        label_bits = [
            norm(anchor.get_text(" ", strip=True)),
            norm(anchor.get("title", "")),
            norm(anchor.get("aria-label", "")),
        ]
        label = norm(" ".join(x for x in label_bits if x))
        out.append((url, label))
    return out


def select_pdf(
    links: Iterable[Tuple[str, str]], quarter: str, estimate: int
) -> Optional[str]:
    qm = re.match(r"^(\d{4})Q([1-4])$", quarter)
    if not qm:
        return None
    yy = qm.group(1)[2:]
    qnum = qm.group(2)
    qtoken = f"{qnum}q{yy}"
    esttoken = "2nd" if estimate == 2 else "3rd"

    scored: List[Tuple[int, str]] = []
    for url, label in links:
        p = urlsplit(url)
        path_lower = p.path.lower()
        if not path_lower.startswith("/sites/default/files/"):
            continue
        if not path_lower.endswith(".pdf"):
            continue
        basename = os.path.basename(path_lower)
        lab = label.lower()
        score = 0
        full_release = "full release" in lab
        complete_release = ("complete" in lab) and ("release" in lab)
        if full_release:
            score += 200
        elif complete_release:
            score += 150
        elif ("full" in lab) and ("release" in lab):
            score += 120
        elif ("release" in lab) and ("pdf" in lab):
            score += 70
        if "pdf" in lab:
            score += 10
        bad = [
            "technical note",
            "methodology",
            "historical",
            "appendix",
            "supplement",
            "tables only",
            "back data",
            "footnote",
            "corrigendum",
        ]
        if any(b in lab for b in bad) and not full_release:
            score -= 500
        if "gdp" in basename:
            score += 20
        if qtoken in basename:
            score += 40
        if esttoken in basename:
            score += 30
        scored.append((score, url))

    if not scored:
        return None
    scored.sort(key=lambda x: (-x[0], len(x[1])))
    best_score, best_url = scored[0]
    if best_score < 50:
        return None
    # De-duplicate equal URLs while keeping deterministic order.
    return best_url


def collect_xlsx(links: Iterable[Tuple[str, str]]) -> List[str]:
    out: List[str] = []
    seen = set()
    for url, _label in links:
        p = urlsplit(url)
        if not p.path.lower().startswith("/sites/default/files/"):
            continue
        if not p.path.lower().endswith(".xlsx"):
            continue
        if url not in seen:
            seen.add(url)
            out.append(url)
    return out


def load_prior_index() -> Dict[Tuple[str, int], dict]:
    if not INDEX.exists():
        return {}
    try:
        data = json.loads(INDEX.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(data, list):
        return {}
    out: Dict[Tuple[str, int], dict] = {}
    for item in data:
        if isinstance(item, dict) and "quarter" in item and "estimate" in item:
            try:
                out[(str(item["quarter"]), int(item["estimate"]))] = item
            except Exception:
                continue
    return out


def blank_item(quarter: str, estimate: int, error: str) -> dict:
    return {
        "quarter": quarter,
        "estimate": estimate,
        "url": "",
        "title": "",
        "pdf": "",
        "xlsx": [],
        "sha256": "",
        "pdf_sha256": "",
        "error": error,
    }


def main() -> int:
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    fetcher = Fetcher()
    prior = load_prior_index()
    release_map: Dict[Tuple[str, int], Tuple[str, str]] = {}
    archive_errors: Dict[int, str] = {}
    archive_pages_used: List[str] = []

    for year, code in sorted(ARCHIVE_CODES.items(), reverse=True):
        entry = ARCHIVE_ENTRY.format(code=code)
        page_url: Optional[str] = entry
        page_index = 0
        seen_pages = set()
        options_printed = False
        while page_url and page_index < 4:
            if page_url in seen_pages:
                break
            seen_pages.add(page_url)
            if page_index == 0:
                dest = ARCHIVE_DIR / f"{year}.html"
            else:
                dest = ARCHIVE_DIR / f"{year}_p{page_index + 1}.html"
            result = fetcher.fetch(page_url, dest, "archive")
            if not result.ok:
                archive_errors[year] = result.error or f"HTTP {result.status}"
                print(f"ARCHIVE {year} FAILED {page_url} :: {archive_errors[year]}")
                break
            archive_pages_used.append(str(dest.relative_to(ROOT)))
            html = dest.read_bytes()
            soup = BeautifulSoup(html, "html.parser")
            if not options_printed:
                opts = archive_option_summary(soup)
                if opts:
                    print(f"ARCHIVE {year} created options: {opts}")
                else:
                    print(f"ARCHIVE {year} created options: (select not found)")
                options_printed = True

            links = listing_links(soup, page_url)
            print(
                f"ARCHIVE {year} page {page_index + 1}: {len(links)} release links"
                + (" (cached file)" if result.cached else "")
            )
            for url, text in links.items():
                target = match_target(text)
                if target is None:
                    continue
                if target not in TARGET_SET:
                    continue
                if target in release_map:
                    old_url, old_text = release_map[target]
                    if old_url != url:
                        print(
                            f"WARN duplicate target {target}: keeping {old_url}, "
                            f"also saw {url}"
                        )
                    continue
                release_map[target] = (url, text)
            page_url = next_archive_page(soup, page_url, page_index)
            page_index += 1

    print(
        f"Archive pages used: {len(archive_pages_used)}; "
        f"targets mapped: {len(release_map)}/{len(TARGETS)}"
    )
    for (q, e), (url, text) in sorted(release_map.items()):
        print(f"MAP {q}_{e}: {url} :: {text[:110]}")

    items: List[dict] = []
    for quarter, estimate in TARGETS:
        key = f"{quarter}_{estimate}"
        prior_item = prior.get((quarter, estimate), {})
        errors: List[str] = []
        target = release_map.get((quarter, estimate))

        if target is None:
            item = blank_item(
                quarter,
                estimate,
                archive_errors.get(int(quarter[:4]), "")
                or "release link not found in archive pages",
            )
            items.append(item)
            print(f"ITEM {key}: MISSING release link")
            continue

        release_url, archive_title = target
        raw_html = RAW_DIR / f"{key}.html"
        raw_pdf = RAW_DIR / f"{key}.pdf"

        ensure_html = True
        if raw_html.exists() and raw_html.stat().st_size > 0:
            if not prior_item or prior_item.get("url") == release_url:
                ensure_html = False
        if ensure_html:
            result = fetcher.fetch(release_url, raw_html, "release")
            if not result.ok:
                item = blank_item(
                    quarter,
                    estimate,
                    f"release fetch failed: {result.error}",
                )
                items.append(item)
                print(f"ITEM {key}: release fetch FAILED {result.error}")
                continue
        else:
            result = FetchResult(True, 200, "", release_url, raw_html, cached=True)

        try:
            html = raw_html.read_bytes()
            soup = BeautifulSoup(html, "html.parser")
        except Exception as exc:  # noqa: BLE001
            item = blank_item(quarter, estimate, f"release parse failed: {exc}")
            items.append(item)
            print(f"ITEM {key}: release parse FAILED {exc}")
            continue

        title = title_from_release(soup) or prior_item.get("title") or archive_title
        links = link_list(soup, release_url)
        pdf_url = select_pdf(links, quarter, estimate)
        xlsx_urls = collect_xlsx(links)

        # If this is a rerun and the page's PDF link selection is unchanged,
        # trust the prior record if the saved file is present.
        if (
            pdf_url is None
            and prior_item
            and prior_item.get("url") == release_url
            and prior_item.get("pdf")
            and raw_pdf.exists()
            and raw_pdf.stat().st_size > 0
        ):
            pdf_url = prior_item.get("pdf")

        error_parts: List[str] = []
        if not title:
            error_parts.append("release title not found")
        if pdf_url is None:
            error_parts.append("main full-release PDF link not found")
        elif not allowed_url(pdf_url, "file") or not urlsplit(pdf_url).path.lower().endswith(
            ".pdf"
        ):
            error_parts.append("selected PDF URL invalid")
            pdf_url = None

        if pdf_url:
            ensure_pdf = True
            if raw_pdf.exists() and raw_pdf.stat().st_size > 0:
                if not prior_item or prior_item.get("pdf") == pdf_url:
                    ensure_pdf = False
            if ensure_pdf:
                pres = fetcher.fetch(pdf_url, raw_pdf, "file")
                if not pres.ok:
                    error_parts.append(f"PDF fetch failed: {pres.error}")
                    if raw_pdf.exists() and raw_pdf.stat().st_size == 0:
                        raw_pdf.unlink()
            if not raw_pdf.exists() or raw_pdf.stat().st_size <= 0:
                if not any("PDF fetch failed" in x for x in error_parts):
                    error_parts.append("PDF file missing after download")

        html_hash = sha256_file(raw_html) if raw_html.exists() else ""
        pdf_hash = sha256_file(raw_pdf) if raw_pdf.exists() else ""

        item = {
            "quarter": quarter,
            "estimate": estimate,
            "url": release_url,
            "title": title,
            "pdf": pdf_url or "",
            "xlsx": xlsx_urls,
            "sha256": html_hash,
            "pdf_sha256": pdf_hash,
            "error": "; ".join(error_parts),
        }
        items.append(item)
        print(
            f"ITEM {key}: html={bool(html_hash)} pdf={bool(pdf_hash)} "
            f"xlsx={len(xlsx_urls)} error={item['error'] or '-'}"
        )

    # There must be exactly one slot for each requested quarter/estimate.
    assert len(items) == 20, len(items)
    INDEX.write_text(
        json.dumps(items, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    fetcher.save_log()
    print(
        f"DONE items={len(items)} requests_total_in_log={len(fetcher.log)} "
        f"requests_this_run={fetcher.sent}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
