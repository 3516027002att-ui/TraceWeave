#!/usr/bin/env python3
import hashlib
import json
import os
import re
import time
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urldefrag, urljoin, urlsplit

import requests

ROOT = Path.cwd()
LINKS_PATH = ROOT / "links.json"
INDEX_PATH = ROOT / "index.json"
LOG_PATH = ROOT / "requests.jsonl"
MAX_REQUESTS = 33
TIMEOUT = 25
MIN_GAP = 1.05
PAGE_PREFIX = "https://www.bea.gov/news/"
PDF_PREFIX = "https://www.bea.gov/sites/default/files/"


class AnchorParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.anchors = []
        self._href = None
        self._text = []

    def handle_starttag(self, tag, attrs):
        if tag.lower() == "a":
            if self._href is not None:
                self._finish()
            self._href = dict(attrs).get("href")
            self._text = []

    def handle_data(self, data):
        if self._href is not None:
            self._text.append(data)

    def handle_endtag(self, tag):
        if tag.lower() == "a" and self._href is not None:
            self._finish()

    def close(self):
        super().close()
        if self._href is not None:
            self._finish()

    def _finish(self):
        text = " ".join("".join(self._text).split())
        self.anchors.append((self._href, text))
        self._href = None
        self._text = []


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write(path, data):
    temp = path.with_name(path.name + ".tmp")
    with open(temp, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)


def write_index(index):
    temp = INDEX_PATH.with_name(INDEX_PATH.name + ".tmp")
    payload = json.dumps(index, ensure_ascii=False, indent=2) + "\n"
    with open(temp, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, INDEX_PATH)


def allowed_page_url(url):
    parts = urlsplit(url)
    return (
        parts.scheme == "https"
        and parts.netloc == "www.bea.gov"
        and parts.path.startswith("/news/")
        and url.startswith(PAGE_PREFIX)
    )


def allowed_pdf_url(url):
    parts = urlsplit(url)
    return (
        parts.scheme == "https"
        and parts.netloc == "www.bea.gov"
        and parts.path.startswith("/sites/default/files/")
        and parts.path.lower().endswith(".pdf")
        and url.startswith(PDF_PREFIX)
    )


def parse_page_links(raw, page_url):
    parser = AnchorParser()
    parser.feed(raw.decode("utf-8", "replace"))
    parser.close()

    pdfs = []
    xlsx = []
    pdf_anchors = []
    seen_pdf = set()
    seen_xlsx = set()
    for href, text in parser.anchors:
        if not href:
            continue
        href = href.strip()
        if not href or href.startswith(("#", "javascript:", "mailto:", "tel:")):
            continue
        absolute = urldefrag(urljoin(page_url, href))[0]
        path = urlsplit(absolute).path.lower()
        if path.endswith(".pdf"):
            pdf_anchors.append((absolute, text))
            if absolute not in seen_pdf:
                seen_pdf.add(absolute)
                pdfs.append(absolute)
        elif path.endswith(".xlsx"):
            if absolute not in seen_xlsx:
                seen_xlsx.add(absolute)
                xlsx.append(absolute)
    return pdfs, xlsx, pdf_anchors


def choose_main_pdf(pdfs, pdf_anchors):
    if len(pdfs) == 1:
        return pdfs[0], ""
    if not pdfs:
        return "", "no PDF links found"

    matches = []
    pattern = re.compile(
        r"full release(?:\s*(?:&|and)\s*tables)?(?:\s*\(pdf\))?",
        re.IGNORECASE,
    )
    for url, text in pdf_anchors:
        if pattern.fullmatch(text.strip()):
            if url not in matches:
                matches.append(url)
    if len(matches) == 1:
        return matches[0], ""
    if len(matches) > 1:
        return "", "ambiguous Full Release PDFs: " + ", ".join(matches)
    return "", "cannot determine main PDF among: " + ", ".join(pdfs)


class Requestor:
    def __init__(self):
        self.session = requests.Session()
        self.session.max_redirects = 0
        self.count = 0
        if LOG_PATH.exists():
            with open(LOG_PATH, "r", encoding="utf-8") as handle:
                self.count = sum(1 for line in handle if line.strip())
        self.last_start = None

    def get(self, url, kind):
        if self.count >= MAX_REQUESTS:
            raise RuntimeError("public request limit reached")
        if self.last_start is not None:
            remaining = MIN_GAP - (time.monotonic() - self.last_start)
            if remaining > 0:
                time.sleep(remaining)

        record = {
            "url": url,
            "kind": kind,
            "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        with open(LOG_PATH, "a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

        self.last_start = time.monotonic()
        self.count += 1
        response = self.session.get(
            url,
            allow_redirects=False,
            timeout=TIMEOUT,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/126.0 Safari/537.36"
                ),
                "Accept": "text/html,application/pdf,application/xhtml+xml,*/*;q=0.8",
            },
        )
        try:
            if 300 <= response.status_code < 400:
                location = response.headers.get("Location", "")
                raise RuntimeError(
                    f"redirect blocked: HTTP {response.status_code} -> {location}"
                )
            if response.status_code != 200:
                raise RuntimeError(f"HTTP {response.status_code}")
            return response.content
        finally:
            response.close()


def main():
    with open(LINKS_PATH, "r", encoding="utf-8") as handle:
        links = json.load(handle)

    index = {
        key: {
            "url": info["url"],
            "html_sha256": "",
            "pdf": "",
            "pdf_sha256": "",
            "pdfs": [],
            "xlsx": [],
            "error": "",
        }
        for key, info in links.items()
    }
    write_index(index)

    requestor = Requestor()
    for key, info in links.items():
        entry = index[key]
        errors = []
        try:
            page_url = info["url"]
            if not allowed_page_url(page_url):
                raise RuntimeError("disallowed page URL")

            html_path = ROOT / f"{key}.html"
            if not html_path.exists():
                raw = requestor.get(page_url, "html")
                atomic_write(html_path, raw)

            html_hash = sha256_file(html_path)
            entry["html_sha256"] = html_hash
            expected = info.get("cached")
            if expected and html_hash.lower() != expected.lower():
                raise RuntimeError(
                    f"cached HTML sha256 mismatch: expected {expected}, got {html_hash}"
                )

            pdfs, xlsx, pdf_anchors = parse_page_links(
                html_path.read_bytes(), page_url
            )
            entry["pdfs"] = pdfs
            entry["xlsx"] = xlsx

            main_pdf, selection_error = choose_main_pdf(pdfs, pdf_anchors)
            if selection_error:
                errors.append(selection_error)
            entry["pdf"] = main_pdf

            if main_pdf:
                if not allowed_pdf_url(main_pdf):
                    raise RuntimeError(f"disallowed PDF URL: {main_pdf}")
                pdf_path = ROOT / f"{key}.pdf"
                if not pdf_path.exists():
                    pdf_bytes = requestor.get(main_pdf, "pdf")
                    if not pdf_bytes.lstrip().startswith(b"%PDF-"):
                        raise RuntimeError("downloaded file has no %PDF- header")
                    atomic_write(pdf_path, pdf_bytes)
                entry["pdf_sha256"] = sha256_file(pdf_path)
        except Exception as exc:
            errors.append(f"{type(exc).__name__}: {exc}")

        entry["error"] = "; ".join(errors)
        write_index(index)
        print(
            f"{key}: html={bool(entry['html_sha256'])} "
            f"pdf={bool(entry['pdf_sha256'])} error={entry['error']}",
            flush=True,
        )

    print(
        f"done: requests={requestor.count} "
        f"html={sum(bool(v['html_sha256']) for v in index.values())} "
        f"pdf={sum(bool(v['pdf_sha256']) for v in index.values())}",
        flush=True,
    )


if __name__ == "__main__":
    main()
