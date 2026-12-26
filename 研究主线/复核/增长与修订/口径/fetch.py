#!/usr/bin/env python3
"""Single-threaded, budgeted fetcher/extractor for BEA public pages only.

Allowed hosts: www.bea.gov, apps.bea.gov (including redirects).
State is reconstructed from requests.jsonl; requests are never repeated or reset.
Only writes originals, manifest.json, and appends requests.jsonl.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin, urlparse, urlunparse

import requests
from bs4 import BeautifulSoup, NavigableString, Tag

BASE = Path(__file__).resolve().parent
LOG = BASE / "requests.jsonl"
MANIFEST = BASE / "manifest.json"
ALLOWED_HOSTS = {"www.bea.gov", "apps.bea.gov"}
MAX_REQUESTS = 18
MAX_ITEM = 12 * 1024 * 1024
MAX_TOTAL = 45 * 1024 * 1024
TIMEOUT = (15, 45)

# High-signal phrases for the requested concepts. Extraction is done per
# sentence/block and can be rerun locally without any HTTP request.
PATTERNS = [
    r"\bannualiz(?:e|ed|es|ing)\b",
    r"\bannual(?:ly)? rate\b",
    r"\bannual(?:ly)? rates\b",
    r"\bchange from (?:the )?preceding period\b",
    r"\bchanges? from (?:the )?preceding period\b",
    r"\bunround(?:ed|ing)?\b",
    r"\bround(?:ed|ing)\b",
    r"\bquantity index(?:es)?\b",
    r"\bchained[- ]dollar\b",
    r"\bFisher(?: ideal)?\b",
    r"\bcompound(?:ed|ing)?\b",
    r"\bpercent change\b",
    r"\bpercentage change\b",
]
RX = re.compile("|".join("(?:" + p + ")" for p in PATTERNS), re.I)

# Final, manually selected evidence. Each quote is checked against the saved
# original; the locator (physical PDF page or HTML XPath) is generated from it.
FINAL_HITS = {
    "001_463.html": [
        "The formula used by BEA to calculate the average annual growth is a variant of the compound interest formula:",
        "m is the periodicity of the data (for example, 1 for annual data, 4 for quarterly data, or 12 for monthly data); and",
        "n is the number of periods between the earlier period and the later period(that is t-0).",
    ],
    "004_chapter-04.pdf.pdf": [
        "Seasonal adjustment of a time series removes the average effect of variations that normally occur at about the same time and in about the same magnitude each year—for example, the effect of weather or holidays.",
        "Where seasonally adjusted data are provided, BEA uses them to estimate quarterly and monthly NIPA estimates.",
        "This rate is not comparable to the quarterly rate of change published for BEA's featured seasonally adjusted series, which is calculated from the preceding quarter, and expressed at a compound annual rate.",
        "In the NIPAs, the annual changes in quantities and prices are calculated using a Fisher formula that incorporates weights from 2 adjacent years.",
        "Quarterly changes in quantities and prices are calculated using a Fisher formula that incorporates weights from two adjacent quarters; quarterly indexes are adjusted for consistency to the annual indexes before percent changes are calculated.",
        "The percent change in real GDP (and in other measures of output and expenditures) from year t-1 to year t is calculated as: 100( Q tF – 1.0).",
        "For real GDP and its major components, BEA provides tables that present accurate estimates of contributions to growth rates that are based on chain-type quantity indexes rather than on the chained-dollar estimates (see the appendix).",
        "As a supplement to its chain-type quantity indexes, BEA prepares measures of real GDP and its components in a dollar-denominated form, designated “chained (2017) dollar” estimates.",
        "The chained (2017) dollar estimates provide measures to calculate the percent changes for GDP and its components that are consistent with those calculated from the chain-type quantity indexes; any differences are small and due to rounding.",
        "Quarterly and monthly NIPA estimates in current and chained dollars are presented at annual rates, which show the value that would be registered if the level of activity measured for a quarter or for a month were maintained for a full year.",
        "Annual rates are used so that periods of different lengths—for example, quarters and years—may be easily compared.",
        "These annual rates are determined simply by multiplying the estimated rate of activity by 4 (for quarterly data) or by 12 (for monthly data).",
        "In general, percent changes in the NIPA estimates are also expressed at annual rates, which show the value that would be registered if the pace of activity measured for a time period were maintained for a full year.",
        "where r is the percent change at an annual rate; GDPt is the level of activity in the later period; GDP0 is the level of activity in the earlier period; m is the periodicity of the data (for example, 1 for annual data and 4 for quarterly data); and n is the number of periods between the earlier and later periods (that is, t-0).",
        "Thus, for example, if a component increases from $100 in the first quarter to $105 in the second quarter (5 percent at a quarterly rate), the annual rate of increase is (($105/$100)4/1 – 1) x 100 = 21.6 percent.",
    ],
    "009_gdp-second-estimate-and-corporate-profits-3rd-quarter-2026.html": [
        "Real gross domestic product (GDP) increased at an annual rate of 4.3 percent in the third quarter of 2026 (July, August, and September), according to the second estimate released today by the U.S. Bureau of Economic Analysis (BEA).",
        "Real GDP and Related Measures [Percent change (SAAR) from 2026:Q2 to 2026:Q3]",
        "SAAR seasonally adjusted at annual rates",
        "Table 1.1.1. Percent Change From Preceding Period in Real Gross Domestic Product",
        "Percent changes in quarterly seasonally adjusted series are displayed at annual rates, unless otherwise specified.",
        "For definitions, statistical conventions, updates to GDP, and more information about national statistics, visit \"Additional Information.\"",
        "Why does BEA publish percent changes in quarterly series at annual rates?",
    ],
    "010_122.html": [
        "For ease of comparison, BEA publishes percent changes in most quarterly estimates at annual rates.",
        "A quarterly percent change at an annual rate shows what the percent change would be if the quarterly rate continued for four quarters.",
        "It is computed by compounding the quarterly rate for four quarters.",
        "A simple formula for computing the percent change from quarter 1 to quarter 2 at an annual rate is:",
        "(((level of quarter 2/level of quarter 1)^4)-1)*100",
        "Here is an example of this equation in action. If real GDP is $10,597.1 billion (annual rate) in the fourth quarter of 2003 and $10,493.1.billion in the third quarter, the steps of calculating the quarter-to-quarter percent change are as follows:",
        "First, we divide $10,597.1 billion by $10,493.1 billion, which equals 1.009911",
        "Second, we raise this to the fourth power, which equals 1.040237",
        "When we round this number to the nearest tenth of a percent, we get 4.0.",
        "Thus, we see that real GDP increased from the third quarter of 2003 to the fourth quarter of 2003 by 4.0 percent at an annual rate.",
    ],
    "018_chapters-01-04.pdf.pdf": [
        "Concepts and Methods of the U.S. National Income and Product Accounts",
        "Percent change from preceding period in real estimates (most at annual rates)",
        "In the NIPAs, the changes in quantities and prices are computed from chain-type indexes that are calculated using a Fisher formula.",
        "In the NIPAs, the featured measure of growth in the U.S. economy is the percent change in real GDP—that is, the quantity-change measure for GDP from one period to another.",
        "The percent change in real GDP (and in other measures of output and expenditures) from year t-1 to year t is calculated as: 100( Q tF – 1.0).",
        "The chained (2017) dollar estimates provide measures to calculate the percent changes for GDP and its components that are consistent with those calculated from the chain-type quantity indexes; any differences are small and due to rounding.",
        "Quarterly and monthly NIPA estimates in current and chained dollars are presented at annual rates, which show the value that would be registered if the level of activity measured for a quarter or for a month were maintained for a full year.",
        "In general, percent changes in the NIPA estimates are also expressed at annual rates, which show the value that would be registered if the pace of activity measured for a time period were maintained for a full year.",
    ],
}


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def allowed_url(url: str) -> bool:
    try:
        u = urlparse(url)
    except Exception:
        return False
    return (
        u.scheme in {"http", "https"}
        and u.hostname is not None
        and u.hostname.lower() in ALLOWED_HOSTS
        and (u.port is None or u.port in {80, 443})
        and not u.username
        and not u.password
    )


def read_log():
    rows = []
    if LOG.exists():
        with LOG.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
    return rows


def append_log(record):
    with LOG.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def slug_for(url: str) -> str:
    u = urlparse(url)
    base = (u.path.rstrip("/").split("/")[-1] or u.hostname or "index")
    base = re.sub(r"[^A-Za-z0-9._-]+", "_", base)[:80].strip("._") or "index"
    return base


def normalize_url(url: str) -> str:
    u = urlparse(url)
    path = u.path or "/"
    return urlunparse((u.scheme.lower(), u.hostname.lower(), path, u.params, u.query, ""))


def extract_sentence(text: str, match_start: int, match_end: int, limit: int = 420) -> str:
    # Sentence boundaries on whitespace after terminal punctuation.
    left = 0
    for m in re.finditer(r"(?<=[.!?])\s+(?=[A-Z0-9\"“(])", text[:match_start]):
        left = m.end()
    right_m = re.search(r"(?<=[.!?])\s+(?=[A-Z0-9\"“(])", text[match_end:])
    right = match_end + right_m.start() if right_m else len(text)
    sent = text[left:right].strip(" \x00")
    if len(sent) <= limit:
        return sent
    # Trim around the match, on word boundaries, preserving a verbatim substring.
    rel_s = match_start - left
    rel_e = match_end - left
    start = max(0, rel_s - 150)
    end = min(len(sent), max(rel_e + 200, start + limit))
    if end - start > limit:
        end = start + limit
    if start > 0:
        sp = sent.find(" ", start)
        if 0 <= sp < rel_s:
            start = sp + 1
    if end < len(sent):
        sp = sent.rfind(" ", rel_e, end)
        if sp > rel_e:
            end = sp
    return sent[start:end].strip()


def xpath_for(node: Tag) -> str:
    parts = []
    cur = node
    while isinstance(cur, Tag) and cur.name != "[document]":
        parent = cur.parent
        if parent is None or not isinstance(parent, Tag):
            parts.append("/" + cur.name)
            break
        same = [c for c in parent.find_all(cur.name, recursive=False)]
        idx = same.index(cur) + 1 if cur in same else 1
        parts.append(f"/{cur.name}[{idx}]")
        cur = parent
    return "/" + "/".join(reversed(parts))


BLOCK_TAGS = {
    "p", "li", "dd", "dt", "h1", "h2", "h3", "h4", "h5", "h6",
    "td", "th", "caption", "blockquote", "figcaption", "pre",
}


def html_hits(raw: bytes, content_type: str):
    text = raw.decode("utf-8", errors="replace")
    soup = BeautifulSoup(text, "html.parser")
    for bad in soup(["script", "style", "noscript", "svg", "template"]):
        bad.decompose()
    seen = set()
    hits = []
    nodes = soup.find_all(list(BLOCK_TAGS))
    for node in nodes:
        # Skip a node if a descendant block node will be handled separately.
        if node.find(list(BLOCK_TAGS)) is not None:
            continue
        t = norm(node.get_text())
        if not t or not RX.search(t):
            continue
        xp = xpath_for(node)
        for m in RX.finditer(t):
            q = extract_sentence(t, m.start(), m.end())
            key = (xp, q)
            if not q or key in seen:
                continue
            seen.add(key)
            hits.append({"quote": q, "node": xp})
    # If no semantic block matched, fall back to body-level sentence extraction.
    if not hits and soup.body:
        t = norm(soup.body.get_text())
        for m in RX.finditer(t):
            q = extract_sentence(t, m.start(), m.end())
            if q:
                hits.append({"quote": q, "node": "//body"})
    return hits


def pdf_hits(raw: bytes):
    import fitz

    doc = fitz.open(stream=raw, filetype="pdf")
    hits = []
    seen = set()
    for i, page in enumerate(doc, start=1):
        t = norm(page.get_text("text", sort=True))
        for m in RX.finditer(t):
            q = extract_sentence(t, m.start(), m.end())
            key = (i, q)
            if not q or key in seen:
                continue
            seen.add(key)
            hits.append({"quote": q, "pdf_page": i})
    doc.close()
    return hits


def extract_file(path: Path, content_type: str):
    raw = path.read_bytes()
    is_pdf = path.suffix.lower() == ".pdf" or raw[:5] == b"%PDF-"
    if is_pdf:
        return pdf_hits(raw)
    return html_hits(raw, content_type)


def load_manifest():
    if MANIFEST.exists():
        try:
            data = json.loads(MANIFEST.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return data
        except Exception:
            pass
    return []


def save_manifest(items):
    # Stable list by first request sequence encoded in filename.
    items = sorted(items, key=lambda x: x.get("file", ""))
    MANIFEST.write_text(json.dumps(items, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def find_html_locator(path: Path, quote: str) -> str:
    text = path.read_text(encoding="utf-8", errors="replace")
    soup = BeautifulSoup(text, "html.parser")
    for bad in soup(["script", "style", "noscript", "svg", "template"]):
        bad.decompose()
    best = None
    best_len = None
    for node in soup.find_all(True):
        t = norm(node.get_text())
        if quote in t:
            if best is None or len(t) < best_len:
                best = node
                best_len = len(t)
    if best is None:
        raise ValueError(f"quote not found in HTML: {quote[:120]!r}")
    return xpath_for(best)


def find_pdf_page(path: Path, quote: str) -> int:
    import fitz

    doc = fitz.open(stream=path.read_bytes(), filetype="pdf")
    found = None
    for i, page in enumerate(doc, start=1):
        t = norm(page.get_text("text", sort=True))
        if quote in t:
            found = i
            break
    doc.close()
    if found is None:
        raise ValueError(f"quote not found in PDF: {quote[:120]!r}")
    return found


def cmd_curate():
    items = load_manifest()
    by_file = {it.get("file"): it for it in items}
    errors = []
    missing_keys = [k for k in FINAL_HITS if k not in by_file]
    if missing_keys:
        errors.append(f"FINAL_HITS files absent from manifest: {missing_keys}")
    for it in items:
        fname = it.get("file")
        path = BASE / fname
        if not path.exists():
            errors.append(f"missing saved file: {fname}")
            continue
        quotes = FINAL_HITS.get(fname, [])
        hits = []
        for q in quotes:
            try:
                raw = path.read_bytes()
                if path.suffix.lower() == ".pdf" or raw[:5] == b"%PDF-":
                    loc = {"quote": q, "pdf_page": find_pdf_page(path, q)}
                else:
                    loc = {"quote": q, "node": find_html_locator(path, q)}
                if loc not in hits:
                    hits.append(loc)
            except Exception as e:
                errors.append(f"{fname}: {e}")
        it["hits"] = hits
    if errors:
        for e in errors:
            print("ERROR:", e)
        raise SystemExit(1)
    save_manifest(items)
    print(json.dumps({
        "items": len(items),
        "files_with_hits": sum(1 for it in items if it.get("hits")),
        "hits": sum(len(it.get("hits", [])) for it in items),
    }, ensure_ascii=False))


def cmd_fetch(url: str):
    url = normalize_url(url)
    if not allowed_url(url):
        print(json.dumps({"error": "host_or_scheme_not_allowed", "url": url}, ensure_ascii=False))
        return 2
    rows = read_log()
    if any(normalize_url(r.get("url", "")) == url for r in rows):
        print(json.dumps({"error": "duplicate_request_refused", "url": url}, ensure_ascii=False))
        return 3
    used = len(rows)
    total = sum(int(r.get("bytes_received") or 0) for r in rows)
    if used >= MAX_REQUESTS:
        print(json.dumps({"error": "request_budget_exhausted", "used": used}, ensure_ascii=False))
        return 4
    if total >= MAX_TOTAL:
        print(json.dumps({"error": "total_byte_budget_exhausted", "bytes": total}, ensure_ascii=False))
        return 5

    original = url
    current = url
    visited = set()
    session = requests.Session()
    session.trust_env = False
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36",
        "Accept": "text/html,application/xhtml+xml,application/pdf;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.8",
    }

    while True:
        if current in visited:
            print(json.dumps({"error": "redirect_loop", "url": current}, ensure_ascii=False))
            return 6
        visited.add(current)
        rows = read_log()
        used = len(rows)
        total = sum(int(r.get("bytes_received") or 0) for r in rows)
        if used >= MAX_REQUESTS:
            print(json.dumps({"error": "request_budget_exhausted", "used": used}, ensure_ascii=False))
            return 4
        if any(normalize_url(r.get("url", "")) == current for r in rows):
            print(json.dumps({"error": "duplicate_request_refused", "url": current}, ensure_ascii=False))
            return 3
        if not allowed_url(current):
            print(json.dumps({"error": "redirect_host_not_allowed", "url": current}, ensure_ascii=False))
            return 2

        seq = used + 1
        started = time.time()
        rec = {
            "seq": seq,
            "timestamp_utc": now(),
            "url": current,
            "method": "GET",
            "status": None,
            "content_type": None,
            "bytes_received": 0,
            "cumulative_bytes": total,
            "outcome": "started",
            "duration_sec": None,
        }
        try:
            resp = session.get(
                current,
                headers=headers,
                timeout=TIMEOUT,
                allow_redirects=False,
                stream=True,
            )
            rec["status"] = resp.status_code
            rec["content_type"] = resp.headers.get("Content-Type")
            rec["duration_sec"] = round(time.time() - started, 3)
            location = resp.headers.get("Location")
            if location:
                rec["location"] = urljoin(current, location)

            if 300 <= resp.status_code < 400 and location:
                rec["outcome"] = "redirect"
                resp.close()
                rec["cumulative_bytes"] = total + rec["bytes_received"]
                append_log(rec)
                nxt = normalize_url(urljoin(current, location))
                if not allowed_url(nxt):
                    print(json.dumps({"error": "redirect_host_not_allowed", "url": nxt}, ensure_ascii=False))
                    return 2
                if nxt == current:
                    print(json.dumps({"error": "redirect_loop", "url": nxt}, ensure_ascii=False))
                    return 6
                current = nxt
                continue

            if resp.status_code != 200:
                rec["outcome"] = f"http_{resp.status_code}"
                resp.close()
                rec["cumulative_bytes"] = total + rec["bytes_received"]
                append_log(rec)
                print(json.dumps({"error": rec["outcome"], "seq": seq, "url": current}, ensure_ascii=False))
                return 7

            clen = resp.headers.get("Content-Length")
            if clen and clen.isdigit() and int(clen) > MAX_ITEM:
                rec["outcome"] = "item_too_large_content_length"
                rec["declared_bytes"] = int(clen)
                resp.close()
                rec["cumulative_bytes"] = total
                append_log(rec)
                print(json.dumps({"error": rec["outcome"], "seq": seq, "url": current}, ensure_ascii=False))
                return 8

            chunks = []
            received = 0
            remaining_total = MAX_TOTAL - total
            too_large_item = False
            too_large_total = False
            for chunk in resp.iter_content(chunk_size=65536):
                if not chunk:
                    continue
                received += len(chunk)
                if received > MAX_ITEM or received > remaining_total:
                    too_large_item = received > MAX_ITEM
                    too_large_total = received > remaining_total and not too_large_item
                    break
                chunks.append(chunk)
            body = b"".join(chunks) if not (too_large_item or too_large_total) else b""
            rec["bytes_received"] = received
            rec["cumulative_bytes"] = total + received
            rec["duration_sec"] = round(time.time() - started, 3)
            resp.close()

            if too_large_item or too_large_total:
                rec["outcome"] = "item_too_large" if too_large_item else "total_byte_budget_exceeded"
                append_log(rec)
                print(json.dumps({"error": rec["outcome"], "seq": seq, "url": current, "bytes": received}, ensure_ascii=False))
                return 8 if too_large_item else 5

            ctype = (rec.get("content_type") or "").lower()
            is_pdf = "pdf" in ctype or body[:5] == b"%PDF-"
            suffix = ".pdf" if is_pdf else ".html"
            filename = f"{seq:03d}_{slug_for(current)}{suffix}"
            dest = BASE / filename
            if dest.exists():
                rec["outcome"] = "destination_exists_refused"
                append_log(rec)
                print(json.dumps({"error": rec["outcome"], "file": filename}, ensure_ascii=False))
                return 9
            with dest.open("xb") as f:
                f.write(body)
            sha = hashlib.sha256(body).hexdigest()
            rec["outcome"] = "saved"
            rec["file"] = filename
            rec["sha256"] = sha
            append_log(rec)

            try:
                hits = extract_file(dest, ctype)
                extract_error = None
            except Exception as e:
                hits = []
                extract_error = f"{type(e).__name__}: {e}"
            items = load_manifest()
            # Replace any accidental prior entry for the same requested URL.
            items = [it for it in items if normalize_url(it.get("url", "")) != normalize_url(original)]
            items.append({
                "url": original,
                "file": filename,
                "sha256": sha,
                "hits": hits,
            })
            save_manifest(items)
            print(json.dumps({
                "seq": seq,
                "url": current,
                "file": filename,
                "sha256": sha,
                "bytes": len(body),
                "hits": len(hits),
                "extract_error": extract_error,
                "request_url": original,
            }, ensure_ascii=False))
            return 0
        except requests.exceptions.Timeout as e:
            rec["outcome"] = "timeout"
            rec["error"] = f"{type(e).__name__}: {e}"
            rec["duration_sec"] = round(time.time() - started, 3)
            rec["cumulative_bytes"] = total + rec["bytes_received"]
            append_log(rec)
            print(json.dumps({"error": "timeout", "seq": seq, "url": current}, ensure_ascii=False))
            return 10
        except requests.exceptions.RequestException as e:
            rec["outcome"] = "network_error"
            rec["error"] = f"{type(e).__name__}: {e}"
            rec["duration_sec"] = round(time.time() - started, 3)
            rec["cumulative_bytes"] = total + rec["bytes_received"]
            append_log(rec)
            print(json.dumps({"error": "network_error", "seq": seq, "url": current, "detail": rec["error"]}, ensure_ascii=False))
            return 11


def cmd_reextract():
    items = load_manifest()
    rows = read_log()
    by_req = {}
    for r in rows:
        if r.get("outcome") == "saved" and r.get("file"):
            by_req[r["file"]] = r
    changed = 0
    for it in items:
        path = BASE / it["file"]
        if not path.exists():
            continue
        rec = by_req.get(it["file"], {})
        hits = extract_file(path, rec.get("content_type") or "")
        if hits != it.get("hits"):
            it["hits"] = hits
            changed += 1
    save_manifest(items)
    print(json.dumps({"items": len(items), "changed": changed}, ensure_ascii=False))


def cmd_status():
    rows = read_log()
    print(json.dumps({
        "requests_used": len(rows),
        "requests_remaining": MAX_REQUESTS - len(rows),
        "bytes_received": sum(int(r.get("bytes_received") or 0) for r in rows),
        "files": [p.name for p in sorted(BASE.iterdir()) if p.is_file()],
    }, ensure_ascii=False, indent=2))


def cmd_grep(pattern: str, path: str, context: int = 1):
    p = BASE / path
    raw = p.read_bytes()
    rx = re.compile(pattern, re.I)
    if p.suffix.lower() == ".pdf" or raw[:5] == b"%PDF-":
        import fitz
        doc = fitz.open(stream=raw, filetype="pdf")
        for i, page in enumerate(doc, start=1):
            t = norm(page.get_text("text", sort=True))
            ms = list(rx.finditer(t))
            if ms:
                print(f"--- physical page {i} ---")
                for m in ms[:20]:
                    print(extract_sentence(t, m.start(), m.end(), limit=700))
        doc.close()
    else:
        text = raw.decode("utf-8", errors="replace")
        soup = BeautifulSoup(text, "html.parser")
        for bad in soup(["script", "style", "noscript", "svg", "template"]):
            bad.decompose()
        for node in soup.find_all(list(BLOCK_TAGS)):
            if node.find(list(BLOCK_TAGS)) is not None:
                continue
            t = norm(node.get_text())
            ms = list(rx.finditer(t))
            if ms:
                xp = xpath_for(node)
                for m in ms[:20]:
                    print(f"--- {xp} ---")
                    print(extract_sentence(t, m.start(), m.end(), limit=700))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    pf = sub.add_parser("fetch")
    pf.add_argument("url")
    sub.add_parser("reextract")
    sub.add_parser("curate")
    sub.add_parser("status")
    pg = sub.add_parser("grep")
    pg.add_argument("pattern")
    pg.add_argument("file")
    args = ap.parse_args()
    if args.cmd == "fetch":
        sys.exit(cmd_fetch(args.url))
    elif args.cmd == "reextract":
        cmd_reextract()
    elif args.cmd == "curate":
        cmd_curate()
    elif args.cmd == "status":
        cmd_status()
    elif args.cmd == "grep":
        cmd_grep(args.pattern, args.file)


if __name__ == "__main__":
    main()
