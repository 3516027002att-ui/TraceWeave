#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Reproducible BEA state GDP/personal-income release capture.

Only public HTML pages on bea.gov/www.bea.gov are requested.  PDF, XLSX,
images, data applications and external sites are never opened; attachment
links are only recorded from the release HTML.
"""

import hashlib
import json
import re
import time
import unicodedata
from pathlib import Path
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

BASE = "https://www.bea.gov"
MAIN_URL = BASE + "/data/gdp/gdp-state"
ARCHIVE_URL = BASE + "/news/archive"
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)
TIMEOUT = 18
DELAY_SECONDS = 1.0
MAX_REQUESTS = 80
ALLOWED_HOSTS = {"www.bea.gov", "bea.gov"}
OUT_DIR = Path.cwd()

TARGET_QUARTERS = [
    "2023Q1", "2023Q2", "2023Q3", "2023Q4",
    "2024Q1", "2024Q2", "2024Q4",
    "2025Q1", "2025Q2", "2025Q3", "2025Q4",
    "2026Q1", "2026Q2", "2026Q3",
]
EXCLUDED_QUARTERS = {"2024Q3"}

# Filtered archive queries: product 461 = GDP by State; product 451 =
# Gross Domestic Product (used for the combined national/state releases in
# 2026).  created_1 values: 2026=1, 2025=2, 2024=3, 2023=4.
ARCHIVE_QUERIES = [
    (461, 4),  # 2023
    (461, 3),  # 2024
    (461, 2),  # 2025
    (461, 1),  # 2026
    (451, 1),  # 2026 combined releases
]

# (quarter, paragraph hint, unique text fragment in the target sentence,
#  scope, kind, industry, count)
CLAIM_SPECS = [
    ("2023Q1", 1, "Real gross domestic product (GDP) increased in all 50 states", "季度", "总量增长", "", 50),
    ("2023Q1", 5, "real GDP increased in 14 of the 23 industry groups", "季度", "其他", "", 14),
    ("2023Q1", 6, "Health care and social assistance increased in all 50 states", "季度", "行业增长", "Health care and social assistance", 50),
    ("2023Q1", 6, "was the leading contributor to growth in 15 states", "季度", "贡献居首", "Health care and social assistance", 15),
    ("2023Q1", 7, "Retail trade increased in all 50 states", "季度", "行业增长", "Retail trade", 50),
    ("2023Q1", 7, "was the leading contributor to growth in 8 states", "季度", "贡献居首", "Retail trade", 8),
    ("2023Q1", 8, "Agriculture, forestry, fishing, and hunting increased in 33 states", "季度", "行业增长", "Agriculture, forestry, fishing, and hunting", 33),
    ("2023Q1", 8, "was the leading contributor to growth in 13 states", "季度", "贡献居首", "Agriculture, forestry, fishing, and hunting", 13),
    ("2023Q1", 9, "Finance and insurance decreased in all 50 states", "季度", "其他", "Finance and insurance", 50),

    ("2023Q2", 1, "Real gross domestic product (GDP) increased in 44 states", "季度", "总量增长", "", 44),
    ("2023Q2", 4, "real GDP increased in 14 of the 23 industry groups", "季度", "其他", "", 14),
    ("2023Q2", 5, "Utilities increased in all 50 states", "季度", "行业增长", "Utilities", 50),
    ("2023Q2", 5, "was the leading contributor to growth in 22 states", "季度", "贡献居首", "Utilities", 22),
    ("2023Q2", 6, "Professional, scientific, and technical services increased in all 50 states", "季度", "行业增长", "Professional, scientific, and technical services", 50),
    ("2023Q2", 6, "was the leading contributor to growth in 2 states", "季度", "贡献居首", "Professional, scientific, and technical services", 2),
    ("2023Q2", 7, "Durable-goods manufacturing increased in 48 states", "季度", "行业增长", "Durable-goods manufacturing", 48),
    ("2023Q2", 8, "Mining increased in 43 states", "季度", "行业增长", "Mining", 43),
    ("2023Q2", 8, "was the leading contributor to growth in 8 states", "季度", "贡献居首", "Mining", 8),
    ("2023Q2", 9, "Accommodation and food services decreased in 49 states", "季度", "其他", "Accommodation and food services", 49),
    ("2023Q2", 10, "Agriculture, forestry, fishing, and hunting increased in 25 states", "季度", "行业增长", "Agriculture, forestry, fishing, and hunting", 25),
    ("2023Q2", 10, "was the leading contributor to growth in 6 states", "季度", "贡献居首", "Agriculture, forestry, fishing, and hunting", 6),

    ("2023Q3", 1, "Real gross domestic product (GDP) increased in all 50 states", "季度", "总量增长", "", 50),
    ("2023Q3", 5, "Real GDP also increased in 15 of the 23 industry groups", "季度", "其他", "", 15),
    ("2023Q3", 6, "Agriculture, forestry, fishing, and hunting, which decreased nationally and in 33 states", "季度", "其他", "Agriculture, forestry, fishing, and hunting", 33),
    ("2023Q3", 7, "Retail trade was the leading contributor to growth in 39 states", "季度", "贡献居首", "Retail trade", 39),
    ("2023Q3", 8, "Nondurable-goods manufacturing was the leading contributor to growth in three states", "季度", "贡献居首", "Nondurable-goods manufacturing", 3),

    ("2023Q4", 1, "Real gross domestic product (GDP) increased in all 50 states", "季度", "总量增长", "", 50),
    ("2023Q4", 1, "real, or inflation-adjusted, GDP also increased in 49 states", "年度", "总量增长", "", 49),
    ("2023Q4", 4, "Real GDP increased in 18 of the 23 industry groups", "季度", "其他", "", 18),
    ("2023Q4", 5, "Construction, which increased in 45 states", "季度", "行业增长", "Construction", 45),
    ("2023Q4", 5, "was the leading contributor to growth in 3 states", "季度", "贡献居首", "Construction", 3),
    ("2023Q4", 6, "Agriculture, forestry, fishing, and hunting, which increased nationally and in 32 states", "季度", "行业增长", "Agriculture, forestry, fishing, and hunting", 32),
    ("2023Q4", 7, "Retail trade, which increased in all 50 states", "季度", "行业增长", "Retail trade", 50),
    ("2023Q4", 7, "was the leading contributor to growth in 14 states", "季度", "贡献居首", "Retail trade", 14),
    ("2023Q4", 9, "Real GDP increased in 17 of the 23 industry groups", "年度", "其他", "", 17),
    ("2023Q4", 10, "Mining increased in 43 states", "年度", "行业增长", "Mining", 43),
    ("2023Q4", 10, "was the leading contributor to growth in seven states", "年度", "贡献居首", "Mining", 7),
    ("2023Q4", 11, "Retail trade increased in all 50 states", "年度", "行业增长", "Retail trade", 50),
    ("2023Q4", 11, "was the leading contributor to growth in 23 states", "年度", "贡献居首", "Retail trade", 23),
    ("2023Q4", 12, "Health care and social assistance increased in 49 states", "年度", "行业增长", "Health care and social assistance", 49),
    ("2023Q4", 12, "was the leading contributor to growth in 6 states", "年度", "贡献居首", "Health care and social assistance", 6),
    ("2023Q4", 13, "Finance and insurance decreased in 43 states", "年度", "其他", "Finance and insurance", 43),

    ("2024Q1", 1, "Real gross domestic product increased in 39 states", "季度", "总量增长", "", 39),
    ("2024Q1", 5, "Real GDP increased in 15 of the 23 industry groups", "季度", "其他", "", 15),
    ("2024Q1", 6, "Construction, which increased in 46 states", "季度", "行业增长", "Construction", 46),
    ("2024Q1", 6, "was the leading contributor to growth in 10 states", "季度", "贡献居首", "Construction", 10),
    ("2024Q1", 7, "Agriculture, forestry, fishing, and hunting, which increased in 34 states", "季度", "行业增长", "Agriculture, forestry, fishing, and hunting", 34),
    ("2024Q1", 7, "was the leading contributor to growth in 6 states", "季度", "贡献居首", "Agriculture, forestry, fishing, and hunting", 6),
    ("2024Q1", 7, "was the leading offset to growth in 9 states", "季度", "抵消最多", "Agriculture, forestry, fishing, and hunting", 9),

    ("2024Q2", 1, "Real gross domestic product increased in 49 states", "季度", "总量增长", "", 49),
    ("2024Q2", 5, "Real GDP increased in 16 of the 23 industry groups", "季度", "其他", "", 16),
    ("2024Q2", 6, "Agriculture, forestry, fishing, and hunting, which increased in 29 states", "季度", "行业增长", "Agriculture, forestry, fishing, and hunting", 29),
    ("2024Q2", 6, "was the leading contributor to growth in 11 states", "季度", "贡献居首", "Agriculture, forestry, fishing, and hunting", 11),
    ("2024Q2", 6, "was the leading offset to growth in 10 states", "季度", "抵消最多", "Agriculture, forestry, fishing, and hunting", 10),
    ("2024Q2", 7, "Nondurable-goods manufacturing, which increased in all 50 states", "季度", "行业增长", "Nondurable-goods manufacturing", 50),
    ("2024Q2", 7, "was the leading contributor to growth in 12 states", "季度", "贡献居首", "Nondurable-goods manufacturing", 12),
    ("2024Q2", 8, "Mining, which declined in 33 states", "季度", "其他", "Mining", 33),

    ("2024Q4", 1, "Real gross domestic product (GDP) increased in 48 states", "季度", "总量增长", "", 48),
    ("2024Q4", 1, "real, or inflation-adjusted, GDP also increased in 48 states", "年度", "总量增长", "", 48),
    ("2024Q4", 4, "Real GDP increased in 15 of the 23 industry groups", "季度", "其他", "", 15),
    ("2024Q4", 5, "Agriculture, forestry, fishing, and hunting, which increased in 17 states", "季度", "行业增长", "Agriculture, forestry, fishing, and hunting", 17),
    ("2024Q4", 5, "was the leading contributor to growth in six states", "季度", "贡献居首", "Agriculture, forestry, fishing, and hunting", 6),
    ("2024Q4", 6, "Mining, which increased in 45 states", "季度", "行业增长", "Mining", 45),
    ("2024Q4", 6, "was the leading contributor to growth in five states", "季度", "贡献居首", "Mining", 5),
    ("2024Q4", 7, "Construction, which increased in 48 states", "季度", "行业增长", "Construction", 48),
    ("2024Q4", 9, "Real GDP increased in 19 of the 23 industry groups", "年度", "其他", "", 19),
    ("2024Q4", 10, "Retail trade, which increased in all 50 states", "年度", "行业增长", "Retail trade", 50),
    ("2024Q4", 10, "was the leading contributor to growth in 30 states", "年度", "贡献居首", "Retail trade", 30),
    ("2024Q4", 11, "Nondurable-goods manufacturing, which increased in 49 states", "年度", "行业增长", "Nondurable-goods manufacturing", 49),
    ("2024Q4", 11, "was the leading contributor to growth in four states", "年度", "贡献居首", "Nondurable-goods manufacturing", 4),
    ("2024Q4", 12, "Agriculture, forestry, and fishing, which increased in 36 states", "年度", "行业增长", "Agriculture, forestry, and fishing", 36),
    ("2024Q4", 12, "was the leading contributor to growth in two states", "年度", "贡献居首", "Agriculture, forestry, and fishing", 2),

    ("2025Q1", 1, "Real gross domestic product decreased in 39 states", "季度", "总量下降", "", 39),
    ("2025Q1", 5, "Real GDP decreased in 16 of the 23 industry groups", "季度", "其他", "", 16),
    ("2025Q1", 6, "Agriculture, forestry, fishing, and hunting, which decreased in 39 states", "季度", "其他", "Agriculture, forestry, fishing, and hunting", 39),
    ("2025Q1", 6, "was the leading contributor to the decreases in 11 states", "季度", "抵消最多", "Agriculture, forestry, fishing, and hunting", 11),
    ("2025Q1", 7, "Mining, which decreased in 43 states", "季度", "其他", "Mining", 43),
    ("2025Q1", 7, "was the leading contributor to the decreases in eight states", "季度", "抵消最多", "Mining", 8),
    ("2025Q1", 8, "Finance and insurance, which decreased in all 50 states", "季度", "其他", "Finance and insurance", 50),
    ("2025Q1", 8, "was the leading contributor to decreases in 18 states", "季度", "抵消最多", "Finance and insurance", 18),
    ("2025Q1", 9, "Real estate and rental and leasing, which increased in all 50 states", "季度", "行业增长", "Real estate and rental and leasing", 50),

    ("2025Q2", 3, "Real GDP increased in 48 states", "季度", "总量增长", "", 48),
    ("2025Q2", 4, "real GDP increased in 15 of the 23 industry groups", "季度", "其他", "", 15),
    ("2025Q2", 5, "Mining, quarrying, and oil and gas extraction increased in 45 states", "季度", "行业增长", "Mining, quarrying, and oil and gas extraction", 45),
    ("2025Q2", 5, "was the leading contributor to growth in eight states", "季度", "贡献居首", "Mining, quarrying, and oil and gas extraction", 8),
    ("2025Q2", 6, "Agriculture, forestry, fishing, and hunting increased in 27 states", "季度", "行业增长", "Agriculture, forestry, fishing, and hunting", 27),
    ("2025Q2", 6, "was the leading contributor to growth in six states", "季度", "贡献居首", "Agriculture, forestry, fishing, and hunting", 6),
    ("2025Q2", 6, "was the leading offset to growth in six states", "季度", "抵消最多", "Agriculture, forestry, fishing, and hunting", 6),

    ("2025Q3", 3, "Real GDP increased in all 50 states", "季度", "总量增长", "", 50),
    ("2025Q3", 4, "real GDP increased in 19 of the 23 industry groups", "季度", "其他", "", 19),
    ("2025Q3", 5, "Agriculture, forestry, fishing, and hunting increased in 34 states", "季度", "行业增长", "Agriculture, forestry, fishing, and hunting", 34),
    ("2025Q3", 6, "Durable-goods manufacturing increased in all 50 states", "季度", "行业增长", "Durable-goods manufacturing", 50),
    ("2025Q3", 6, "was the leading contributor to growth in 13 states", "季度", "贡献居首", "Durable-goods manufacturing", 13),

    ("2025Q4", 14, "real GDP increased in 35 states", "季度", "总量增长", "", 35),
    ("2025Q4", 23, "real GDP increased in all 50 states", "年度", "总量增长", "", 50),
    ("2026Q1", 13, "real GDP increased in 46 states", "季度", "总量增长", "", 46),
    ("2026Q2", 13, "real GDP increased in 44 states", "季度", "总量增长", "", 44),
]

SESSION = requests.Session()
SESSION.headers.update({
    "User-Agent": USER_AGENT,
    "Accept": "text/html,application/xhtml+xml",
})
REQUEST_COUNT = 0


def norm_text(value):
    return " ".join(unicodedata.normalize("NFKC", value).split())


def request_html(url):
    global REQUEST_COUNT
    host = (urlparse(url).hostname or "").lower()
    if host not in ALLOWED_HOSTS:
        raise RuntimeError("refusing non-BEA URL: " + url)
    if REQUEST_COUNT >= MAX_REQUESTS:
        raise RuntimeError("request limit reached")
    time.sleep(DELAY_SECONDS)
    REQUEST_COUNT += 1
    try:
        response = SESSION.get(url, timeout=TIMEOUT)
    except Exception as exc:
        raise RuntimeError(f"{type(exc).__name__}: {exc}") from exc
    final_host = (urlparse(response.url).hostname or "").lower()
    if final_host not in ALLOWED_HOSTS:
        raise RuntimeError("redirected to non-BEA URL: " + response.url)
    return response


def is_target_title(title):
    low = title.lower()
    if "gross domestic product by state" in low:
        return True
    if "state gdp" in low and "state personal income" in low:
        return True
    return False


def quarter_from_title(title):
    match = re.search(
        r"\b(1st|2nd|3rd|4th)\s+Quarter(?:\s+and\s+Year)?\s+(20\d{2})\b",
        title,
    )
    if not match:
        return None
    ordinal = {"1st": "Q1", "2nd": "Q2", "3rd": "Q3", "4th": "Q4"}[match.group(1)]
    return match.group(2) + ordinal


def discover_releases():
    candidates = {quarter: [] for quarter in TARGET_QUARTERS}
    discovery_errors = []
    urls = [MAIN_URL]
    for product_id, created in ARCHIVE_QUERIES:
        urls.append(
            f"{ARCHIVE_URL}?field_related_product_target_id={product_id}"
            f"&created_1={created}&title="
        )

    for url in urls:
        try:
            response = request_html(url)
            if response.status_code != 200:
                raise RuntimeError(f"HTTP {response.status_code}")
            soup = BeautifulSoup(response.content, "html.parser")
            for anchor in soup.select("a[href]"):
                href = urljoin(BASE + "/", anchor.get("href", ""))
                parsed = urlparse(href)
                if (parsed.hostname or "").lower() not in ALLOWED_HOSTS:
                    continue
                if not re.match(r"^/news/20\d{2}/", parsed.path):
                    continue
                title = norm_text(anchor.get_text(" ", strip=True))
                if not is_target_title(title):
                    continue
                quarter = quarter_from_title(title)
                if not quarter or quarter not in candidates or quarter in EXCLUDED_QUARTERS:
                    continue
                if href not in [item[1] for item in candidates[quarter]]:
                    candidates[quarter].append((title, href))
        except Exception as exc:
            discovery_errors.append(f"{url} -> {exc}")

    return candidates, discovery_errors


def extract_release_title(soup):
    node = soup.select_one("article .tab-pane.active h1")
    if node:
        title = norm_text(node.get_text(" ", strip=True))
        if title:
            return title
    for node in soup.select("article h1"):
        title = norm_text(node.get_text(" ", strip=True))
        if title and title != "News Release":
            return title
    if soup.title:
        title = norm_text(soup.title.get_text(" ", strip=True))
        return title.split(" | ")[0].strip()
    return ""


def extract_body(soup):
    node = soup.select_one("article .release-body .field--name-body")
    if node is None:
        return None
    paragraphs = []
    for element in node.select("p,li,h3,h4"):
        text = norm_text(element.get_text(" ", strip=True))
        if text:
            paragraphs.append(text)
    return paragraphs


def extract_attachment_links(soup):
    xlsx = []
    pdf = []
    for anchor in soup.select("a[href]"):
        href = urljoin(BASE + "/", anchor.get("href", ""))
        path = urlparse(href).path.lower()
        if path.endswith(".xlsx"):
            if href not in xlsx:
                xlsx.append(href)
        elif path.endswith(".pdf"):
            if href not in pdf:
                pdf.append(href)
    return xlsx, pdf


def split_sentences(paragraph):
    protected = paragraph
    replacements = [
        ("U.S.", "U_S"), ("D.C.", "D_C"), ("e.g.", "e_g"),
        ("i.e.", "i_e"), ("a.m.", "a_m"), ("p.m.", "p_m"),
    ]
    for old, new in replacements:
        protected = protected.replace(old, new)
    parts = re.split(r'(?<=[.!?])\s+(?=[A-Z"(\u201c])', protected)
    sentences = []
    for part in parts:
        text = (part.replace("U_S", "U.S.").replace("D_C", "D.C.")
                .replace("e_g", "e.g.").replace("i_e", "i.e.")
                .replace("a_m", "a.m.").replace("p_m", "p.m."))
        if text:
            sentences.append(text)
    return sentences


def sentence_with_match(paragraph, match):
    for sentence in split_sentences(paragraph):
        if match in sentence:
            return sentence
    return paragraph


def build_claims(entries):
    body_by_quarter = {
        entry["quarter"]: entry["body"]
        for entry in entries
        if not entry["error"]
    }
    order = {quarter: index for index, quarter in enumerate(TARGET_QUARTERS)}
    claims = []
    claim_errors = []
    for spec_index, (quarter, hint, match, scope, kind, industry, count) in enumerate(CLAIM_SPECS):
        paragraphs = body_by_quarter.get(quarter)
        if not paragraphs:
            claim_errors.append(f"{quarter}: release body unavailable for {match}")
            continue
        paragraph_no = None
        if 1 <= hint <= len(paragraphs) and match in paragraphs[hint - 1]:
            paragraph_no = hint
        else:
            for index, paragraph in enumerate(paragraphs, 1):
                if match in paragraph:
                    paragraph_no = index
                    break
        if paragraph_no is None:
            claim_errors.append(f"{quarter}: sentence fragment not found: {match}")
            continue
        quote = sentence_with_match(paragraphs[paragraph_no - 1], match)
        claims.append({
            "quarter": quarter,
            "paragraph": paragraph_no,
            "scope": scope,
            "kind": kind,
            "industry": industry,
            "count": count,
            "quote": quote,
            "_order": (order[quarter], paragraph_no, spec_index),
        })
    claims.sort(key=lambda item: item["_order"])
    for claim in claims:
        claim.pop("_order", None)
    return claims, claim_errors


def main():
    candidates, discovery_errors = discover_releases()
    entries = []
    errors = list(discovery_errors)

    for quarter in TARGET_QUARTERS:
        candidate_list = candidates.get(quarter, [])
        if not candidate_list:
            entries.append({
                "quarter": quarter,
                "url": "",
                "sha256": "",
                "title": "",
                "body": [],
                "xlsx": [],
                "pdf": [],
                "error": "未找到已发布的对应新闻稿；gdp-state主入口及archive筛选结果均未收录",
            })
            errors.append(f"{quarter}: not found in gdp-state/archive")
            continue

        title, url = candidate_list[0]
        entry = {
            "quarter": quarter,
            "url": url,
            "sha256": "",
            "title": title,
            "body": [],
            "xlsx": [],
            "pdf": [],
            "error": "",
        }
        try:
            response = request_html(url)
            if response.status_code != 200:
                raise RuntimeError(f"HTTP {response.status_code}")
            data = response.content
            soup = BeautifulSoup(data, "html.parser")
            page_title = extract_release_title(soup)
            body = extract_body(soup)
            if body is None:
                raise RuntimeError("missing selector article .release-body .field--name-body")
            xlsx, pdf = extract_attachment_links(soup)
            (OUT_DIR / f"{quarter}.html").write_bytes(data)
            entry["sha256"] = hashlib.sha256(data).hexdigest()
            entry["title"] = page_title or title
            entry["body"] = body
            entry["xlsx"] = xlsx
            entry["pdf"] = pdf
        except Exception as exc:
            entry["error"] = f"{url} -> {exc}"
            errors.append(f"{quarter}: {url} -> {exc}")
        entries.append(entry)

    index_path = OUT_DIR / "index.json"
    index_path.write_text(
        json.dumps(entries, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    claims, claim_errors = build_claims(entries)
    errors.extend(claim_errors)
    claims_path = OUT_DIR / "claims.json"
    claims_path.write_text(
        json.dumps(claims, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    success = sum(1 for entry in entries if not entry["error"])
    print(f"requests={REQUEST_COUNT}")
    print(f"success={success}/{len(entries)}")
    print(f"claims={len(claims)}")
    if errors:
        print("errors:")
        for error in errors:
            print(" -", error)
    else:
        print("errors=0")


if __name__ == "__main__":
    main()
