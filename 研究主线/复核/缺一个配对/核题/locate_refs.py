#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import fitz
import requests


ROOT = Path(__file__).resolve().parent
REFS_PATH = ROOT / "refs.json"
META_DIR = ROOT / "metadata"

MAX_REQUESTS = 28
TIMEOUT_SECONDS = 16
MIN_INTERVAL_SECONDS = 1.05
MAX_QUOTE_WORDS = 22

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0 Safari/537.36"
)

PAPERS: dict[str, dict[str, Any]] = {
    "propp_2002": {
        "arxiv_id": "math/0209005",
        "doi_hint": "10.48550/arXiv.math/0209005",
        "title_hint": "Lattice structure for orientations of graphs",
        "saved_pdf": "propp_2002_lattice_structure_orientations.pdf",
        "openalex_url": "https://api.openalex.org/works/https://doi.org/10.48550/arXiv.math/0209005",
        "openalex_mode": "doi_direct",
        "crossref_url": (
            "https://api.crossref.org/works?"
            "query.bibliographic=Lattice%20structure%20for%20orientations%20of%20graphs&rows=5"
        ),
        "crossref_mode": "title_query",
        "s2_url": (
            "https://api.semanticscholar.org/graph/v1/paper/"
            "arXiv:math/0209005?fields=title,authors,year,venue,publicationVenue,"
            "journal,externalIds,url,openAccessPdf,publicationDate,publicationTypes"
        ),
        "s2_mode": "arxiv_direct",
        "arxiv_abs_url": "https://arxiv.org/abs/math/0209005",
        "arxiv_pdf_url": "https://arxiv.org/pdf/math/0209005",
        "formal_pdf_url": "https://www.combinatorics.org/ojs/index.php/eljc/article/download/v32i4p26/pdf",
        "landing_url": "https://doi.org/10.37236/9474",
        "final_title": "Lattice Structure for Orientations of Graphs",
        "final_authors": ["James Propp"],
        "author_override": ["James Propp"],
        "final_year": 2025,
        "year_preprint": 2002,
        "final_doi": "10.37236/9474",
        "final_pages": None,
    },
    "hewitt_2019": {
        "arxiv_id": None,
        "doi_hint": "10.18653/v1/D19-1275",
        "title_hint": "Designing and Interpreting Probes with Control Tasks",
        "saved_pdf": "hewitt_liang_2019_probes_control_tasks.pdf",
        "openalex_url": "https://api.openalex.org/works/https://doi.org/10.18653/v1/D19-1275",
        "openalex_mode": "doi_direct",
        "crossref_url": "https://api.crossref.org/works/10.18653/v1/D19-1275",
        "crossref_mode": "doi_direct",
        "s2_url": (
            "https://api.semanticscholar.org/graph/v1/paper/"
            "DOI:10.18653/v1/D19-1275?fields=title,authors,year,venue,publicationVenue,"
            "journal,externalIds,url,openAccessPdf,publicationDate,publicationTypes"
        ),
        "s2_mode": "doi_direct",
        "arxiv_abs_url": None,
        "arxiv_pdf_url": None,
        "landing_url": "https://aclanthology.org/D19-1275/",
        "formal_pdf_url": "https://aclanthology.org/D19-1275.pdf",
        "final_title": "Designing and Interpreting Probes with Control Tasks",
        "final_authors": ["John Hewitt", "Percy Liang"],
        "final_year": 2019,
        "year_preprint": 2019,
        "final_doi": "10.18653/v1/D19-1275",
        "final_pages": "2733-2743",
    },
    "feng_2024": {
        "arxiv_id": "2406.19501",
        "doi_hint": "10.48550/arXiv.2406.19501",
        "title_hint": "Monitoring Latent World States in Language Models with Propositional Probes",
        "saved_pdf": "feng_russell_steinhardt_2025_propositional_probes.pdf",
        "openalex_url": "https://api.openalex.org/works/https://doi.org/10.48550/arXiv.2406.19501",
        "openalex_mode": "doi_direct",
        "crossref_url": (
            "https://api.crossref.org/works?"
            "query.bibliographic=Monitoring%20Latent%20World%20States%20in%20Language%20Models%20with%20Propositional%20Probes&rows=5"
        ),
        "crossref_mode": "title_query",
        "s2_url": (
            "https://api.semanticscholar.org/graph/v1/paper/"
            "arXiv:2406.19501?fields=title,authors,year,venue,publicationVenue,"
            "journal,externalIds,url,openAccessPdf,publicationDate,publicationTypes"
        ),
        "s2_mode": "arxiv_direct",
        "arxiv_abs_url": "https://arxiv.org/abs/2406.19501",
        "arxiv_pdf_url": "https://arxiv.org/pdf/2406.19501",
        "landing_url": "https://arxiv.org/abs/2406.19501",
        "final_title": "Monitoring Latent World States in Language Models with Propositional Probes",
        "final_authors": ["Jiahai Feng", "Stuart Russell", "Jacob Steinhardt"],
        "author_override": ["Jiahai Feng", "Stuart Russell", "Jacob Steinhardt"],
        "final_year": 2025,
        "year_preprint": 2024,
        "final_doi": "10.48550/arXiv.2406.19501",
        "final_pages": "19337-19359",
    },
}

META_FILES = {
    ("propp_2002", "openalex"): "propp_2002_openalex.json",
    ("propp_2002", "crossref"): "propp_2002_crossref.json",
    ("propp_2002", "s2"): "propp_2002_semanticscholar.json",
    ("propp_2002", "arxiv_abs"): "propp_2002_arxiv_abs.json",
    ("hewitt_2019", "openalex"): "hewitt_2019_openalex.json",
    ("hewitt_2019", "crossref"): "hewitt_2019_crossref.json",
    ("hewitt_2019", "s2"): "hewitt_2019_semanticscholar.json",
    ("feng_2024", "openalex"): "feng_2024_openalex.json",
    ("feng_2024", "crossref"): "feng_2024_crossref.json",
    ("feng_2024", "s2"): "feng_2024_semanticscholar.json",
    ("feng_2024", "arxiv_abs"): "feng_2024_arxiv_abs.json",
    ("feng_2024", "openreview_search"): "feng_2024_openreview_search.json",
}

SELECTIONS: dict[str, dict[str, dict[str, Any] | None]] = {
    "propp_2002": {
        "fixed circulation": None,
        "push down": None,
    },
    "hewitt_2019": {
        "control task": None,
        "selectivity": None,
    },
    "feng_2024": {
        "binding": None,
        "tuple": None,
    },
}

TERMS = {
    "propp_2002": [
        ("fixed circulation", r"\bfixed[-\s]+circulation(s)?\b"),
        ("push down", r"\bpush(?:ing)?[-\s]?down\b|\bpush\s+down\b"),
    ],
    "hewitt_2019": [
        ("control task", r"\bcontrol\s+task(s)?\b"),
        ("selectivity", r"\bselectivity\b"),
    ],
    "feng_2024": [
        ("binding", r"\bbinding(s)?\b|\bbind\b"),
        ("tuple", r"\btuple(s)?\b"),
    ],
}


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\u00ad", "")
    text = text.replace("ﬁ", "fi").replace("ﬂ", "fl").replace("ﬀ", "ff")
    text = re.sub(r"-\s*\n\s*", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def normalize_title(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", unicodedata.normalize("NFKD", text).lower())


def word_count(text: str) -> int:
    return len([token for token in text.split() if token])


def get_path(meta_key: str) -> Path:
    return META_DIR / meta_key


def load_json(path: Path) -> Any:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(obj, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


class Fetcher:
    def __init__(self, offline: bool = False, prior_requests: list[dict[str, Any]] | None = None) -> None:
        self.offline = offline
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": USER_AGENT})
        self.requests: list[dict[str, Any]] = list(prior_requests or [])
        self.count = len(self.requests)
        self.last_end: float | None = time.monotonic() if self.requests else None

    def get(
        self,
        item_id: str,
        service: str,
        url: str,
        purpose: str,
        query_mode: str,
    ) -> tuple[dict[str, Any], bytes | None]:
        if self.offline:
            raise RuntimeError("network access is disabled")
        if self.count >= MAX_REQUESTS:
            raise RuntimeError(f"request limit reached: {MAX_REQUESTS}")

        wait_s = 0.0
        if self.last_end is not None:
            remaining = MIN_INTERVAL_SECONDS - (time.monotonic() - self.last_end)
            if remaining > 0:
                wait_s = remaining
                time.sleep(wait_s)

        started_at = utc_now()
        start = time.monotonic()
        record: dict[str, Any] = {
            "seq": len(self.requests) + 1,
            "item": item_id,
            "service": service,
            "purpose": purpose,
            "query_mode": query_mode,
            "method": "GET",
            "url": url,
            "started_at": started_at,
            "wait_before_s": round(wait_s, 3),
            "status": None,
            "final_url": None,
            "content_type": None,
            "content_length": None,
            "bytes": None,
            "sha256": None,
            "filename": None,
            "elapsed_s": None,
            "error": None,
            "body_preview": None,
        }
        data: bytes | None = None
        try:
            response = self.session.get(
                url,
                timeout=TIMEOUT_SECONDS,
                allow_redirects=True,
                stream=False,
            )
            data = response.content
            record.update(
                {
                    "status": response.status_code,
                    "final_url": response.url,
                    "content_type": response.headers.get("Content-Type"),
                    "content_length": response.headers.get("Content-Length"),
                    "bytes": len(data),
                    "sha256": sha256_bytes(data),
                    "filename": response_filename(response),
                }
            )
            if response.status_code != 200:
                preview = data[:400].decode("utf-8", errors="replace")
                record["body_preview"] = preview
        except requests.RequestException as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            record["elapsed_s"] = round(time.monotonic() - start, 3)
            self.last_end = time.monotonic()
            self.count += 1
            self.requests.append(record)
        return record, data


def response_filename(response: requests.Response) -> str | None:
    disposition = response.headers.get("Content-Disposition", "")
    match = re.search(r'filename\*?=(?:UTF-8\'\')?"?([^";]+)"?', disposition, re.I)
    if match:
        return Path(match.group(1)).name
    name = Path(response.url.split("?", 1)[0]).name
    return name or None


def fetch_json_metadata(
    fetcher: Fetcher,
    item_id: str,
    service: str,
    url: str,
    purpose: str,
    query_mode: str,
    meta_key: str,
) -> Any:
    path = get_path(meta_key)
    if fetcher.offline:
        return load_json(path)
    record, data = fetcher.get(item_id, service, url, purpose, query_mode)
    if record["status"] == 200 and data is not None:
        try:
            obj = json.loads(data)
        except json.JSONDecodeError as exc:
            record["error"] = f"JSONDecodeError: {exc}"
            return None
        write_json(path, obj)
        return obj
    return None


def fetch_arxiv_abs(
    fetcher: Fetcher,
    item_id: str,
    url: str,
    meta_key: str,
) -> dict[str, Any] | None:
    path = get_path(meta_key)
    if fetcher.offline:
        return load_json(path)
    record, data = fetcher.get(item_id, "arXiv", url, "arxiv_abs", "arxiv_abs_page")
    if record["status"] != 200 or data is None:
        return None
    html = data.decode("utf-8", errors="replace")
    obj = parse_arxiv_abs(html)
    write_json(path, obj)
    return obj


def parse_arxiv_abs(html: str) -> dict[str, Any]:
    title_match = re.search(
        r'<meta\s+name="citation_title"\s+content="([^"]+)"',
        html,
        re.I,
    )
    authors = re.findall(r'<meta\s+name="citation_author"\s+content="([^"]+)"', html, re.I)
    date_match = re.search(
        r'<meta\s+name="citation_date"\s+content="([^"]+)"',
        html,
        re.I,
    )
    arxiv_id_match = re.search(
        r'<meta\s+name="citation_arxiv_id"\s+content="([^"]+)"',
        html,
        re.I,
    )
    versions = sorted({int(v) for v in re.findall(r"\[v(\d+)\]", html)})
    comments_match = re.search(
        r'<td[^>]*class="tablecell comments[^"]*"[^>]*>(.*?)</td>',
        html,
        re.S | re.I,
    )
    comments = None
    if comments_match:
        comments = re.sub(r"<[^>]+>", " ", comments_match.group(1))
        comments = re.sub(r"\s+", " ", comments).strip()
    return {
        "url": "https://arxiv.org/abs/" + (arxiv_id_match.group(1) if arxiv_id_match else ""),
        "title": title_match.group(1).strip() if title_match else None,
        "authors": authors,
        "date": date_match.group(1) if date_match else None,
        "arxiv_id": arxiv_id_match.group(1) if arxiv_id_match else None,
        "versions": [f"v{v}" for v in versions],
        "latest_version": f"v{max(versions)}" if versions else None,
        "comments": comments,
    }


def get_arxiv_latest_version(abs_meta: dict[str, Any] | None, pdf_first_page: str | None) -> str | None:
    if abs_meta and abs_meta.get("latest_version"):
        return abs_meta["latest_version"]
    if pdf_first_page:
        match = re.search(r"arXiv:[A-Za-z0-9./-]+?v(\d+)\b", pdf_first_page)
        if match:
            return "v" + match.group(1)
    return None


def extract_openreview_id(*objects: Any) -> str | None:
    for obj in objects:
        if not obj:
            continue
        blob = json.dumps(obj, ensure_ascii=False)
        matches = re.findall(
            r"https?://openreview\.net/(?:forum|pdf)\?id=([A-Za-z0-9_-]+)",
            blob,
        )
        if matches:
            return matches[0]
    return None


def openreview_search(
    fetcher: Fetcher,
    item_id: str,
    expected_title: str,
) -> tuple[str | None, str | None, Any]:
    url = (
        "https://api2.openreview.net/notes/search?"
        "term=How%20do%20language%20models%20bind%20entities%20in%20context"
        "&content=all&source=forum&limit=10"
    )
    data = fetch_json_metadata(
        fetcher,
        item_id,
        "OpenReview",
        url,
        "openreview_search",
        "title_search",
        META_FILES[(item_id, "openreview_search")],
    )
    if not data:
        return None, None, data
    notes = data.get("notes", data.get("results", []))
    if not isinstance(notes, list):
        return None, None, data
    target = normalize_title(expected_title)
    for note in notes:
        content = note.get("content", {})
        raw_title = content.get("title") if isinstance(content, dict) else None
        if isinstance(raw_title, dict):
            raw_title = raw_title.get("value")
        if not raw_title or normalize_title(str(raw_title)) != target:
            continue
        forum = note.get("forum") or note.get("id")
        venue = content.get("venue") if isinstance(content, dict) else None
        if isinstance(venue, dict):
            venue = venue.get("value")
        return forum, str(venue) if venue else None, data
    return None, None, data


def download_pdf(
    fetcher: Fetcher,
    item_id: str,
    service: str,
    url: str,
    filename: str,
) -> dict[str, Any] | None:
    record, data = fetcher.get(item_id, service, url, "pdf", "pdf_download")
    if record["status"] != 200 or not data or not data.startswith(b"%PDF-"):
        record["pdf_valid"] = False
        return None
    record["pdf_valid"] = True
    record["saved_as"] = filename
    path = ROOT / filename
    path.write_bytes(data)
    return {
        "url": url,
        "final_url": record["final_url"],
        "filename": filename,
        "original_filename": record["filename"] or Path(url.split("?", 1)[0]).name,
        "sha256": sha256_bytes(data),
        "bytes": len(data),
    }


def pdf_first_text(path: Path) -> tuple[str, str | None]:
    with fitz.open(path) as doc:
        if doc.page_count == 0:
            return "", None
        text = normalize_text(doc[0].get_text("text"))
        meta = doc.metadata or {}
        return text, meta.get("title")


def page_texts(path: Path) -> list[str]:
    with fitz.open(path) as doc:
        return [normalize_text(page.get_text("text")) for page in doc]


def split_sentences(text: str) -> list[str]:
    protected = re.sub(
        r"\b(e\.g|i\.e|cf|et al|vs|Fig|Eq|Sec|No)\.\s",
        lambda match: match.group(0).replace(".", "<DOT>"),
        text,
        flags=re.I,
    )
    chunks = re.split(r'(?<=[.!?])\s+(?=[A-Z0-9"“(\'[])', protected)
    return [chunk.replace("<DOT>", ".").strip() for chunk in chunks if chunk.strip()]


def detect_printed_page(
    text: str,
    pdf_page: int,
    formal_first_page: int | None,
) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    edge_lines = lines[:3] + lines[-4:]
    for line in reversed(edge_lines):
        match = re.fullmatch(r"(?:Page\s+)?(\d{1,4})", line, re.I)
        if match:
            return match.group(1)
    if formal_first_page is not None:
        return str(formal_first_page + pdf_page - 1)
    return str(pdf_page)


def candidate_sentences(
    texts: list[str],
    term: str,
    pattern: str,
    formal_first_page: int | None = None,
) -> list[dict[str, Any]]:
    regex = re.compile(pattern, re.I)
    found: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, text in enumerate(texts):
        for sentence in split_sentences(text):
            if not regex.search(sentence):
                continue
            count = word_count(sentence)
            if count > MAX_QUOTE_WORDS or count == 0:
                continue
            if sentence in seen:
                continue
            seen.add(sentence)
            found.append(
                {
                    "pdf_page": index + 1,
                    "page": detect_printed_page(text, index + 1, formal_first_page),
                    "quote": sentence,
                    "word_count": count,
                }
            )
    return found


def first_page_number(metadata: dict[str, Any]) -> int | None:
    value = metadata.get("first_page")
    if value is None:
        return None
    try:
        return int(str(value))
    except (TypeError, ValueError):
        return None


def openalex_record(obj: Any) -> dict[str, Any] | None:
    if not isinstance(obj, dict):
        return None
    authors = [
        authorship.get("author", {}).get("display_name")
        for authorship in obj.get("authorships", [])
        if authorship.get("author", {}).get("display_name")
    ]
    biblio = obj.get("biblio") or {}
    source = (obj.get("primary_location") or {}).get("source") or {}
    return {
        "title": obj.get("title"),
        "authors": authors,
        "year": obj.get("publication_year"),
        "doi": obj.get("doi"),
        "venue": source.get("display_name"),
        "landing_url": (obj.get("primary_location") or {}).get("landing_page_url"),
        "pdf_url": (obj.get("best_oa_location") or {}).get("pdf_url"),
        "first_page": biblio.get("first_page"),
        "last_page": biblio.get("last_page"),
        "volume": biblio.get("volume"),
        "issue": biblio.get("issue"),
        "article_number": biblio.get("article_number"),
        "type": obj.get("type"),
    }


def crossref_records(obj: Any) -> list[dict[str, Any]]:
    if not isinstance(obj, dict):
        return []
    message = obj.get("message")
    if not isinstance(message, dict):
        return []
    items = message.get("items")
    if not isinstance(items, list):
        items = [message]
    records = []
    for item in items:
        titles = item.get("title") or []
        title = titles[0] if titles else None
        authors = []
        for author in item.get("author", []):
            given = author.get("given", "")
            family = author.get("family", "")
            name = (given + " " + family).strip() or author.get("name")
            if name:
                authors.append(name)
        published = item.get("published-print") or item.get("published-online") or item.get("published") or {}
        parts = (published.get("date-parts") or [[None]])[0]
        year = parts[0] if parts else None
        records.append(
            {
                "title": title,
                "authors": authors,
                "year": year,
                "doi": item.get("DOI"),
                "venue": (item.get("container-title") or [None])[0],
                "page": item.get("page"),
                "article_number": item.get("article-number"),
                "volume": item.get("volume"),
                "issue": item.get("issue"),
                "landing_url": item.get("URL"),
                "type": item.get("type"),
            }
        )
    return records


def s2_record(obj: Any) -> dict[str, Any] | None:
    if not isinstance(obj, dict):
        return None
    return {
        "title": obj.get("title"),
        "authors": [author.get("name") for author in obj.get("authors", []) if author.get("name")],
        "year": obj.get("year"),
        "doi": (obj.get("externalIds") or {}).get("DOI"),
        "arxiv": (obj.get("externalIds") or {}).get("ArXiv"),
        "venue": obj.get("venue"),
        "landing_url": obj.get("url"),
        "pdf_url": (obj.get("openAccessPdf") or {}).get("url"),
        "publication_date": obj.get("publicationDate"),
        "journal_pages": (obj.get("journal") or {}).get("pages"),
        "publication_types": obj.get("publicationTypes"),
    }


def pick_crossref(obj: Any, expected_title: str) -> dict[str, Any] | None:
    records = crossref_records(obj)
    target = normalize_title(expected_title)
    for record in records:
        if record.get("title") and normalize_title(record["title"]) == target:
            return record
    return None


def clean_doi(value: str | None) -> str | None:
    if not value:
        return None
    return re.sub(r"^https?://(?:dx\.)?doi\.org/", "", value, flags=re.I)


def build_metadata(fetcher: Fetcher) -> dict[str, dict[str, Any]]:
    results: dict[str, dict[str, Any]] = {}
    for item_id, paper in PAPERS.items():
        oa_obj = fetch_json_metadata(
            fetcher,
            item_id,
            "OpenAlex",
            paper["openalex_url"],
            "openalex_work",
            paper["openalex_mode"],
            META_FILES[(item_id, "openalex")],
        )
        cr_obj = fetch_json_metadata(
            fetcher,
            item_id,
            "Crossref",
            paper["crossref_url"],
            "crossref_work",
            paper["crossref_mode"],
            META_FILES[(item_id, "crossref")],
        )
        s2_obj = fetch_json_metadata(
            fetcher,
            item_id,
            "Semantic Scholar",
            paper["s2_url"],
            "semanticscholar_paper",
            paper["s2_mode"],
            META_FILES[(item_id, "s2")],
        )
        abs_obj = None
        if paper.get("arxiv_abs_url"):
            abs_obj = fetch_arxiv_abs(
                fetcher,
                item_id,
                paper["arxiv_abs_url"],
                META_FILES[(item_id, "arxiv_abs")],
            )
        results[item_id] = {
            "openalex_obj": oa_obj,
            "crossref_obj": cr_obj,
            "s2_obj": s2_obj,
            "abs_obj": abs_obj,
            "openalex": openalex_record(oa_obj),
            "crossref": pick_crossref(cr_obj, paper["title_hint"]),
            "crossref_candidates": crossref_records(cr_obj),
            "s2": s2_record(s2_obj),
        }
    return results


def resolve_identity(
    item_id: str,
    meta: dict[str, Any],
    pdf_first: str,
    pdf_title: str | None,
) -> dict[str, Any]:
    paper = PAPERS[item_id]
    oa = meta.get("openalex") or {}
    cr = meta.get("crossref") or {}
    s2 = meta.get("s2") or {}
    abs_meta = meta.get("abs_obj") or {}
    title = oa.get("title") or cr.get("title") or s2.get("title") or abs_meta.get("title") or paper["final_title"]
    authors = oa.get("authors") or cr.get("authors") or s2.get("authors") or abs_meta.get("authors") or paper["final_authors"]
    year = oa.get("year") or cr.get("year") or s2.get("year") or paper["final_year"]
    pages = cr.get("page") or paper["final_pages"]
    if not pages and oa.get("first_page") and oa.get("last_page"):
        pages = f"{oa['first_page']}-{oa['last_page']}"
    doi = (
        clean_doi(oa.get("doi"))
        or clean_doi(cr.get("doi"))
        or clean_doi(s2.get("doi"))
        or paper["final_doi"]
    )
    venue = cr.get("venue") or oa.get("venue") or s2.get("venue")
    return {
        "title": title,
        "authors": list(authors),
        "year": year,
        "venue": venue,
        "pages": pages,
        "doi": doi,
        "pdf_title": pdf_title,
        "pdf_first_text": pdf_first,
    }


def version_note(
    item_id: str,
    meta: dict[str, Any],
    pdf_first: str,
    official_openreview: bool,
    openreview_venue: str | None,
) -> str:
    paper = PAPERS[item_id]
    if item_id == "propp_2002":
        latest = get_arxiv_latest_version(meta.get("abs_obj"), pdf_first)
        return f"arXiv:{paper['arxiv_id']}{latest}" if latest else f"arXiv:{paper['arxiv_id']}"
    if item_id == "hewitt_2019":
        note = "ACL Anthology D19-1275, pp. 2733-2743"
        s2 = meta.get("s2") or {}
        if s2.get("arxiv"):
            note += f"; arXiv:{s2['arxiv']}"
        return note
    latest = get_arxiv_latest_version(meta.get("abs_obj"), pdf_first)
    arxiv_note = f"arXiv:{paper['arxiv_id']}{latest}" if latest else f"arXiv:{paper['arxiv_id']}"
    if official_openreview:
        venue = openreview_venue or "OpenReview"
        return f"{venue} OpenReview version; {arxiv_note}"
    return arxiv_note


def load_prior() -> dict[str, Any] | None:
    return load_json(REFS_PATH)


def prior_pdf_choice(
    prior: dict[str, Any] | None,
    item_id: str,
) -> dict[str, Any] | None:
    if not prior:
        return None
    for item in prior.get("items", []):
        if item.get("id") == item_id and item.get("pdf", {}).get("saved_filename"):
            return item["pdf"]
    return None


def build_refs(offline: bool) -> dict[str, Any]:
    prior = load_prior() if offline else None
    if offline and not prior:
        raise RuntimeError("offline mode requires an existing refs.json")
    fetcher = Fetcher(
        offline=offline,
        prior_requests=(prior or {}).get("requests") if offline else None,
    )
    META_DIR.mkdir(parents=True, exist_ok=True)

    metadata = build_metadata(fetcher)

    if offline:
        pdfs: dict[str, dict[str, Any] | None] = {}
        for item_id in PAPERS:
            choice = prior_pdf_choice(prior, item_id)
            if not choice:
                pdfs[item_id] = None
                continue
            path = ROOT / choice["saved_filename"]
            if not path.exists():
                pdfs[item_id] = None
                continue
            pdfs[item_id] = {
                "url": choice.get("pdf_url"),
                "final_url": choice.get("final_url"),
                "filename": choice["saved_filename"],
                "original_filename": choice.get("original_filename"),
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
            }
        openreview_id = (prior.get("item_version_info") or {}).get("feng_2024_openreview_id")
        openreview_venue = (prior.get("item_version_info") or {}).get("feng_2024_openreview_venue")
    else:
        pdfs = {}
        openreview_id = extract_openreview_id(
            metadata["feng_2024"]["openalex_obj"],
            metadata["feng_2024"]["s2_obj"],
            metadata["feng_2024"]["crossref_obj"],
        )
        openreview_venue = None
        if openreview_id is None:
            openreview_id, openreview_venue, _ = openreview_search(
                fetcher,
                "feng_2024",
                PAPERS["feng_2024"]["title_hint"],
            )
        else:
            oa_obj = metadata["feng_2024"].get("openalex_obj") or {}
            openreview_venue = (
                ((oa_obj.get("primary_location") or {}).get("source") or {}).get("display_name")
            )

        pdfs["propp_2002"] = download_pdf(
            fetcher,
            "propp_2002",
            "arXiv",
            PAPERS["propp_2002"]["arxiv_pdf_url"],
            PAPERS["propp_2002"]["saved_pdf"],
        )
        pdfs["hewitt_2019"] = download_pdf(
            fetcher,
            "hewitt_2019",
            "ACL Anthology",
            PAPERS["hewitt_2019"]["formal_pdf_url"],
            PAPERS["hewitt_2019"]["saved_pdf"],
        )
        if pdfs["hewitt_2019"] is None:
            s2 = metadata["hewitt_2019"].get("s2") or {}
            if s2.get("arxiv"):
                fallback_name = "hewitt_liang_2019_probes_control_tasks_arxiv.pdf"
                pdfs["hewitt_2019"] = download_pdf(
                    fetcher,
                    "hewitt_2019",
                    "arXiv",
                    f"https://arxiv.org/pdf/{s2['arxiv']}",
                    fallback_name,
                )

        feng_pdf = None
        if openreview_id:
            feng_pdf = download_pdf(
                fetcher,
                "feng_2024",
                "OpenReview",
                f"https://openreview.net/pdf?id={openreview_id}",
                PAPERS["feng_2024"]["saved_pdf"],
            )
        if feng_pdf is None:
            feng_pdf = download_pdf(
                fetcher,
                "feng_2024",
                "arXiv",
                PAPERS["feng_2024"]["arxiv_pdf_url"],
                PAPERS["feng_2024"]["saved_pdf"],
            )
        pdfs["feng_2024"] = feng_pdf

    items: list[dict[str, Any]] = []
    all_candidates: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for item_id, paper in PAPERS.items():
        pdf = pdfs.get(item_id)
        meta = metadata[item_id]
        abs_meta = meta.get("abs_obj") or {}
        if pdf:
            pdf_path = ROOT / pdf["filename"]
            texts = page_texts(pdf_path)
            first_text, pdf_title = pdf_first_text(pdf_path)
        else:
            pdf_path = None
            texts = []
            first_text = ""
            pdf_title = None
        identity = resolve_identity(item_id, meta, first_text, pdf_title)
        formal_first_page = None
        if identity.get("pages"):
            match = re.match(r"(\d{1,4})", str(identity["pages"]))
            if match:
                formal_first_page = int(match.group(1))
        official_openreview = bool(
            item_id == "feng_2024"
            and openreview_id
            and pdf
            and pdf.get("url")
            and "openreview.net" in str(pdf.get("url"))
        )
        item: dict[str, Any] = {
            "id": item_id,
            "title": identity["title"],
            "authors": identity["authors"],
            "year": identity["year"],
            "venue": identity["venue"],
            "url": (
                f"https://openreview.net/forum?id={openreview_id}"
                if official_openreview
                else paper["landing_url"]
            ),
            "doi": identity["doi"],
            "pages": identity["pages"],
            "original_filename": pdf.get("original_filename") if pdf else None,
            "pdf": {
                "url": pdf.get("url") if pdf else None,
                "final_url": pdf.get("final_url") if pdf else None,
                "saved_filename": pdf.get("filename") if pdf else None,
                "original_filename": pdf.get("original_filename") if pdf else None,
                "sha256": pdf.get("sha256") if pdf else None,
                "bytes": pdf.get("bytes") if pdf else None,
                "page_count": len(texts) if pdf else None,
            },
            "version_note": version_note(
                item_id,
                meta,
                first_text,
                official_openreview,
                openreview_venue,
            ),
            "metadata": {
                "openalex": meta.get("openalex"),
                "crossref": meta.get("crossref"),
                "semantic_scholar": meta.get("s2"),
                "arxiv_abs": abs_meta or None,
            },
            "concepts": [],
        }
        all_candidates[item_id] = {}
        for term, pattern in TERMS[item_id]:
            candidates = candidate_sentences(texts, term, pattern, formal_first_page)
            all_candidates[item_id][term] = candidates
            selection = SELECTIONS[item_id].get(term)
            concept: dict[str, Any] = {
                "term": term,
                "status": "missing",
                "pdf_page": None,
                "page": None,
                "quote": None,
                "word_count": None,
                "candidate_count": len(candidates),
            }
            if selection and selection.get("quote") and selection.get("pdf_page"):
                selected_page = int(selection["pdf_page"])
                selected_quote = selection["quote"]
                if 1 <= selected_page <= len(texts):
                    page_text = texts[selected_page - 1]
                    if selected_quote in page_text and word_count(selected_quote) <= MAX_QUOTE_WORDS:
                        concept.update(
                            {
                                "status": "found",
                                "pdf_page": selected_page,
                                "page": detect_printed_page(
                                    page_text,
                                    selected_page,
                                    formal_first_page,
                                ),
                                "quote": selected_quote,
                                "word_count": word_count(selected_quote),
                            }
                        )
                    else:
                        concept["status"] = "missing"
                        concept["error"] = "selected quote not found verbatim on selected page or exceeds word limit"
            elif candidates:
                concept["status"] = "unselected"
            item["concepts"].append(concept)
        items.append(item)

    result: dict[str, Any] = {
        "schema": "refs/1",
        "generated_at_utc": utc_now(),
        "request_policy": {
            "single_thread": True,
            "max_requests": MAX_REQUESTS,
            "timeout_seconds": TIMEOUT_SECONDS,
            "min_interval_seconds": MIN_INTERVAL_SECONDS,
            "max_quote_words": MAX_QUOTE_WORDS,
            "ask_services_once_per_item": ["OpenAlex", "Crossref", "Semantic Scholar"],
        },
        "requests_total": len(fetcher.requests),
        "requests": fetcher.requests,
        "item_version_info": {
            "feng_2024_openreview_id": openreview_id,
            "feng_2024_openreview_venue": openreview_venue,
        },
        "items": items,
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--candidates", action="store_true")
    args = parser.parse_args()
    result = build_refs(offline=args.offline)
    write_json(REFS_PATH, result)
    if args.candidates:
        all_candidates: dict[str, dict[str, list[dict[str, Any]]]] = {}
        for item in result["items"]:
            item_id = item["id"]
            pdf = item.get("pdf") or {}
            filename = pdf.get("saved_filename")
            if not filename or not (ROOT / filename).exists():
                all_candidates[item_id] = {
                    term: [] for term, _ in TERMS[item_id]
                }
                continue
            texts = page_texts(ROOT / filename)
            formal_first_page = None
            if item.get("pages"):
                match = re.match(r"(\d{1,4})", str(item["pages"]))
                if match:
                    formal_first_page = int(match.group(1))
            all_candidates[item_id] = {
                term: candidate_sentences(
                    texts,
                    term,
                    pattern,
                    formal_first_page,
                )
                for term, pattern in TERMS[item_id]
            }
        write_json(ROOT / "_candidates.json", all_candidates)


if __name__ == "__main__":
    main()
