import hashlib
import json
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone


OUTPUT_FILE = "refs.json"
ALLOWED_HOSTS = {
    "api.crossref.org",
    "api.openalex.org",
    "api.semanticscholar.org",
}
REQUEST_TIMEOUT_SECONDS = 10
MAX_RESPONSE_BYTES = 2 * 1024 * 1024
MIN_INTERVAL_SECONDS = 1.1
MAX_REQUESTS = 24
S2_FIELDS = "title,year,authors,externalIds,abstract,openAccessPdf,url"
USER_AGENT = "refs-metadata-fetcher/1.0 (Python standard library urllib)"

PAPERS = [
    {
        "paper_id": 1,
        "title": "Consistent Query Answers in Inconsistent Databases",
        "authors": ["Arenas", "Bertossi", "Chomicki"],
        "year": 1999,
        "doi": None,
    },
    {
        "paper_id": 2,
        "title": "Why and Where: A Characterization of Data Provenance",
        "authors": ["Buneman", "Khanna", "Tan"],
        "year": 2001,
        "doi": None,
    },
    {
        "paper_id": 3,
        "title": "Provenance Semirings",
        "authors": ["Green", "Karvounarakis", "Tannen"],
        "year": 2007,
        "doi": None,
    },
    {
        "paper_id": 4,
        "title": "Beyond Accuracy: Behavioral Testing of NLP Models with CheckList",
        "authors": [],
        "year": None,
        "doi": "10.18653/v1/2020.acl-main.442",
    },
    {
        "paper_id": 5,
        "title": "An Introduction to Regression Discontinuity Designs: Foundations",
        "authors": [],
        "year": None,
        "doi": "10.1017/9781108684606",
    },
    {
        "paper_id": 6,
        "title": "Punishment and Deterrence: Evidence from Drunk Driving",
        "authors": [],
        "year": None,
        "doi": "10.1257/aer.20130189",
    },
    {
        "paper_id": 7,
        "title": "Seasonal Adjustment of Economic Time Series and Multiple Regression Analysis",
        "authors": ["Lovell"],
        "year": 1963,
        "doi": None,
    },
    {
        "paper_id": 8,
        "title": "Inference-Time Intervention: Eliciting Truthful Answers from a Language Model",
        "authors": ["Li"],
        "year": 2023,
        "doi": None,
    },
]

SOURCES = ["crossref", "openalex", "semantic_scholar"]


def utc_now():
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


def is_allowed_url(url):
    try:
        parts = urllib.parse.urlsplit(url)
    except Exception:
        return False
    if parts.scheme != "https":
        return False
    if parts.username is not None or parts.password is not None:
        return False
    if parts.hostname not in ALLOWED_HOSTS:
        return False
    if parts.port not in (None, 443):
        return False
    return True


class RestrictedRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not is_allowed_url(newurl):
            raise urllib.error.HTTPError(
                newurl,
                code,
                "redirect blocked to disallowed URL",
                headers,
                fp,
            )
        return super().redirect_request(req, fp, code, msg, headers, newurl)


OPENER = urllib.request.build_opener(
    urllib.request.ProxyHandler({}),
    RestrictedRedirectHandler(),
)


def text_value(value):
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, list):
        parts = [text_value(item) for item in value]
        return " ".join(part for part in parts if part)
    if isinstance(value, dict):
        for key in ("display_name", "name", "title", "value"):
            if key in value:
                return text_value(value[key])
        return ""
    return str(value)


def first_text(value):
    if isinstance(value, list):
        for item in value:
            item_text = text_value(item)
            if item_text:
                return item_text
        return ""
    return text_value(value)


def publication_block(venue="", year="", volume="", issue="", pages="", publisher="", work_type=""):
    return {
        "venue": text_value(venue),
        "year": year if year is not None and year != "" else "",
        "volume": text_value(volume),
        "issue": text_value(issue),
        "pages": text_value(pages),
        "publisher": text_value(publisher),
        "type": text_value(work_type),
    }


def rebuild_abstract(inverted_index):
    if not isinstance(inverted_index, dict) or not inverted_index:
        return ""
    positioned_words = []
    for word, positions in inverted_index.items():
        if not isinstance(positions, list):
            continue
        for position in positions:
            if isinstance(position, int) and not isinstance(position, bool):
                positioned_words.append((position, str(word)))
    positioned_words.sort(key=lambda pair: pair[0])
    return " ".join(word for _, word in positioned_words)


def crossref_year(message):
    for key in (
        "issued",
        "published-print",
        "published-online",
        "published",
        "created",
    ):
        date_value = message.get(key)
        if not isinstance(date_value, dict):
            continue
        date_parts = date_value.get("date-parts")
        if (
            isinstance(date_parts, list)
            and date_parts
            and isinstance(date_parts[0], list)
            and date_parts[0]
            and date_parts[0][0] is not None
        ):
            return date_parts[0][0]
    return ""


def extract_crossref(message):
    authors = []
    for author in message.get("author") or []:
        if isinstance(author, str):
            if author:
                authors.append(author)
            continue
        if not isinstance(author, dict):
            continue
        literal_name = text_value(author.get("name"))
        if literal_name:
            authors.append(literal_name)
            continue
        given = text_value(author.get("given"))
        family = text_value(author.get("family"))
        if given and family:
            authors.append(f"{given} {family}")
        elif family:
            authors.append(family)
        elif given:
            authors.append(given)

    licenses = message.get("license") or []
    open_access_url = ""
    if isinstance(licenses, list):
        for license_record in licenses:
            if isinstance(license_record, dict):
                candidate_url = text_value(license_record.get("URL"))
                if candidate_url:
                    open_access_url = candidate_url
                    break

    resource = message.get("resource")
    primary_resource = resource.get("primary") if isinstance(resource, dict) else None
    public_url = ""
    if isinstance(primary_resource, dict):
        public_url = text_value(primary_resource.get("URL"))
    if not public_url:
        public_url = text_value(message.get("URL"))

    return {
        "title": first_text(message.get("title")),
        "authors": authors,
        "publication": publication_block(
            venue=first_text(
                message.get("container-title")
                or message.get("short-container-title")
            ),
            year=crossref_year(message),
            volume=message.get("volume"),
            issue=message.get("issue"),
            pages=message.get("page"),
            publisher=message.get("publisher"),
            work_type=message.get("type"),
        ),
        "doi": text_value(message.get("DOI")),
        "abstract": text_value(message.get("abstract")),
        "abstract_inverted_index": None,
        "open_access_url": open_access_url,
        "public_url": public_url,
    }


def openalex_year(work):
    year = work.get("publication_year")
    if year is not None and year != "":
        return year
    date_value = text_value(work.get("publication_date"))
    if len(date_value) >= 4 and date_value[:4].isdigit():
        return int(date_value[:4])
    return ""


def strip_doi_prefix(doi_value):
    value = text_value(doi_value)
    for prefix in ("https://doi.org/", "http://doi.org/", "http://dx.doi.org/"):
        if value.lower().startswith(prefix):
            return value[len(prefix):]
    return value


def extract_openalex(work):
    authors = []
    for authorship in work.get("authorships") or []:
        if not isinstance(authorship, dict):
            continue
        author = authorship.get("author")
        name = ""
        if isinstance(author, dict):
            name = text_value(author.get("display_name"))
        if not name:
            name = text_value(authorship.get("raw_author_name"))
        if name:
            authors.append(name)

    primary_location = work.get("primary_location")
    if not isinstance(primary_location, dict):
        primary_location = {}
    source = primary_location.get("source")
    if not isinstance(source, dict):
        source = {}
    biblio = work.get("biblio")
    if not isinstance(biblio, dict):
        biblio = {}

    first_page = text_value(biblio.get("first_page"))
    last_page = text_value(biblio.get("last_page"))
    if first_page and last_page and first_page != last_page:
        pages = f"{first_page}-{last_page}"
    else:
        pages = first_page or last_page

    open_access = work.get("open_access")
    if not isinstance(open_access, dict):
        open_access = {}
    open_access_url = text_value(open_access.get("oa_url"))
    if not open_access_url:
        best_oa_location = work.get("best_oa_location")
        if isinstance(best_oa_location, dict):
            open_access_url = text_value(best_oa_location.get("pdf_url")) or text_value(
                best_oa_location.get("landing_page_url")
            )

    public_url = text_value(primary_location.get("landing_page_url"))
    if not public_url:
        public_url = text_value(work.get("doi")) or text_value(work.get("id"))

    inverted_index = work.get("abstract_inverted_index")
    if not isinstance(inverted_index, dict):
        inverted_index = None

    return {
        "title": text_value(work.get("title")) or text_value(work.get("display_name")),
        "authors": authors,
        "publication": publication_block(
            venue=source.get("display_name"),
            year=openalex_year(work),
            volume=biblio.get("volume"),
            issue=biblio.get("issue"),
            pages=pages,
            publisher=source.get("host_organization_name"),
            work_type=work.get("type"),
        ),
        "doi": strip_doi_prefix(work.get("doi")),
        "abstract": rebuild_abstract(inverted_index),
        "abstract_inverted_index": inverted_index,
        "open_access_url": open_access_url,
        "public_url": public_url,
    }


def extract_semantic_scholar(paper):
    authors = []
    for author in paper.get("authors") or []:
        if isinstance(author, dict):
            name = text_value(author.get("name"))
            if name:
                authors.append(name)
    external_ids = paper.get("externalIds")
    if not isinstance(external_ids, dict):
        external_ids = {}
    open_access_pdf = paper.get("openAccessPdf")
    if not isinstance(open_access_pdf, dict):
        open_access_pdf = {}

    return {
        "title": text_value(paper.get("title")),
        "authors": authors,
        "publication": publication_block(
            year=paper.get("year") if paper.get("year") is not None else ""
        ),
        "doi": text_value(external_ids.get("DOI")),
        "abstract": text_value(paper.get("abstract")),
        "abstract_inverted_index": None,
        "open_access_url": text_value(open_access_pdf.get("url")),
        "public_url": text_value(paper.get("url")),
    }


def bibliographic_query(paper):
    parts = [paper["title"]]
    if paper["authors"]:
        parts.append(" ".join(paper["authors"]))
    if paper["year"]:
        parts.append(str(paper["year"]))
    return " ".join(parts)


def quote_doi_path(doi):
    return urllib.parse.quote(doi, safe="/")


def build_url(source, paper):
    doi = paper["doi"]
    if source == "crossref":
        if doi:
            return (
                "https://api.crossref.org/works/" + quote_doi_path(doi),
                "doi",
            )
        query = urllib.parse.urlencode(
            {
                "query.bibliographic": bibliographic_query(paper),
                "rows": 3,
            }
        )
        return "https://api.crossref.org/works?" + query, "search"

    if source == "openalex":
        if doi:
            return (
                "https://api.openalex.org/works/https://doi.org/"
                + quote_doi_path(doi),
                "doi",
            )
        query = urllib.parse.urlencode(
            {
                "search": bibliographic_query(paper),
                "per_page": 3,
            }
        )
        return "https://api.openalex.org/works?" + query, "search"

    if source == "semantic_scholar":
        fields = urllib.parse.quote(S2_FIELDS, safe=",")
        if doi:
            return (
                "https://api.semanticscholar.org/graph/v1/paper/DOI:"
                + quote_doi_path(doi)
                + "?fields="
                + fields,
                "doi",
            )
        query = urllib.parse.quote(paper["title"], safe="")
        return (
            "https://api.semanticscholar.org/graph/v1/paper/search"
            + "?query="
            + query
            + "&limit=3&fields="
            + fields,
            "search",
        )

    raise ValueError(f"unknown source: {source}")


def extract_candidates(source, lookup, payload):
    if source == "crossref":
        if lookup == "doi":
            message = payload.get("message")
            if not isinstance(message, dict):
                raise ValueError("Crossref response has no message object")
            return [extract_crossref(message)]
        message = payload.get("message")
        if not isinstance(message, dict):
            raise ValueError("Crossref response has no message object")
        items = message.get("items")
        if not isinstance(items, list):
            raise ValueError("Crossref response has no message.items list")
        return [extract_crossref(item) for item in items[:3] if isinstance(item, dict)]

    if source == "openalex":
        if lookup == "doi":
            if not isinstance(payload, dict):
                raise ValueError("OpenAlex response is not an object")
            return [extract_openalex(payload)]
        results = payload.get("results")
        if not isinstance(results, list):
            raise ValueError("OpenAlex response has no results list")
        return [extract_openalex(item) for item in results[:3] if isinstance(item, dict)]

    if source == "semantic_scholar":
        if lookup == "doi":
            if not isinstance(payload, dict):
                raise ValueError("Semantic Scholar response is not an object")
            return [extract_semantic_scholar(payload)]
        data = payload.get("data")
        if not isinstance(data, list):
            raise ValueError("Semantic Scholar response has no data list")
        return [
            extract_semantic_scholar(item)
            for item in data[:3]
            if isinstance(item, dict)
        ]

    raise ValueError(f"unknown source: {source}")


def fetch(source, paper):
    requested_at = utc_now()
    requested_url = ""
    actual_url = ""
    http_status = None
    error = None
    response_sha256 = None
    body = None
    lookup = ""
    candidates = []
    response = None

    try:
        requested_url, lookup = build_url(source, paper)
        actual_url = requested_url
        if not is_allowed_url(requested_url):
            raise ValueError("request URL is not an allowed public API URL")

        request = urllib.request.Request(
            requested_url,
            headers={
                "User-Agent": USER_AGENT,
                "Accept": "application/json",
            },
        )
        try:
            response = OPENER.open(request, timeout=REQUEST_TIMEOUT_SECONDS)
            http_status = getattr(response, "status", None)
            if http_status is None:
                http_status = getattr(response, "code", None)
            actual_url = response.geturl()
            content_length = response.headers.get("Content-Length")
            too_large = False
            if content_length:
                try:
                    too_large = int(content_length) > MAX_RESPONSE_BYTES
                except (TypeError, ValueError):
                    too_large = False
            if too_large:
                error = "response exceeds 2 MiB limit"
            else:
                body = response.read(MAX_RESPONSE_BYTES + 1)
        except urllib.error.HTTPError as exc:
            http_status = exc.code
            actual_url = exc.geturl() or requested_url
            error = f"HTTP {exc.code} {exc.reason}"
            try:
                exc.close()
            except Exception:
                pass
        except (urllib.error.URLError, socket.timeout, TimeoutError, OSError) as exc:
            error = f"{type(exc).__name__}: {exc}"
        finally:
            if response is not None:
                try:
                    response.close()
                except Exception:
                    pass

        if error is None and body is not None:
            if len(body) > MAX_RESPONSE_BYTES:
                error = "response exceeds 2 MiB limit"
                body = None
            else:
                response_sha256 = hashlib.sha256(body).hexdigest()

        if error is None and body is not None:
            if http_status is None or not (200 <= http_status < 300):
                error = f"unexpected HTTP status {http_status}"
            else:
                try:
                    payload = json.loads(body.decode("utf-8-sig"))
                except Exception as exc:
                    error = f"JSON decode error: {type(exc).__name__}: {exc}"
                else:
                    try:
                        candidates = extract_candidates(source, lookup, payload)
                    except Exception as exc:
                        error = f"metadata extraction error: {type(exc).__name__}: {exc}"
                        candidates = []
    except Exception as exc:
        if error is None:
            error = f"{type(exc).__name__}: {exc}"

    if error:
        failure = True
        failure_reason = error
    elif not candidates:
        failure = True
        failure_reason = "no candidates returned"
    else:
        failure = False
        failure_reason = ""

    request_record = {
        "requested_at_utc": requested_at,
        "requested_url": requested_url,
        "actual_url": actual_url,
        "http_status": http_status,
        "error": error,
        "response_sha256": response_sha256,
    }

    item = {
        "paper_id": paper["paper_id"],
        "input": {
            "title": paper["title"],
            "authors": list(paper["authors"]),
            "year": paper["year"] if paper["year"] is not None else "",
            "doi": paper["doi"] or "",
        },
        "lookup": lookup,
        "request": request_record,
        "failure": failure,
        "failure_reason": failure_reason,
        "candidates": candidates,
    }
    return item


def main():
    papers_by_source = {source: [] for source in SOURCES}
    request_count = 0
    last_request_finished = None

    for paper in PAPERS:
        for source in SOURCES:
            if request_count >= MAX_REQUESTS:
                break
            if last_request_finished is not None:
                elapsed = time.monotonic() - last_request_finished
                if elapsed < MIN_INTERVAL_SECONDS:
                    time.sleep(MIN_INTERVAL_SECONDS - elapsed)
            item = fetch(source, paper)
            last_request_finished = time.monotonic()
            request_count += 1
            papers_by_source[source].append(item)
        if request_count >= MAX_REQUESTS:
            break

    failure_counts = {
        source: sum(1 for item in papers_by_source[source] if item["failure"])
        for source in SOURCES
    }

    source_blocks = {}
    for source in SOURCES:
        source_blocks[source] = {
            "source": source,
            "request_count": len(papers_by_source[source]),
            "failure_count": failure_counts[source],
            "papers": papers_by_source[source],
        }

    output = {
        "generated_at_utc": utc_now(),
        "limits": {
            "timeout_seconds": REQUEST_TIMEOUT_SECONDS,
            "max_response_bytes": MAX_RESPONSE_BYTES,
            "min_interval_seconds": MIN_INTERVAL_SECONDS,
            "max_requests": MAX_REQUESTS,
        },
        "summary": {
            "request_count": request_count,
            "files": ["refs.py", OUTPUT_FILE],
            "failure_counts": failure_counts,
        },
        "request_count": request_count,
        "sources": source_blocks,
    }

    with open(OUTPUT_FILE, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(output, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    print(json.dumps(output["summary"], ensure_ascii=False))


if __name__ == "__main__":
    main()
