#!/usr/bin/env python3
"""Fetch the fixed metadata records and public PDFs, once, sequentially."""

from __future__ import annotations

import hashlib
import http.client
import json
import ssl
import time
from datetime import datetime, timezone
from urllib.parse import urljoin, urlsplit


DOIS = [
    "10.1145/303976.303983",
    "10.1007/3-540-44503-x_20",
    "10.1145/1265530.1265535",
    "10.1080/01621459.1963.10480682",
    "10.1017/s1471068403001832",
]

OPENALEX_HOST = "api.openalex.org"
SEMANTICSCHOLAR_HOST = "api.semanticscholar.org"

PDFS = [
    (
        "consistent.pdf",
        "https://arxiv.org/pdf/cs/0207094",
    ),
    (
        "whywhere.pdf",
        "https://homepages.inf.ed.ac.uk/opb/papers/2001/whywhere.pdf",
    ),
    (
        "prov.pdf",
        "https://www.cis.upenn.edu/~val/npvt.pdf",
    ),
    (
        "checklist.pdf",
        "https://aclanthology.org/2020.acl-main.442.pdf",
    ),
    (
        "foundations.pdf",
        "https://arxiv.org/pdf/1911.09511",
    ),
    (
        "iti.pdf",
        "https://proceedings.neurips.cc/paper_files/paper/2023/file/81b8390039b7302c909cb769f8b6cd93-Paper-Conference.pdf",
    ),
]

PDF_ALLOWED_HOSTS = {
    "arxiv.org",
    "homepages.inf.ed.ac.uk",
    "www.cis.upenn.edu",
    "aclanthology.org",
    "proceedings.neurips.cc",
}

MAX_GETS = 22
MAX_API_BYTES = 1024 * 1024
MAX_PDF_BYTES = 15 * 1024 * 1024
REQUEST_TIMEOUT = 12.0
API_MIN_INTERVAL = 2.2
MAX_TOTAL_SECONDS = 20 * 60.0
MAX_REDIRECTS = 5
REDIRECT_STATUSES = {301, 302, 303, 307, 308}

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)


def utc_now() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )


def describe_exception(exc: BaseException) -> str:
    text = " ".join(str(exc).split())
    if len(text) > 300:
        text = text[:300] + "..."
    name = type(exc).__name__
    return f"{name}: {text}" if text else name


def clean_doi(value, fallback: str) -> str:
    if not isinstance(value, str) or not value.strip():
        return fallback
    doi = value.strip()
    lower = doi.lower()
    for prefix in (
        "https://doi.org/",
        "http://doi.org/",
        "https://dx.doi.org/",
        "http://dx.doi.org/",
    ):
        if lower.startswith(prefix):
            return doi[len(prefix) :]
    return doi


def string_or_none(value):
    if isinstance(value, str) and value:
        return value
    return None


def validate_url(url: str, allowed_hosts: set[str]):
    try:
        parts = urlsplit(url)
    except ValueError as exc:
        return None, f"invalid URL: {describe_exception(exc)}"
    if parts.scheme.lower() != "https":
        return None, f"scheme must be https: {url}"
    host = (parts.hostname or "").lower()
    if not host:
        return None, f"missing host: {url}"
    if parts.username is not None or parts.password is not None:
        return None, f"credentials in URL are not allowed: {url}"
    try:
        port = parts.port
    except ValueError as exc:
        return None, f"invalid port: {describe_exception(exc)}"
    if port not in (None, 443):
        return None, f"only HTTPS port 443 is allowed: {url}"
    if host not in allowed_hosts:
        return None, f"host not allowed: {host}"
    return parts, None


class Fetcher:
    def __init__(self) -> None:
        self.total_gets = 0
        self.overall_deadline = time.monotonic() + MAX_TOTAL_SECONDS
        self.ssl_context = ssl.create_default_context()

    def fetch(
        self,
        url: str,
        allowed_hosts: set[str],
        max_bytes: int,
        accept: str,
        allow_redirects: bool = False,
    ) -> dict:
        started = time.monotonic()
        current_url = url
        final_url = None
        status = None
        content_type = None
        error = None
        redirects = []
        body_parts = []
        body_read = False

        for _hop in range(MAX_REDIRECTS + 1):
            overall_remaining = self.overall_deadline - time.monotonic()
            if overall_remaining <= 0:
                error = "overall 20-minute limit reached"
                break
            if self.total_gets >= MAX_GETS:
                error = f"GET budget exhausted ({MAX_GETS})"
                break

            parts, validation_error = validate_url(current_url, allowed_hosts)
            if validation_error is not None:
                error = f"URL blocked: {validation_error}"
                break

            self.total_gets += 1
            final_url = current_url
            status = None
            content_type = None
            body_parts = []
            body_read = False
            received = 0
            resp = None
            conn = None
            attempt_deadline = time.monotonic() + REQUEST_TIMEOUT
            timeout = min(REQUEST_TIMEOUT, overall_remaining)
            host = parts.hostname
            target = parts.path or "/"
            if parts.query:
                target += "?" + parts.query
            headers = {
                "User-Agent": USER_AGENT,
                "Accept": accept,
                "Accept-Encoding": "identity",
                "Connection": "close",
            }

            try:
                conn = http.client.HTTPSConnection(
                    host,
                    443,
                    timeout=timeout,
                    context=self.ssl_context,
                )
                conn.connect()
                remaining = attempt_deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        f"request exceeded {REQUEST_TIMEOUT:g} second timeout"
                    )
                if conn.sock is not None:
                    conn.sock.settimeout(max(0.05, remaining))
                conn.request("GET", target, headers=headers)
                remaining = attempt_deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        f"request exceeded {REQUEST_TIMEOUT:g} second timeout"
                    )
                if conn.sock is not None:
                    conn.sock.settimeout(max(0.05, remaining))
                resp = conn.getresponse()
                status = resp.status
                content_type = resp.getheader("Content-Type")

                if status in REDIRECT_STATUSES and allow_redirects:
                    location = resp.getheader("Location")
                    if not location:
                        error = f"HTTP {status} redirect missing Location header"
                        break
                    next_url = urljoin(current_url, location.strip())
                    if len(redirects) >= MAX_REDIRECTS:
                        error = f"too many redirects (limit {MAX_REDIRECTS})"
                        break
                    _next_parts, redirect_error = validate_url(
                        next_url, allowed_hosts
                    )
                    if redirect_error is not None:
                        error = f"redirect blocked: {redirect_error}"
                        break
                    redirects.append(
                        {
                            "url": current_url,
                            "status": status,
                            "location": next_url,
                        }
                    )
                    current_url = next_url
                    continue

                content_length_header = resp.getheader("Content-Length")
                content_length = None
                if content_length_header is not None:
                    try:
                        content_length = int(content_length_header.strip())
                    except ValueError:
                        content_length = None
                if content_length is not None and content_length > max_bytes:
                    error = (
                        f"response Content-Length {content_length} exceeds "
                        f"limit {max_bytes} bytes"
                    )
                    break

                body_read = True
                while True:
                    remaining = attempt_deadline - time.monotonic()
                    if remaining <= 0:
                        error = (
                            f"request exceeded {REQUEST_TIMEOUT:g} second timeout"
                        )
                        break
                    if conn.sock is not None:
                        conn.sock.settimeout(
                            max(0.05, min(remaining, REQUEST_TIMEOUT))
                        )
                    try:
                        chunk = resp.read(
                            min(65536, max_bytes + 1 - received)
                        )
                    except http.client.IncompleteRead as exc:
                        partial = exc.partial or b""
                        room = max_bytes + 1 - received
                        if partial and room > 0:
                            kept = partial[:room]
                            body_parts.append(kept)
                            received += len(kept)
                        error = f"incomplete read: {describe_exception(exc)}"
                        break
                    except Exception as exc:
                        error = f"read failed: {describe_exception(exc)}"
                        break
                    if not chunk:
                        break
                    body_parts.append(chunk)
                    received += len(chunk)
                    if received > max_bytes:
                        error = (
                            f"response exceeds limit {max_bytes} bytes"
                        )
                        break

                if (
                    error is None
                    and content_length is not None
                    and status not in (204, 304)
                    and received < content_length
                ):
                    error = (
                        f"incomplete response: received {received} of "
                        f"{content_length} bytes"
                    )
                if error is None and status != 200:
                    error = f"HTTP {status}"
            except Exception as exc:
                error = describe_exception(exc)
            finally:
                if resp is not None:
                    try:
                        resp.close()
                    except Exception:
                        pass
                if conn is not None:
                    try:
                        conn.close()
                    except Exception:
                        pass
            break

        body = b"".join(body_parts)
        elapsed = round(time.monotonic() - started, 3)
        return {
            "url": url,
            "final_url": final_url,
            "status": status,
            "time": utc_now(),
            "elapsed_seconds": elapsed,
            "bytes": len(body),
            "sha256": (
                hashlib.sha256(body).hexdigest() if body_read else None
            ),
            "error": error,
            "redirects": redirects,
            "content_type": content_type,
            "_body": body,
        }


def extract_openalex(data: dict, requested_doi: str) -> dict:
    title = string_or_none(data.get("title")) or string_or_none(
        data.get("display_name")
    )

    year = data.get("publication_year")
    if isinstance(year, bool) or not isinstance(year, int):
        year = None

    authors = []
    authorships = data.get("authorships")
    if isinstance(authorships, list):
        for authorship in authorships:
            if not isinstance(authorship, dict):
                continue
            author = authorship.get("author")
            if isinstance(author, dict):
                name = string_or_none(author.get("display_name"))
                if name:
                    authors.append(name)

    abstract_inverted_index = data.get("abstract_inverted_index")
    if not isinstance(abstract_inverted_index, dict):
        abstract_inverted_index = None

    public_link = None
    open_access = data.get("open_access")
    if isinstance(open_access, dict):
        public_link = string_or_none(open_access.get("oa_url"))
    if public_link is None:
        primary_location = data.get("primary_location")
        if isinstance(primary_location, dict):
            for key in ("pdf_url", "landing_page_url"):
                public_link = string_or_none(primary_location.get(key))
                if public_link is not None:
                    break
    if public_link is None:
        public_link = f"https://doi.org/{requested_doi}"

    doi = clean_doi(data.get("doi"), requested_doi)
    return {
        "title": title,
        "year": year,
        "authors": authors,
        "doi": doi,
        "abstract": string_or_none(data.get("abstract")),
        "abstract_inverted_index": abstract_inverted_index,
        "public_link": public_link,
    }


def extract_semanticscholar(data: dict, requested_doi: str) -> dict:
    title = string_or_none(data.get("title"))

    year = data.get("year")
    if isinstance(year, bool) or not isinstance(year, int):
        year = None

    authors = []
    raw_authors = data.get("authors")
    if isinstance(raw_authors, list):
        for author in raw_authors:
            if not isinstance(author, dict):
                continue
            name = string_or_none(author.get("name"))
            if name:
                authors.append(name)

    external_ids = data.get("externalIds")
    if not isinstance(external_ids, dict):
        external_ids = {}
    doi = clean_doi(external_ids.get("DOI"), requested_doi)

    public_link = None
    open_access_pdf = data.get("openAccessPdf")
    if isinstance(open_access_pdf, dict):
        public_link = string_or_none(open_access_pdf.get("url"))
    if public_link is None:
        public_link = f"https://doi.org/{doi}"

    return {
        "title": title,
        "year": year,
        "authors": authors,
        "doi": doi,
        "abstract": string_or_none(data.get("abstract")),
        "abstract_inverted_index": None,
        "public_link": public_link,
    }


def skipped_item(
    kind: str,
    url: str,
    error: str,
    *,
    service: str | None = None,
    doi: str | None = None,
    filename: str | None = None,
) -> dict:
    item = {
        "kind": kind,
        "url": url,
        "final_url": None,
        "status": None,
        "time": utc_now(),
        "elapsed_seconds": 0.0,
        "bytes": 0,
        "sha256": None,
        "error": error,
        "redirects": [],
        "content_type": None,
        "metadata": None,
    }
    if service is not None:
        item["service"] = service
    if doi is not None:
        item["doi"] = doi
    if filename is not None:
        item["filename"] = filename
    return item


def main() -> int:
    run_started = time.monotonic()
    started_at = utc_now()
    fetcher = Fetcher()
    items = []
    fatal_error = None
    wrote_json = False
    last_api_end = None

    try:
        services = {
            "openalex": {
                "host": OPENALEX_HOST,
                "consecutive_429": 0,
                "stopped": False,
            },
            "semanticscholar": {
                "host": SEMANTICSCHOLAR_HOST,
                "consecutive_429": 0,
                "stopped": False,
            },
        }

        for service_name in ("openalex", "semanticscholar"):
            service = services[service_name]
            for doi in DOIS:
                if service_name == "openalex":
                    api_url = (
                        "https://api.openalex.org/works/"
                        f"https://doi.org/{doi}"
                    )
                else:
                    api_url = (
                        "https://api.semanticscholar.org/graph/v1/paper/"
                        f"DOI:{doi}?fields=title,authors,year,"
                        "externalIds,abstract,openAccessPdf"
                    )

                if service["stopped"]:
                    items.append(
                        skipped_item(
                            "metadata",
                            api_url,
                            "service stopped after two consecutive HTTP 429 "
                            "responses",
                            service=service_name,
                            doi=doi,
                        )
                    )
                    continue

                if time.monotonic() >= fetcher.overall_deadline:
                    items.append(
                        skipped_item(
                            "metadata",
                            api_url,
                            "overall 20-minute limit reached",
                            service=service_name,
                            doi=doi,
                        )
                    )
                    continue

                if last_api_end is not None:
                    gap = API_MIN_INTERVAL - (
                        time.monotonic() - last_api_end
                    )
                    if gap > 0:
                        time.sleep(gap)

                result = fetcher.fetch(
                    api_url,
                    {service["host"]},
                    MAX_API_BYTES,
                    "application/json",
                    allow_redirects=False,
                )
                last_api_end = time.monotonic()

                if result["status"] == 429:
                    service["consecutive_429"] += 1
                    if service["consecutive_429"] >= 2:
                        service["stopped"] = True
                else:
                    service["consecutive_429"] = 0

                body = result.pop("_body", b"")
                error = result["error"]
                metadata = None

                if error is None and result["status"] == 200:
                    try:
                        data = json.loads(body.decode("utf-8-sig"))
                        if not isinstance(data, dict):
                            raise ValueError(
                                "response is not a JSON object"
                            )
                        if service_name == "openalex":
                            metadata = extract_openalex(data, doi)
                        else:
                            metadata = extract_semanticscholar(data, doi)
                        if not metadata.get("title"):
                            raise ValueError(
                                "response missing required title"
                            )
                    except Exception as exc:
                        error = (
                            "metadata parse failed: "
                            f"{describe_exception(exc)}"
                        )
                        metadata = None

                if error is not None:
                    result["error"] = error

                item = {
                    "kind": "metadata",
                    "service": service_name,
                    "doi": doi,
                    "url": result["url"],
                    "final_url": result["final_url"],
                    "status": result["status"],
                    "time": result["time"],
                    "elapsed_seconds": result["elapsed_seconds"],
                    "bytes": result["bytes"],
                    "sha256": result["sha256"],
                    "error": result["error"],
                    "redirects": result["redirects"],
                    "content_type": result["content_type"],
                    "metadata": metadata,
                }
                items.append(item)

        for filename, pdf_url in PDFS:
            if time.monotonic() >= fetcher.overall_deadline:
                items.append(
                    skipped_item(
                        "pdf",
                        pdf_url,
                        "overall 20-minute limit reached",
                        filename=filename,
                    )
                )
                continue

            result = fetcher.fetch(
                pdf_url,
                PDF_ALLOWED_HOSTS,
                MAX_PDF_BYTES,
                "application/pdf,*/*;q=0.8",
                allow_redirects=True,
            )
            body = result.pop("_body", b"")
            error = result["error"]
            file_metadata = None

            if error is None and result["status"] == 200:
                if not body.startswith(b"%PDF"):
                    error = "response body does not start with %PDF"
                else:
                    try:
                        with open(filename, "wb") as output:
                            output.write(body)
                    except Exception as exc:
                        error = (
                            "file write failed: "
                            f"{describe_exception(exc)}"
                        )
                    else:
                        file_metadata = {
                            "filename": filename,
                            "content_type": result["content_type"],
                            "starts_with_pdf": True,
                            "saved_bytes": len(body),
                        }

            if error is not None:
                result["error"] = error

            items.append(
                {
                    "kind": "pdf",
                    "filename": filename,
                    "url": result["url"],
                    "final_url": result["final_url"],
                    "status": result["status"],
                    "time": result["time"],
                    "elapsed_seconds": result["elapsed_seconds"],
                    "bytes": result["bytes"],
                    "sha256": result["sha256"],
                    "error": result["error"],
                    "redirects": result["redirects"],
                    "content_type": result["content_type"],
                    "metadata": file_metadata,
                }
            )
    except BaseException as exc:
        fatal_error = describe_exception(exc)
    finally:
        document = {
            "started_at": started_at,
            "finished_at": utc_now(),
            "elapsed_seconds": round(
                time.monotonic() - run_started, 3
            ),
            "get_count": fetcher.total_gets,
            "get_limit": MAX_GETS,
            "request_timeout_seconds": REQUEST_TIMEOUT,
            "api_min_interval_seconds": API_MIN_INTERVAL,
            "max_api_bytes": MAX_API_BYTES,
            "max_pdf_bytes": MAX_PDF_BYTES,
            "completed": fatal_error is None,
            "fatal_error": fatal_error,
            "items": items,
        }
        try:
            payload = json.dumps(
                document, ensure_ascii=False, indent=2
            ) + "\n"
            with open(
                "papers.json", "w", encoding="utf-8", newline="\n"
            ) as output:
                output.write(payload)
            wrote_json = True
        except Exception as exc:
            fatal_error = (
                "papers.json write failed: "
                f"{describe_exception(exc)}"
            )

    failures = []
    for item in items:
        if item.get("error") is not None:
            failure = {
                "kind": item.get("kind"),
                "error": item.get("error"),
            }
            for key in ("service", "doi", "filename"):
                if key in item:
                    failure[key] = item[key]
            failures.append(failure)

    saved_pdfs = [
        item["filename"]
        for item in items
        if item.get("kind") == "pdf"
        and item.get("error") is None
        and item.get("metadata") is not None
    ]
    metadata_success = sum(
        1
        for item in items
        if item.get("kind") == "metadata"
        and item.get("error") is None
        and item.get("metadata") is not None
    )
    summary = {
        "get_count": fetcher.total_gets,
        "metadata_success": metadata_success,
        "pdf_saved": saved_pdfs,
        "failures": failures,
        "fatal_error": fatal_error,
        "papers_json_written": wrote_json,
    }
    print(json.dumps(summary, ensure_ascii=True))
    return 0 if wrote_json and fatal_error is None else 1


if __name__ == "__main__":
    raise SystemExit(main())
