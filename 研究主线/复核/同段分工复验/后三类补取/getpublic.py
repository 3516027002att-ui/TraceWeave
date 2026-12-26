#!/usr/bin/env python3
"""Fetch four public PLOS ONE articles with one controlled redirect hop and
one Europe PMC fallback per article, then verify XML identity before saving.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import socket
import ssl
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

MAX_BYTES = 12 * 1024 * 1024
TIMEOUT_SECONDS = 40
MIN_INTERVAL_SECONDS = 1.0

PUBLISHER_HOST = "journals.plos.org"
STORAGE_HOST = "corpus-prod.f505aadad1e46610c8f8563037eb3c4b.r2.cloudflarestorage.com"
FALLBACK_HOST = "www.ebi.ac.uk"

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_PATH = os.path.join(OUT_DIR, "log.json")

ITEMS = (
    ("h1", "0330660", "PMC12410709"),
    ("h2", "0330932", "PMC12412956"),
    ("h4", "0292259", "PMC10597497"),
    ("t0", "0322068", "PMC12040260"),
)


class FetchFailure(Exception):
    def __init__(self, category: str, status: int | None = None) -> None:
        super().__init__(category)
        self.category = category
        self.status = status


class OneHopRedirect(HTTPRedirectHandler):
    """Allow at most one HTTPS redirect, and only to the storage host."""

    def __init__(self, allowed_host: str | None) -> None:
        super().__init__()
        self.allowed_host = allowed_host
        self.redirects = 0
        self.redirect_domain: str | None = None

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        self.redirects += 1
        if self.redirects > 1:
            raise FetchFailure("redirect_limit_exceeded", status=code)
        try:
            parsed = urlsplit(newurl)
            host = (parsed.hostname or "").lower()
            port = parsed.port
        except ValueError:
            raise FetchFailure("invalid_redirect", status=code)

        if (
            self.allowed_host is None
            or parsed.scheme.lower() != "https"
            or host != self.allowed_host
            or parsed.username is not None
            or parsed.password is not None
            or port not in (None, 443)
        ):
            raise FetchFailure("disallowed_redirect", status=code)

        # Only the host is kept; the full redirect URL and its query string are
        # deliberately neither logged nor printed.
        self.redirect_domain = host
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def check_public_url(url: str, expected_host: str) -> None:
    try:
        parsed = urlsplit(url)
        port = parsed.port
    except ValueError:
        raise FetchFailure("invalid_request_url")

    if (
        parsed.scheme.lower() != "https"
        or (parsed.hostname or "").lower() != expected_host
        or parsed.username is not None
        or parsed.password is not None
        or port not in (None, 443)
    ):
        raise FetchFailure("disallowed_request_url")


def local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def validate_xml(data: bytes, expected_doi: str) -> None:
    try:
        root = ET.fromstring(data)
    except (ET.ParseError, ValueError, LookupError):
        raise FetchFailure("invalid_xml")

    if local_name(root.tag) != "article":
        raise FetchFailure("identity_mismatch")

    for element in root.iter():
        if (
            local_name(element.tag) == "article-id"
            and element.get("pub-id-type") == "doi"
            and (element.text or "").strip() == expected_doi
        ):
            return
    raise FetchFailure("identity_mismatch")


def save_bytes(code: str, data: bytes) -> str:
    filename = f"{code}.xml"
    final_path = os.path.join(OUT_DIR, filename)
    temp_path = final_path + ".part"
    try:
        with open(temp_path, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, final_path)
    except OSError:
        try:
            os.remove(temp_path)
        except OSError:
            pass
        raise FetchFailure("save_error")
    return filename


def classify_url_error(reason) -> str:
    if isinstance(reason, (TimeoutError, socket.timeout)):
        return "timeout"
    if isinstance(reason, socket.gaierror):
        return "dns_error"
    if isinstance(reason, ssl.SSLError):
        return "tls_error"
    if isinstance(reason, ConnectionError):
        return "connection_error"
    if isinstance(reason, OSError):
        return "network_error"
    return "url_error"


def perform_attempt(
    code: str,
    url: str,
    expected_host: str,
    expected_doi: str,
    attempt: str,
    allow_redirect_to: str | None,
) -> tuple[dict, bool]:
    entry = {
        "code": code,
        "attempt": attempt,
        "url": url,
        "utc": utc_now(),
        "status": None,
        "exception": None,
        "redirect_domain": None,
        "saved_filename": None,
        "raw_bytes": None,
        "sha256": None,
    }

    handler = OneHopRedirect(allow_redirect_to)
    opener = build_opener(ProxyHandler({}), handler)
    data: bytes | None = None
    started = time.monotonic()

    try:
        check_public_url(url, expected_host)
        request = Request(url, headers={"User-Agent": "getpublic.py/1.0"})
        with opener.open(request, timeout=TIMEOUT_SECONDS) as response:
            status = getattr(response, "status", None)
            if status is None:
                status = response.getcode()
            entry["status"] = status
            entry["redirect_domain"] = handler.redirect_domain

            if status != 200:
                raise FetchFailure("http_status", status=status)

            content_length = response.headers.get("Content-Length")
            if content_length:
                try:
                    if int(content_length) > MAX_BYTES:
                        raise FetchFailure("size_limit", status=status)
                except ValueError:
                    pass

            chunks: list[bytes] = []
            total = 0
            while True:
                if time.monotonic() - started > TIMEOUT_SECONDS:
                    raise FetchFailure("timeout", status=status)
                chunk = response.read(64 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_BYTES:
                    raise FetchFailure("size_limit", status=status)
                chunks.append(chunk)
            data = b"".join(chunks)

        entry["raw_bytes"] = len(data)
        entry["sha256"] = hashlib.sha256(data).hexdigest()
        validate_xml(data, expected_doi)
        entry["saved_filename"] = save_bytes(code, data)
        return entry, True

    except FetchFailure as exc:
        entry["exception"] = exc.category
        if exc.status is not None:
            entry["status"] = exc.status
        entry["redirect_domain"] = handler.redirect_domain
    except HTTPError as exc:
        entry["status"] = exc.code
        entry["exception"] = "http_error"
        entry["redirect_domain"] = handler.redirect_domain
    except URLError as exc:
        entry["exception"] = classify_url_error(exc.reason)
        entry["redirect_domain"] = handler.redirect_domain
    except TimeoutError:
        entry["exception"] = "timeout"
        entry["redirect_domain"] = handler.redirect_domain
    except ssl.SSLError:
        entry["exception"] = "tls_error"
        entry["redirect_domain"] = handler.redirect_domain
    except http.client.HTTPException:
        entry["exception"] = "http_protocol_error"
        entry["redirect_domain"] = handler.redirect_domain
    except OSError:
        entry["exception"] = "connection_error"
        entry["redirect_domain"] = handler.redirect_domain
    except Exception:
        entry["exception"] = "unexpected_error"
        entry["redirect_domain"] = handler.redirect_domain
    finally:
        data = None

    return entry, False


def write_log(entries: list[dict]) -> None:
    temp_path = LOG_PATH + ".tmp"
    with open(temp_path, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(entries, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    os.replace(temp_path, LOG_PATH)


def main() -> int:
    entries: list[dict] = []
    last_finished: float | None = None

    for code, suffix, pmcid in ITEMS:
        doi = f"10.1371/journal.pone.{suffix}"
        publisher_url = (
            f"https://{PUBLISHER_HOST}/plosone/article/file?"
            f"id={doi}&type=manuscript"
        )
        fallback_url = (
            f"https://{FALLBACK_HOST}/europepmc/webservices/rest/"
            f"{pmcid}/fullTextXML"
        )

        attempts = (
            ("publisher", publisher_url, PUBLISHER_HOST, STORAGE_HOST),
            ("fallback", fallback_url, FALLBACK_HOST, None),
        )

        for attempt, url, host, redirect_host in attempts:
            if last_finished is not None:
                wait = MIN_INTERVAL_SECONDS - (time.monotonic() - last_finished)
                if wait > 0:
                    time.sleep(wait)

            entry, saved = perform_attempt(
                code, url, host, doi, attempt, redirect_host
            )
            entries.append(entry)
            write_log(entries)
            last_finished = time.monotonic()

            if saved:
                break

    saved_names = [
        entry["saved_filename"]
        for entry in entries
        if entry.get("saved_filename") is not None
    ]
    exceptions = [
        {
            "code": entry["code"],
            "attempt": entry["attempt"],
            "exception": entry["exception"],
            "status": entry["status"],
        }
        for entry in entries
        if entry.get("exception") is not None
    ]

    print(
        json.dumps(
            {
                "success_count": len(saved_names),
                "saved_filenames": saved_names,
                "exceptions": exceptions,
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
