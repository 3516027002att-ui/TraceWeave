# -*- coding: utf-8 -*-
"""Fetch three PLOS ONE pages sequentially and write raw responses plus a receipt."""

from __future__ import annotations

import hashlib
import json
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

TARGETS = (
    ("d04", "https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0332993"),
    ("d12", "https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0322465"),
    ("t08", "https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0296018"),
)

TIMEOUT_SECONDS = 25
MAX_BYTES = 6 * 1024 * 1024
INTERVAL_SECONDS = 2
CHUNK_SIZE = 64 * 1024
OUTPUT_DIR = Path(__file__).resolve().parent


class CrossOriginRedirectError(Exception):
    def __init__(self, target: str, status: int) -> None:
        super().__init__(f"blocked cross-origin redirect to {target}")
        self.status = int(status)


class ResponseSizeLimitError(Exception):
    def __init__(self, status: int = 200) -> None:
        super().__init__("response exceeds 6 MiB")
        self.status = int(status)


class UnexpectedContentTypeError(Exception):
    def __init__(self, content_type: str, status: int = 200) -> None:
        super().__init__(f"unexpected content type: {content_type}")
        self.status = int(status)


def origin_of(url: str) -> tuple[str, str, int | None]:
    parts = urllib.parse.urlsplit(url)
    scheme = parts.scheme.lower()
    host = (parts.hostname or "").lower()
    if scheme == "https":
        default_port = 443
    elif scheme == "http":
        default_port = 80
    else:
        default_port = None
    port = parts.port if parts.port is not None else default_port
    return scheme, host, port


class SameOriginRedirectHandler(urllib.request.HTTPRedirectHandler):
    def __init__(self, allowed_origin: tuple[str, str, int | None]) -> None:
        self.allowed_origin = allowed_origin

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urllib.parse.urljoin(req.full_url, newurl)
        parts = urllib.parse.urlsplit(target)
        if parts.username is not None or parts.password is not None:
            raise CrossOriginRedirectError(target, code)
        if origin_of(target) != self.allowed_origin:
            raise CrossOriginRedirectError(target, code)
        return super().redirect_request(req, fp, code, msg, headers, target)


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def exception_label(exc: BaseException) -> str:
    if isinstance(exc, urllib.error.HTTPError):
        return type(exc).__name__
    if isinstance(exc, urllib.error.URLError) and isinstance(exc.reason, BaseException):
        return f"{type(exc).__name__}:{type(exc.reason).__name__}"
    return type(exc).__name__


def exception_status(exc: BaseException) -> int:
    if isinstance(exc, urllib.error.HTTPError):
        return int(exc.code)
    value = getattr(exc, "status", 0)
    return int(value) if isinstance(value, int) else 0


def write_exclusive(path: Path, data: bytes) -> None:
    with path.open("xb") as handle:
        handle.write(data)


def fetch_html(url: str) -> tuple[int, bytes]:
    initial = urllib.parse.urlsplit(url)
    if initial.scheme != "https" or initial.username is not None or initial.password is not None:
        raise ValueError("target must be a plain https URL")

    opener = urllib.request.build_opener(
        SameOriginRedirectHandler(origin_of(url))
    )
    request = urllib.request.Request(
        url,
        method="GET",
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
            "Accept": "text/html,application/xhtml+xml",
            "Accept-Encoding": "identity",
        },
    )

    deadline = time.monotonic() + TIMEOUT_SECONDS
    try:
        with opener.open(request, timeout=TIMEOUT_SECONDS) as response:
            status = int(response.status)
            if status != 200:
                raise urllib.error.HTTPError(url, status, response.reason, response.headers, None)

            content_type = response.headers.get_content_type()
            if content_type not in ("text/html", "application/xhtml+xml"):
                raise UnexpectedContentTypeError(content_type, status)

            declared = response.headers.get("Content-Length")
            if declared is not None:
                try:
                    if int(declared) > MAX_BYTES:
                        raise ResponseSizeLimitError(status)
                except ValueError:
                    pass

            chunks: list[bytes] = []
            total = 0
            while True:
                if time.monotonic() > deadline:
                    raise TimeoutError("total request deadline exceeded")
                chunk = response.read(CHUNK_SIZE)
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_BYTES:
                    raise ResponseSizeLimitError(status)
                chunks.append(chunk)

            return status, b"".join(chunks)
    except urllib.error.HTTPError as exc:
        try:
            exc.close()
        except Exception:
            pass
        raise


def main() -> None:
    html_paths = [OUTPUT_DIR / f"{key}.html" for key, _ in TARGETS]
    receipt_path = OUTPUT_DIR / "rows.json"

    for path in [*html_paths, receipt_path]:
        if path.exists():
            raise FileExistsError(f"refusing to overwrite {path.name}")

    rows = []
    for index, ((key, url), html_path) in enumerate(zip(TARGETS, html_paths)):
        if index:
            time.sleep(INTERVAL_SECONDS)

        try:
            status, body = fetch_html(url)
        except Exception as exc:
            rows.append(
                {
                    "k": key,
                    "url": url,
                    "status": exception_status(exc),
                    "bytes": 0,
                    "sha256": "",
                    "error": exception_label(exc),
                    "time": utc_now(),
                }
            )
            continue

        digest = hashlib.sha256(body).hexdigest()
        try:
            write_exclusive(html_path, body)
        except Exception as exc:
            rows.append(
                {
                    "k": key,
                    "url": url,
                    "status": status,
                    "bytes": 0,
                    "sha256": "",
                    "error": type(exc).__name__,
                    "time": utc_now(),
                }
            )
            continue

        rows.append(
            {
                "k": key,
                "url": url,
                "status": status,
                "bytes": len(body),
                "sha256": digest,
                "error": None,
                "time": utc_now(),
            }
        )

    payload = (json.dumps(rows, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    write_exclusive(receipt_path, payload)

    successes = sum(1 for row in rows if row["error"] is None and row["status"] == 200)
    failures = len(rows) - successes
    errors = [
        {"k": row["k"], "status": row["status"], "error": row["error"]}
        for row in rows
        if not (row["error"] is None and row["status"] == 200)
    ]
    print(json.dumps({"success": successes, "failure": failures, "errors": errors}, ensure_ascii=False))


if __name__ == "__main__":
    main()
