#!/usr/bin/env python3
"""Download the official PDFs listed in links.json, one at a time."""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import ssl
import sys
import time
import urllib.parse
from datetime import datetime, timezone


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LINKS_PATH = os.path.join(BASE_DIR, "links.json")
LOG_PATH = os.path.join(BASE_DIR, "requests.jsonl")

REQUEST_TIMEOUT = 30.0
MIN_REQUEST_GAP = 1.5
MAX_BYTES = 20 * 1024 * 1024
MAX_ATTEMPTS = 2
GLOBAL_DEADLINE = time.monotonic() + 20 * 60 - 10

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/pdf,application/octet-stream;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "identity",
    "Connection": "close",
}

SSL_CONTEXT = ssl.create_default_context()


def utc_time() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


def short_error(exc: BaseException) -> str:
    text = f"{type(exc).__name__}: {exc}".strip()
    return text[:300]


def validate_filename(name: object) -> str:
    if not isinstance(name, str) or not name:
        raise ValueError("invalid filename")
    if name != os.path.basename(name) or "/" in name or "\\" in name:
        raise ValueError("filename must be in the current directory")
    if name in {"links.json", "requests.jsonl", "fetch.py"}:
        raise ValueError("filename conflicts with task files")
    if not name.lower().endswith(".pdf"):
        raise ValueError("filename must end with .pdf")
    return name


def set_response_timeout(resp: http.client.HTTPResponse, seconds: float) -> None:
    try:
        sock = resp.fp.raw._sock
        if sock is not None:
            sock.settimeout(max(0.05, seconds))
    except Exception:
        pass


def fetch_once(url: str) -> dict:
    """Perform one direct GET. Never follows redirects."""
    started = time.monotonic()
    deadline = started + REQUEST_TIMEOUT
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != "https" or not parsed.hostname:
        return {
            "status_code": None,
            "sha256": None,
            "bytes": 0,
            "error": "invalid URL: only direct HTTPS URLs are allowed",
            "data": None,
        }
    if parsed.username is not None or parsed.password is not None:
        return {
            "status_code": None,
            "sha256": None,
            "bytes": 0,
            "error": "invalid URL: credentials are not allowed",
            "data": None,
        }

    path = parsed.path or "/"
    if parsed.query:
        path += "?" + parsed.query
    port = parsed.port or 443

    conn = None
    resp = None
    data = bytearray()
    status_code = None
    error = None

    try:
        conn = http.client.HTTPSConnection(
            parsed.hostname,
            port=port,
            timeout=REQUEST_TIMEOUT,
            context=SSL_CONTEXT,
        )
        conn.connect()
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("request timeout")
        conn.sock.settimeout(remaining)

        conn.request("GET", path, headers=HEADERS)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("request timeout")
        conn.sock.settimeout(remaining)
        resp = conn.getresponse()
        status_code = resp.status

        if status_code != 200:
            if status_code in (301, 302, 303, 307, 308):
                error = f"HTTP {status_code}: redirect not followed"
            else:
                error = f"HTTP {status_code}"
        else:
            content_length = resp.getheader("Content-Length")
            declared_length = None
            if content_length is not None:
                try:
                    declared_length = int(content_length.strip())
                except ValueError:
                    declared_length = None

            if declared_length is not None and declared_length > MAX_BYTES:
                error = "exceeds 20 MiB limit"
            else:
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError("request timeout")
                    set_response_timeout(resp, remaining)
                    want = min(65536, MAX_BYTES + 1 - len(data))
                    chunk = resp.read(want)
                    if not chunk:
                        break
                    data.extend(chunk)
                    if len(data) > MAX_BYTES:
                        error = "exceeds 20 MiB limit"
                        break
                    if time.monotonic() > deadline:
                        raise TimeoutError("request timeout")

                if error is None and declared_length is not None:
                    if len(data) != declared_length:
                        error = "incomplete body"

                if error is None:
                    if b"%PDF-" not in data[:1024]:
                        error = "invalid PDF signature"
                    else:
                        return {
                            "status_code": status_code,
                            "sha256": hashlib.sha256(data).hexdigest(),
                            "bytes": len(data),
                            "error": None,
                            "data": data,
                        }
    except Exception as exc:
        if isinstance(exc, TimeoutError):
            error = "timeout after 30s"
        else:
            error = short_error(exc)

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

    sha256 = None
    if status_code == 200 and error == "invalid PDF signature" and data:
        sha256 = hashlib.sha256(data).hexdigest()

    return {
        "status_code": status_code,
        "sha256": sha256,
        "bytes": len(data),
        "error": error or "request failed",
        "data": None,
    }


def existing_is_pdf(path: str) -> bool:
    try:
        if not os.path.isfile(path):
            return False
        if os.path.getsize(path) > MAX_BYTES:
            return False
        with open(path, "rb") as handle:
            return b"%PDF-" in handle.read(1024)
    except OSError:
        return False


def write_pdf(path: str, data: bytearray) -> None:
    created = False
    try:
        with open(path, "xb") as handle:
            created = True
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
    except Exception:
        if created:
            try:
                os.remove(path)
            except OSError:
                pass
        raise


def main() -> None:
    args = sys.argv[1:]
    if args not in ([], ["--repair"]):
        raise ValueError("usage: fetch.py [--repair]")
    max_attempts = 1 if args == ["--repair"] else MAX_ATTEMPTS

    with open(LINKS_PATH, "r", encoding="utf-8") as handle:
        links = json.load(handle)
    if not isinstance(links, dict) or len(links) != 12:
        raise ValueError("links.json must contain exactly 12 filename/URL pairs")

    completed = 0
    anomalies = []
    last_request_end = None

    with open(LOG_PATH, "a", encoding="utf-8") as log_handle:
        def log_record(record: dict) -> None:
            log_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            log_handle.flush()

        for raw_name, raw_url in links.items():
            try:
                filename = validate_filename(raw_name)
                if not isinstance(raw_url, str) or not raw_url.strip():
                    raise ValueError("invalid URL")
                url = raw_url.strip()
            except Exception as exc:
                anomalies.append(f"{raw_name}: {short_error(exc)}")
                continue

            target = os.path.join(BASE_DIR, filename)
            if os.path.exists(target):
                if existing_is_pdf(target):
                    completed += 1
                else:
                    anomalies.append(f"{filename}: existing file is not a valid PDF; not requested")
                continue

            file_done = False
            for attempt in range(1, max_attempts + 1):
                if time.monotonic() >= GLOBAL_DEADLINE:
                    anomalies.append(f"{filename}: global 20-minute limit reached")
                    break

                if last_request_end is not None:
                    gap = MIN_REQUEST_GAP - (time.monotonic() - last_request_end)
                    if gap > 0:
                        time.sleep(gap)

                request_time = utc_time()
                try:
                    result = fetch_once(url)
                finally:
                    last_request_end = time.monotonic()

                record = {
                    "file": filename,
                    "url": url,
                    "status_code": result["status_code"],
                    "sha256": result["sha256"],
                    "bytes": result["bytes"],
                    "error": result["error"],
                    "time": request_time,
                }

                if result["error"] is None and result["data"] is not None:
                    try:
                        write_pdf(target, result["data"])
                    except Exception as exc:
                        record["error"] = f"save failed: {short_error(exc)}"
                        log_record(record)
                        anomalies.append(f"{filename}: {record['error']}")
                        break

                    log_record(record)
                    completed += 1
                    file_done = True
                    break

                log_record(record)
                if attempt == max_attempts:
                    anomalies.append(
                        f"{filename}: {result['error']} (after {max_attempts} attempts)"
                    )

            if not file_done and not any(
                item.startswith(filename + ":") for item in anomalies
            ):
                anomalies.append(f"{filename}: not completed")

    print(f"完成 {completed}/12，异常 {len(anomalies)}")
    for item in anomalies:
        print(f"异常: {item}")


if __name__ == "__main__":
    main()
