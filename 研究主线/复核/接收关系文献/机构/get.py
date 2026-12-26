#!/usr/bin/env python3
"""One-shot, single-threaded downloader for two public PDFs (stdlib only)."""

import hashlib
import http.client
import json
import os
import ssl
import time
from datetime import datetime, timezone
from urllib.parse import urljoin, urlsplit, urlunsplit

MAX_REQUESTS = 5
MAX_BYTES = 10 * 1024 * 1024
TIMEOUT_SECONDS = 20
TOTAL_DEADLINE_SECONDS = 8 * 60
ALLOWED_DOMAIN_SUFFIXES = ("ed.ac.uk", "upenn.edu")
REDIRECT_STATUSES = (301, 302, 303, 307, 308)

REQUEST_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "application/pdf,*/*;q=0.8",
    "Accept-Encoding": "identity",
    "Connection": "close",
}

TARGETS = (
    (
        "whywhere.pdf",
        "https://www.pure.ed.ac.uk/ws/files/16509989/"
        "Why_and_Where_A_Characterization_of_Data_Provenance.pdf",
    ),
    (
        "prov.pdf",
        "https://repository.upenn.edu/server/api/core/bitstreams/"
        "b598c0a7-0d24-4162-8279-5f51a17d29c2/content",
    ),
)

REQUEST_COUNT = 0
DEADLINE = time.monotonic() + TOTAL_DEADLINE_SECONDS


class DownloadError(Exception):
    pass


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def validate_url(url):
    parts = urlsplit(url)
    if parts.scheme.lower() != "https":
        raise DownloadError("仅允许 HTTPS")
    host = (parts.hostname or "").lower().rstrip(".")
    if not host or not any(
        host == suffix or host.endswith("." + suffix)
        for suffix in ALLOWED_DOMAIN_SUFFIXES
    ):
        raise DownloadError("主机不在允许的两个大学域名内: %s" % (host or "<empty>"))
    try:
        port = parts.port
    except ValueError:
        raise DownloadError("URL 端口无效")
    if port not in (None, 443):
        raise DownloadError("仅允许 HTTPS 443 端口")
    if parts.username is not None or parts.password is not None:
        raise DownloadError("URL 不应包含凭据")
    return parts


def save_atomic(filename, data):
    temp_name = filename + ".part"
    try:
        with open(temp_name, "wb") as handle:
            handle.write(data)
        os.replace(temp_name, filename)
    except Exception:
        try:
            if os.path.exists(temp_name):
                os.remove(temp_name)
        except OSError:
            pass
        raise


def fetch_file(filename, url):
    global REQUEST_COUNT
    entry = {
        "filename": filename,
        "url": url,
        "actual_url": None,
        "utc": None,
        "status": None,
        "bytes": 0,
        "sha256": None,
        "error": None,
    }
    current = url

    try:
        while True:
            if REQUEST_COUNT >= MAX_REQUESTS:
                raise DownloadError("HTTP 请求总数超过 5 次上限")
            if time.monotonic() >= DEADLINE:
                raise DownloadError("超过 8 分钟总时限")

            parts = validate_url(current)
            target = parts.path or "/"
            if parts.query:
                target += "?" + parts.query
            entry["actual_url"] = current

            REQUEST_COUNT += 1
            remaining = max(0.1, DEADLINE - time.monotonic())
            timeout = min(TIMEOUT_SECONDS, remaining)
            conn = http.client.HTTPSConnection(
                parts.hostname,
                parts.port or 443,
                timeout=timeout,
                context=ssl.create_default_context(),
            )
            try:
                conn.request("GET", target, headers=REQUEST_HEADERS)
                resp = conn.getresponse()
                status = resp.status
                entry["status"] = status

                if status in REDIRECT_STATUSES:
                    location = resp.getheader("Location")
                    resp.close()
                    conn.close()
                    if not location:
                        raise DownloadError("HTTP %d 重定向缺少 Location" % status)
                    next_url = urljoin(current, location.strip())
                    next_parts = validate_url(next_url)
                    current = urlunsplit(
                        (
                            next_parts.scheme,
                            next_parts.netloc,
                            next_parts.path or "/",
                            next_parts.query,
                            "",
                        )
                    )
                    continue

                if status != 200:
                    raise DownloadError("HTTP 状态 %d，非 200" % status)

                declared = resp.getheader("Content-Length")
                if declared is not None:
                    try:
                        declared_size = int(declared.strip())
                    except ValueError:
                        declared_size = None
                    if declared_size is not None and declared_size > MAX_BYTES:
                        raise DownloadError(
                            "Content-Length %d 超过每份 10 MiB 上限" % declared_size
                        )

                hasher = hashlib.sha256()
                chunks = []
                total = 0
                while True:
                    chunk = resp.read(64 * 1024)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > MAX_BYTES:
                        raise DownloadError("下载内容超过每份 10 MiB 上限")
                    hasher.update(chunk)
                    chunks.append(chunk)

                data = b"".join(chunks)
                entry["bytes"] = total
                entry["sha256"] = hasher.hexdigest()
                if not data.startswith(b"%PDF"):
                    raise DownloadError("响应内容缺少 %PDF 文件头，未保存")
                save_atomic(filename, data)

                entry["actual_url"] = current
                entry["utc"] = utc_now()
                return entry
            finally:
                conn.close()
    except Exception as exc:
        entry["actual_url"] = current
        entry["utc"] = utc_now()
        entry["error"] = "%s: %s" % (type(exc).__name__, exc)
        return entry


def write_info(results):
    info = {
        "execution_count": 1,
        "http_request_count": REQUEST_COUNT,
        "downloads": results,
    }
    temp_name = "info.json.part"
    try:
        with open(temp_name, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(info, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(temp_name, "info.json")
    except Exception:
        try:
            if os.path.exists(temp_name):
                os.remove(temp_name)
        except OSError:
            pass
        raise


def main():
    results = []
    for filename, url in TARGETS:
        results.append(fetch_file(filename, url))
    write_info(results)
    print(
        json.dumps(
            {
                "files": [item["filename"] for item in results],
                "execution_count": 1,
                "http_request_count": REQUEST_COUNT,
                "errors": [
                    item["error"] for item in results if item["error"] is not None
                ],
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
