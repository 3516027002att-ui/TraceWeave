from __future__ import annotations

import hashlib
import json
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

URLS = [
    "https://raw.githubusercontent.com/rdpackages/rdrobust/master/Python/rdrobust/src/rdrobust/funs.py",
    "https://raw.githubusercontent.com/rdpackages/rdrobust/master/Python/rdrobust/src/rdrobust/rdbwselect.py",
    "https://raw.githubusercontent.com/rdpackages/rdrobust/master/Python/rdrobust/src/rdrobust/rdrobust.py",
]
MAX_BYTES = 2 * 1024 * 1024
TIMEOUT_SECONDS = 60
INFO_PATH = Path("info.json")


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class SizeLimitExceeded(Exception):
    pass


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def output_name(url: str) -> str:
    path_name = urllib.parse.urlsplit(url).path.rsplit("/", 1)[-1]
    if not path_name:
        raise ValueError("URL has no filename")
    return path_name + ".txt"


def fetch(url: str) -> tuple[int, bytes]:
    request = urllib.request.Request(
        url,
        method="GET",
        headers={
            "User-Agent": "get.py/1.0 (Python standard library)",
            "Accept-Encoding": "identity",
        },
    )
    opener = urllib.request.build_opener(NoRedirect())
    with opener.open(request, timeout=TIMEOUT_SECONDS) as response:
        status = int(response.status)
        content_length = response.headers.get("Content-Length")
        if content_length is not None:
            try:
                if int(content_length) > MAX_BYTES:
                    raise SizeLimitExceeded(
                        f"response Content-Length exceeds {MAX_BYTES} bytes"
                    )
            except ValueError:
                pass

        data = bytearray()
        while True:
            chunk = response.read(64 * 1024)
            if not chunk:
                break
            data.extend(chunk)
            if len(data) > MAX_BYTES:
                raise SizeLimitExceeded(f"response exceeds {MAX_BYTES} bytes")
        return status, bytes(data)


def main() -> None:
    results = []
    started_utc = utc_now()

    for url in URLS:
        status = None
        filename = None
        size = None
        digest = None
        error = None

        try:
            filename = output_name(url)
            status, data = fetch(url)
            if not (200 <= status < 300):
                raise RuntimeError(f"unexpected HTTP status {status}")
            Path(filename).write_bytes(data)
            size = len(data)
            digest = hashlib.sha256(data).hexdigest()
        except urllib.error.HTTPError as exc:
            status = int(exc.code)
            error = f"{type(exc).__name__}: {exc}"
            if not (200 <= status < 300):
                error = f"HTTP {status}: {exc.reason}"
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"

        if filename is None:
            try:
                filename = output_name(url)
            except Exception:
                filename = ""

        record = {
            "utc_time": utc_now(),
            "url": url,
            "http_status": status,
            "filename": filename,
            "bytes": size,
            "sha256": digest,
            "exception": error,
        }
        results.append(record)

        if error is None:
            print(f"OK\t{filename}\t{size} bytes\tsha256={digest}")
        else:
            print(f"FAILED\t{url}\t{error}")

    info = {
        "utc_time": started_utc,
        "completed_utc_time": utc_now(),
        "results": results,
    }
    INFO_PATH.write_text(
        json.dumps(info, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"INFO\t{INFO_PATH.resolve()}")


if __name__ == "__main__":
    main()
