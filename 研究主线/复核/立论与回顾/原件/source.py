import ctypes
import hashlib
import http.client
import json
import os
import ssl
import time
from datetime import datetime, timezone
from urllib.parse import urljoin, urlsplit, urlunsplit

WORKDIR = os.getcwd()

ITEMS = [
    {
        "file": "liberty.txt",
        "primary": "https://www.gutenberg.org/cache/epub/34901/pg34901.txt",
        "fallback": "https://www.gutenberg.org/files/34901/34901-0.txt",
    },
    {
        "file": "papers.txt",
        "primary": "https://www.gutenberg.org/cache/epub/1404/pg1404.txt",
        "fallback": "https://www.gutenberg.org/files/1404/1404-0.txt",
    },
]

MAX_BYTES = 5 * 1024 * 1024
REQUEST_TIMEOUT = 50.0
TOTAL_LIMIT = 8 * 60.0
MIN_INTERVAL = 3.05
MAX_REDIRECTS = 5
WORKING_SET_LIMIT = 100 * 1024 * 1024
REDIRECT_STATUSES = (301, 302, 303, 307, 308)

START_MONO = time.monotonic()
DEADLINE = START_MONO + TOTAL_LIMIT
LAST_REQUEST_END = None

SSL_CONTEXT = ssl.create_default_context()
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)

_WS = None


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def format_exception(exc):
    message = " ".join(str(exc).split())
    name = exc.__class__.__name__
    return f"{name}: {message}" if message else name


def init_working_set_limit():
    global _WS
    if os.name != "nt":
        return
    try:
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        kernel32.GetCurrentProcess.argtypes = []
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.SetProcessWorkingSetSize.argtypes = [
            wintypes.HANDLE,
            ctypes.c_size_t,
            ctypes.c_size_t,
        ]
        kernel32.SetProcessWorkingSetSize.restype = wintypes.BOOL

        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
            wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL

        handle = kernel32.GetCurrentProcess()
        kernel32.SetProcessWorkingSetSize(
            handle,
            ctypes.c_size_t(1 * 1024 * 1024),
            ctypes.c_size_t(WORKING_SET_LIMIT),
        )
        _WS = (kernel32, psapi, PROCESS_MEMORY_COUNTERS, handle)
    except Exception:
        _WS = None


def check_working_set():
    if _WS is None:
        return
    kernel32, psapi, counters_type, handle = _WS
    try:
        counters = counters_type()
        counters.cb = ctypes.sizeof(counters_type)
        if not psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return
        if counters.WorkingSetSize <= WORKING_SET_LIMIT:
            return
        kernel32.SetProcessWorkingSetSize(
            handle,
            ctypes.c_size_t(1 * 1024 * 1024),
            ctypes.c_size_t(WORKING_SET_LIMIT),
        )
        recheck = counters_type()
        recheck.cb = ctypes.sizeof(counters_type)
        if (
            psapi.GetProcessMemoryInfo(handle, ctypes.byref(recheck), recheck.cb)
            and recheck.WorkingSetSize > WORKING_SET_LIMIT
        ):
            raise MemoryError("process working set exceeds 100 MiB")
    except MemoryError:
        raise
    except Exception:
        return


def wait_for_slot():
    global LAST_REQUEST_END
    if LAST_REQUEST_END is not None:
        while True:
            now = time.monotonic()
            elapsed = now - LAST_REQUEST_END
            if elapsed >= MIN_INTERVAL:
                break
            if now >= DEADLINE:
                raise TimeoutError("total 8 minute limit exceeded")
            time.sleep(min(MIN_INTERVAL - elapsed, max(0.0, DEADLINE - now)))
    if time.monotonic() >= DEADLINE:
        raise TimeoutError("total 8 minute limit exceeded")


def validate_url(url):
    parts = urlsplit(url)
    if parts.scheme.lower() != "https":
        raise ValueError(f"non-HTTPS URL rejected: {url}")
    if parts.username is not None or parts.password is not None:
        raise ValueError("URL with credentials rejected")
    host = (parts.hostname or "").lower().rstrip(".")
    if not (host == "gutenberg.org" or host.endswith(".gutenberg.org")):
        raise ValueError(f"host not allowed: {host or '<empty>'}")
    try:
        port = parts.port
    except ValueError as exc:
        raise ValueError(f"invalid URL port: {exc}") from exc
    if port not in (None, 443):
        raise ValueError(f"port not allowed: {port}")
    return parts


def request_target(parts):
    target = parts.path or "/"
    if parts.query:
        target += "?" + parts.query
    return target


def normalize_redirect(current_url, location):
    target = urljoin(current_url, location.strip())
    parts = urlsplit(target)
    return urlunsplit((parts.scheme, parts.netloc, parts.path, parts.query, ""))


def looks_like_html(data):
    head = data[:4096]
    if head.startswith(b"\xef\xbb\xbf"):
        head = head[3:]
    head = head.lstrip()
    low = head[:2048].lower()
    if low.startswith(b"<?xml"):
        end = low.find(b"?>")
        if end != -1:
            low = low[end + 2 :].lstrip()
    return (
        low.startswith(b"<!doctype html")
        or low.startswith(b"<html")
        or low.startswith(b"<head")
        or low.startswith(b"<body")
        or b"<html" in low
        or b"<!doctype html" in low
    )


def fetch_attempt(file_name, attempt, url):
    global LAST_REQUEST_END

    request_url = url
    final_url = url
    status_code = None
    received = None
    bytes_read = 0
    utc_time = None
    exception_text = None
    success_data = None

    try:
        current = url
        for hop in range(MAX_REDIRECTS + 1):
            validate_url(current)
            wait_for_slot()
            if hop == 0 and utc_time is None:
                utc_time = utc_now()

            remaining = DEADLINE - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("total 8 minute limit exceeded")
            timeout = min(REQUEST_TIMEOUT, remaining)

            parts = urlsplit(current)
            host = (parts.hostname or "").lower().rstrip(".")
            port = parts.port or 443
            target = request_target(parts)

            final_url = current
            status_code = None
            conn = None
            resp = None
            try:
                conn = http.client.HTTPSConnection(
                    host, port, timeout=timeout, context=SSL_CONTEXT
                )
                conn.connect()
                remaining = DEADLINE - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("total 8 minute limit exceeded")
                if conn.sock is not None:
                    conn.sock.settimeout(min(REQUEST_TIMEOUT, remaining))
                conn.request("GET", target, headers={"User-Agent": USER_AGENT})
                resp = conn.getresponse()
                remaining = DEADLINE - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("total 8 minute limit exceeded")
                if conn.sock is not None:
                    conn.sock.settimeout(min(REQUEST_TIMEOUT, remaining))
                status_code = resp.status
                final_url = current

                if status_code in REDIRECT_STATUSES:
                    location = resp.getheader("Location")
                    if not location:
                        raise RuntimeError(
                            f"HTTP status {status_code} redirect without Location"
                        )
                    next_url = normalize_redirect(current, location)
                    validate_url(next_url)
                    if hop >= MAX_REDIRECTS:
                        raise RuntimeError("too many redirects")
                    current = next_url
                    continue

                if status_code != 200:
                    raise RuntimeError(f"HTTP status {status_code}")

                content_encoding = (
                    (resp.getheader("Content-Encoding") or "").strip().lower()
                )
                if content_encoding and content_encoding != "identity":
                    raise ValueError("compressed response rejected")

                content_type = (
                    (resp.getheader("Content-Type") or "")
                    .split(";", 1)[0]
                    .strip()
                    .lower()
                )
                if content_type in ("text/html", "application/xhtml+xml"):
                    raise ValueError("HTML content rejected")

                content_length = resp.getheader("Content-Length")
                if content_length:
                    try:
                        declared_length = int(content_length)
                    except ValueError:
                        declared_length = None
                    if declared_length is not None and declared_length > MAX_BYTES:
                        raise ValueError("response exceeds 5 MiB limit")

                chunks = []
                total = 0
                while True:
                    remaining = DEADLINE - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError("total 8 minute limit exceeded")
                    if conn.sock is not None:
                        conn.sock.settimeout(min(REQUEST_TIMEOUT, remaining))
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    total += len(chunk)
                    bytes_read = total
                    if total > MAX_BYTES:
                        raise ValueError("response exceeds 5 MiB limit")
                    chunks.append(chunk)
                    check_working_set()

                data = b"".join(chunks)
                received = data
                bytes_read = len(data)

                try:
                    data.decode("utf-8", "strict")
                except UnicodeDecodeError as exc:
                    raise ValueError("non-UTF-8 content rejected") from exc

                if looks_like_html(data):
                    raise ValueError("HTML content rejected")
                if not data:
                    raise ValueError("empty response")

                success_data = data
                break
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
                LAST_REQUEST_END = time.monotonic()
    except Exception as exc:
        exception_text = format_exception(exc)
        success_data = None

    record = {
        "file": file_name,
        "attempt": attempt,
        "request_url": request_url,
        "final_url": final_url,
        "utc_time": utc_time or utc_now(),
        "status_code": status_code,
        "bytes": len(received) if received is not None else bytes_read,
        "sha256": (
            hashlib.sha256(received).hexdigest() if received is not None else None
        ),
        "exception": exception_text,
    }
    return record, success_data


def save_text(file_name, data, record):
    path = os.path.join(WORKDIR, file_name)
    try:
        with open(path, "wb") as handle:
            handle.write(data)
        return True
    except Exception as exc:
        record["exception"] = format_exception(exc)
        return False


def main():
    init_working_set_limit()
    check_working_set()

    manifest = []
    for item in ITEMS:
        record, data = fetch_attempt(item["file"], "primary", item["primary"])
        manifest.append(record)
        if record["exception"] is None and data is not None:
            save_text(item["file"], data, record)
            continue

        record, data = fetch_attempt(item["file"], "fallback", item["fallback"])
        manifest.append(record)
        if record["exception"] is None and data is not None:
            save_text(item["file"], data, record)

    manifest_path = os.path.join(WORKDIR, "source.json")
    with open(manifest_path, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
