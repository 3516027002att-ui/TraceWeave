import hashlib
import http.client as httpclient
import json
import os
import socket
import ssl
import sys
import time
from datetime import datetime, timezone
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MAX_BYTES = 22 * 1024 * 1024
TIMEOUT_SECONDS = 60.0
MAX_REDIRECTS = 5
MIN_GAP_SECONDS = 2.2
REQUESTS = (
    (
        "https://journals.plos.org/plosone/article/file?id=10.1371/journal.pone.0322068&type=printable",
        "t0.pdf",
    ),
    (
        "https://journals.plos.org/plosone/article/file?id=10.1371/journal.pone.0337529&type=printable",
        "i0.pdf",
    ),
)


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def utc_stamp():
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


def set_read_timeout(resp, seconds):
    try:
        sock = resp.fp.raw._sock
        sock.settimeout(max(seconds, 0.001))
    except Exception:
        pass


def network_failure_reason(exc):
    if isinstance(exc, (socket.timeout, TimeoutError)):
        return "timeout"
    if isinstance(exc, URLError):
        reason = exc.reason
        if isinstance(reason, (socket.timeout, TimeoutError)):
            return "timeout"
        if isinstance(reason, ssl.SSLError):
            return "tls_error"
        return "network_error"
    if isinstance(exc, ssl.SSLError):
        return "tls_error"
    if isinstance(exc, OSError):
        return "network_error"
    return "unexpected_error"


def save_exclusive(path, body):
    stream = open(path, "xb")
    try:
        with stream:
            stream.write(body)
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        try:
            os.unlink(path)
        except OSError:
            pass
        raise


def pdf_has_eof_marker(body):
    index = len(body) - 1
    while index >= 0 and body[index] in b" \t\r\n\x00":
        index -= 1
    if index < 4:
        return False
    return body[index - 4 : index + 1] == b"%%EOF"


def fetch_one(original_url, output_name, opener):
    record = {
        "request_url": original_url,
        "utc": utc_stamp(),
        "length": None,
        "sha256": None,
        "status": None,
        "failure_reason": None,
        "final_domain": None,
    }
    deadline = time.monotonic() + TIMEOUT_SECONDS
    current_url = original_url
    redirects = 0

    while True:
        try:
            parts = urlsplit(current_url)
            host = parts.hostname
        except ValueError:
            record["failure_reason"] = "invalid_url"
            break
        if parts.scheme.lower() != "https" or not host:
            record["failure_reason"] = "non_https_redirect" if redirects else "invalid_url"
            break
        record["final_domain"] = host

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            record["failure_reason"] = "timeout"
            break

        req = Request(
            current_url,
            method="GET",
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/124.0.0.0 Safari/537.36"
                ),
                "Accept": "application/pdf,*/*;q=0.8",
                "Accept-Encoding": "identity",
                "Connection": "close",
            },
        )
        try:
            resp = opener.open(req, timeout=remaining)
        except HTTPError as exc:
            record["status"] = exc.code
            location = exc.headers.get("Location") if exc.headers is not None else None
            exc.close()
            if exc.code in (301, 302, 303, 307, 308):
                if not location:
                    record["failure_reason"] = "redirect_without_location"
                    break
                redirects += 1
                if redirects > MAX_REDIRECTS:
                    record["failure_reason"] = "too_many_redirects"
                    break
                current_url = urljoin(current_url, location)
                continue
            record["failure_reason"] = "http_%d" % exc.code
            break
        except Exception as exc:
            record["failure_reason"] = network_failure_reason(exc)
            break

        try:
            with resp:
                status = resp.getcode()
                record["status"] = status
                if status != 200:
                    record["failure_reason"] = "http_%d" % status
                    break

                expected_len = None
                content_length = resp.headers.get("Content-Length")
                if content_length is not None:
                    try:
                        expected_len = int(content_length.strip())
                    except ValueError:
                        record["failure_reason"] = "invalid_content_length"
                        break
                    if expected_len < 0:
                        record["failure_reason"] = "invalid_content_length"
                        break
                    if expected_len > MAX_BYTES:
                        record["failure_reason"] = "size_limit_exceeded"
                        break

                reader = getattr(resp, "read1", resp.read)
                body = bytearray()
                digest = hashlib.sha256()
                total = 0
                read_failure = None
                complete = False
                too_big = False

                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        read_failure = "timeout"
                        break
                    set_read_timeout(resp, remaining)
                    try:
                        chunk = reader(65536)
                    except httpclient.IncompleteRead as exc:
                        partial = exc.partial or b""
                        if partial:
                            total += len(partial)
                            if total > MAX_BYTES:
                                too_big = True
                            else:
                                body.extend(partial)
                                digest.update(partial)
                        read_failure = "incomplete_response"
                        break
                    except (socket.timeout, TimeoutError):
                        read_failure = "timeout"
                        break
                    except (OSError, httpclient.HTTPException):
                        read_failure = "network_read_error"
                        break
                    if not chunk:
                        complete = True
                        break
                    total += len(chunk)
                    if total > MAX_BYTES:
                        too_big = True
                        break
                    body.extend(chunk)
                    digest.update(chunk)

                record["length"] = total
                record["sha256"] = digest.hexdigest() if total else None

                if read_failure is not None:
                    record["failure_reason"] = read_failure
                    break
                if too_big:
                    record["failure_reason"] = "size_limit_exceeded"
                    break
                if not complete:
                    record["failure_reason"] = "incomplete_response"
                    break
                if expected_len is not None and total != expected_len:
                    record["failure_reason"] = "content_length_mismatch"
                    break
                if len(body) < 4 or body[:4] != b"%PDF":
                    record["failure_reason"] = "not_pdf_magic"
                    break
                if not pdf_has_eof_marker(body):
                    record["failure_reason"] = "pdf_incomplete"
                    break

                try:
                    save_exclusive(os.path.join(BASE_DIR, output_name), body)
                except FileExistsError:
                    record["failure_reason"] = "output_exists"
                    break
                except OSError:
                    record["failure_reason"] = "write_error"
                    break
                break
        except Exception:
            if record["failure_reason"] is None:
                record["failure_reason"] = "unexpected_error"
            break

    return record


def main():
    opener = build_opener(NoRedirect())
    records = [fetch_one(REQUESTS[0][0], REQUESTS[0][1], opener)]
    time.sleep(MIN_GAP_SECONDS)
    records.append(fetch_one(REQUESTS[1][0], REQUESTS[1][1], opener))

    log_path = os.path.join(BASE_DIR, "log.json")
    payload = json.dumps(records, ensure_ascii=False, indent=2) + "\n"
    try:
        with open(log_path, "x", encoding="utf-8", newline="\n") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
    except OSError:
        print("log_write_failed", file=sys.stderr)
        return 2

    failed = [record["failure_reason"] for record in records if record["failure_reason"]]
    print(
        json.dumps(
            {"saved": len(records) - len(failed), "failures": failed},
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
