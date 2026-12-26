#!/usr/bin/env python3
"""Single-threaded, standard-library fetch of hansen_dwi.dta with bounded I/O."""

import hashlib
import json
import os
import tempfile
import time
from datetime import datetime, timezone
from urllib.error import HTTPError
from urllib.parse import urlsplit, urljoin
from urllib.request import HTTPRedirectHandler, Request, build_opener


PRIMARY_URL = (
    "https://github.com/scunning1975/causal-inference-class/"
    "raw/master/hansen_dwi.dta"
)
FALLBACK_URL = (
    "https://raw.githubusercontent.com/scunning1975/causal-inference-class/"
    "master/hansen_dwi.dta"
)
ALLOWED_URLS = frozenset((PRIMARY_URL, FALLBACK_URL))

OUTPUT_FILE = "hansen_dwi.dta"
INFO_FILE = "data_info.json"

MAX_BYTES = 64 * 1024 * 1024
MAX_REQUESTS = 4
MAX_RUNTIME_SECONDS = 420.0
SOCKET_TIMEOUT_SECONDS = 30.0
CHUNK_SIZE = 64 * 1024


class FetchError(Exception):
    """A controlled fetch or validation failure."""


def utc_now():
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


def is_allowed_url(url):
    if url not in ALLOWED_URLS:
        return False
    try:
        parsed = urlsplit(url)
    except ValueError:
        return False
    return (
        parsed.scheme == "https"
        and parsed.hostname in ("github.com", "raw.githubusercontent.com")
        and parsed.port in (None, 443)
        and parsed.username is None
        and parsed.password is None
        and not parsed.query
        and not parsed.fragment
    )


class RecordingRedirectHandler(HTTPRedirectHandler):
    """Allow redirects only between the two exact permitted HTTPS URLs."""

    def __init__(self, context, counter):
        super().__init__()
        self.context = context
        self.counter = counter

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        source = self.context["requests"][-1] if self.context["requests"] else None
        if source is not None and source["url"] == req.full_url:
            source["status"] = int(code)
            source["utc"] = utc_now()

        target = urljoin(req.full_url, newurl)
        if not is_allowed_url(target):
            raise FetchError(
                "redirect blocked: HTTP %s to disallowed URL %s" % (code, target)
            )
        if self.counter["requests"] >= MAX_REQUESTS:
            raise FetchError("request limit reached before following redirect")

        new_request = super().redirect_request(
            req, fp, code, msg, headers, target
        )
        if new_request is None:
            raise FetchError("redirect was not permitted for this request")

        self.counter["requests"] += 1
        self.context["requests"].append(
            {
                "url": target,
                "status": None,
                "bytes": 0,
                "sha256": None,
                "utc": None,
                "error": None,
            }
        )
        return new_request


def is_stata_dta(head):
    if head.startswith(b"<stata_dta>"):
        return True
    # Pre-117 Stata formats begin with the one-byte release number 113..116.
    return bool(head) and 113 <= head[0] <= 116


def invalid_content_error(head):
    stripped = head.lstrip(b"\xef\xbb\xbf \t\r\n").lower()
    html_prefixes = (
        b"<!doctype html",
        b"<html",
        b"<head",
        b"<body",
        b"<title",
        b"<h1",
        b"<?xml",
        b"<error",
    )
    if stripped.startswith(html_prefixes):
        return "response is HTML or an error page, not a Stata .dta file"
    return "response is not a Stata .dta file"


def request_record(url):
    return {
        "url": url,
        "status": None,
        "bytes": 0,
        "sha256": None,
        "utc": None,
        "error": None,
    }


def run_attempt(candidate_url, attempts, counter, deadline):
    context = {"requests": []}
    attempt = {
        "requested_url": candidate_url,
        "url": candidate_url,
        "status": None,
        "bytes": 0,
        "sha256": None,
        "utc": None,
        "error": None,
        "requests": context["requests"],
    }
    attempts.append(attempt)

    temp_path = None
    total = 0
    digest = hashlib.sha256()
    head = b""
    last = None
    expected_length = None

    try:
        context["requests"].append(request_record(candidate_url))
        counter["requests"] += 1

        opener = build_opener(RecordingRedirectHandler(context, counter))
        request = Request(
            candidate_url,
            headers={
                "Accept": "application/octet-stream",
                "User-Agent": "fetch-data-once/1.0",
            },
            method="GET",
        )
        response = opener.open(request, timeout=SOCKET_TIMEOUT_SECONDS)

        with response:
            last = context["requests"][-1]
            status = getattr(response, "status", None)
            if status is None:
                status = response.getcode()
            try:
                status = int(status)
            except (TypeError, ValueError):
                raise FetchError("invalid HTTP status from server")
            last["status"] = status
            last["utc"] = utc_now()

            if status != 200:
                raise FetchError("unexpected HTTP status %s" % status)

            content_type = (response.headers.get("Content-Type") or "")
            media_type = content_type.split(";", 1)[0].strip().lower()
            if media_type in ("text/html", "application/xhtml+xml"):
                raise FetchError(
                    "unexpected HTML content type: %s" % content_type
                )

            content_length = response.headers.get("Content-Length")
            if content_length is not None:
                try:
                    expected_length = int(content_length)
                except ValueError:
                    raise FetchError("invalid Content-Length header")
                if expected_length < 0 or expected_length > MAX_BYTES:
                    raise FetchError(
                        "Content-Length %s exceeds %s-byte limit or is invalid"
                        % (expected_length, MAX_BYTES)
                    )

            fd, temp_path = tempfile.mkstemp(
                prefix=".hansen_dwi.", suffix=".part", dir="."
            )
            with os.fdopen(fd, "wb") as output:
                while True:
                    if time.monotonic() > deadline:
                        raise FetchError(
                            "overall runtime limit exceeded during download"
                        )
                    chunk = response.read(CHUNK_SIZE)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > MAX_BYTES:
                        raise FetchError(
                            "response exceeds %s-byte limit" % MAX_BYTES
                        )
                    if len(head) < 4096:
                        head += chunk[: 4096 - len(head)]
                    digest.update(chunk)
                    output.write(chunk)
                output.flush()
                os.fsync(output.fileno())

            last["bytes"] = total
            last["sha256"] = digest.hexdigest()
            last["utc"] = utc_now()

        if total == 0:
            raise FetchError("empty response")
        if expected_length is not None and total != expected_length:
            raise FetchError(
                "Content-Length mismatch: expected %s, received %s"
                % (expected_length, total)
            )
        if not is_stata_dta(head):
            raise FetchError(invalid_content_error(head))
        if os.path.lexists(OUTPUT_FILE):
            raise FetchError(
                "refusing to overwrite existing %s" % OUTPUT_FILE
            )

        os.rename(temp_path, OUTPUT_FILE)
        temp_path = None

        last["error"] = None
        attempt.update(
            {
                "url": last["url"],
                "status": last["status"],
                "bytes": total,
                "sha256": digest.hexdigest(),
                "utc": utc_now(),
                "error": None,
            }
        )
        return True, {"bytes": total, "sha256": digest.hexdigest()}

    except HTTPError as exc:
        last = context["requests"][-1] if context["requests"] else None
        message = "HTTP %s: %s" % (exc.code, exc.reason)
        if last is not None:
            last["status"] = int(exc.code)
            last["utc"] = utc_now()
            last["bytes"] = total
            last["sha256"] = digest.hexdigest() if total else None
            last["error"] = message
        attempt.update(
            {
                "url": last["url"] if last is not None else candidate_url,
                "status": int(exc.code),
                "bytes": total,
                "sha256": digest.hexdigest() if total else None,
                "utc": utc_now(),
                "error": message,
            }
        )
        try:
            exc.close()
        except Exception:
            pass
        return False, None

    except FetchError as exc:
        last = context["requests"][-1] if context["requests"] else None
        message = str(exc)
        if last is not None:
            if last["utc"] is None:
                last["utc"] = utc_now()
            last["bytes"] = total
            last["sha256"] = digest.hexdigest() if total else None
            last["error"] = message
        attempt.update(
            {
                "url": last["url"] if last is not None else candidate_url,
                "status": last["status"] if last is not None else None,
                "bytes": total,
                "sha256": digest.hexdigest() if total else None,
                "utc": utc_now(),
                "error": message,
            }
        )
        return False, None

    except Exception as exc:
        last = context["requests"][-1] if context["requests"] else None
        message = "%s: %s" % (type(exc).__name__, exc)
        if last is not None:
            if last["utc"] is None:
                last["utc"] = utc_now()
            last["bytes"] = total
            last["sha256"] = digest.hexdigest() if total else None
            last["error"] = message
        attempt.update(
            {
                "url": last["url"] if last is not None else candidate_url,
                "status": last["status"] if last is not None else None,
                "bytes": total,
                "sha256": digest.hexdigest() if total else None,
                "utc": utc_now(),
                "error": message,
            }
        )
        return False, None

    finally:
        if temp_path is not None:
            try:
                os.unlink(temp_path)
            except OSError:
                pass


def write_info(summary):
    fd, temp_path = tempfile.mkstemp(
        prefix=".data_info.", suffix=".part", dir="."
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as output:
            json.dump(summary, output, ensure_ascii=False, indent=2)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        os.replace(temp_path, INFO_FILE)
        temp_path = None
    finally:
        if temp_path is not None:
            try:
                os.unlink(temp_path)
            except OSError:
                pass


def main():
    if os.path.lexists(OUTPUT_FILE):
        print("REFUSED existing %s; no request made" % OUTPUT_FILE)
        return 3

    deadline = time.monotonic() + MAX_RUNTIME_SECONDS
    attempts = []
    counter = {"requests": 0}
    success = False
    result = None

    for candidate_url in (PRIMARY_URL, FALLBACK_URL):
        if time.monotonic() >= deadline:
            break
        if counter["requests"] >= MAX_REQUESTS:
            break
        ok, stats = run_attempt(candidate_url, attempts, counter, deadline)
        if ok:
            success = True
            result = stats
            break

    summary = {
        "file": OUTPUT_FILE,
        "success": success,
        "utc": utc_now(),
        "request_count": counter["requests"],
        "bytes": result["bytes"] if result is not None else 0,
        "sha256": result["sha256"] if result is not None else None,
        "attempts": attempts,
    }
    write_info(summary)

    if success:
        print(
            "SUCCESS %s bytes=%s sha256=%s"
            % (OUTPUT_FILE, result["bytes"], result["sha256"])
        )
        return 0
    print("FAILURE %s requests=%s" % (OUTPUT_FILE, counter["requests"]))
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
