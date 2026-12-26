#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GET-only, single-threaded stdlib fetch of the Regression Discontinuity chapter.

Allowed targets:
  * https://mixtape.scunning.com/06-regression_discontinuity
  * https://mixtape.scunning.com/ (only if the chapter URL is unavailable)

The script never executes or interprets page content.  It only records HTTP
metadata, saves the raw HTML bytes, and extracts the <title> plus same-site
anchor href values (used solely to find the fallback chapter URL).
"""

import hashlib
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from html.parser import HTMLParser
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

CHAPTER_URL = "https://mixtape.scunning.com/06-regression_discontinuity"
HOME_URL = "https://mixtape.scunning.com/"
ALLOWED_HOST = "mixtape.scunning.com"
MAX_REQUESTS = 5
MAX_BYTES = 12 * 1024 * 1024
TIMEOUT_SECONDS = 30
WORKDIR = os.path.dirname(os.path.abspath(__file__))

USER_AGENT = "rd-original-get/1.0 (stdlib; GET only)"


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


class TooLarge(Exception):
    def __init__(self, count):
        super().__init__("response body exceeds limit")
        self.count = count


class NoRedirect(HTTPRedirectHandler):
    """Return redirects to the caller so every hop is counted and recorded."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


OPENER = build_opener(NoRedirect())


class TitleAndLinksParser(HTMLParser):
    """Collect only the document title and anchor hrefs; ignore script bodies."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.in_title = False
        self.title_done = False
        self.skip_depth = 0
        self.title_parts = []
        self.links = []

    def handle_starttag(self, tag, attrs):
        name = tag.lower()
        if name in ("script", "style"):
            self.skip_depth += 1
            return
        if self.skip_depth:
            return
        if name == "title" and not self.title_done:
            self.in_title = True
        elif name == "a":
            for key, value in attrs:
                if key.lower() == "href" and value:
                    self.links.append(value)
                    break

    def handle_startendtag(self, tag, attrs):
        if tag.lower() == "a":
            for key, value in attrs:
                if key.lower() == "href" and value:
                    self.links.append(value)
                    break

    def handle_endtag(self, tag):
        name = tag.lower()
        if name in ("script", "style"):
            if self.skip_depth:
                self.skip_depth -= 1
            return
        if name == "title" and not self.skip_depth:
            if self.in_title:
                self.in_title = False
                if self.title_parts:
                    self.title_done = True

    def handle_data(self, data):
        if self.in_title and not self.skip_depth:
            self.title_parts.append(data)


def decode_body(body, headers):
    content_type = headers.get("Content-Type", "") if headers else ""
    charset = "utf-8"
    match = re.search(r"charset\s*=\s*[\"']?([A-Za-z0-9._-]+)", content_type, re.I)
    if match:
        charset = match.group(1)
    try:
        return body.decode(charset, errors="replace")
    except LookupError:
        return body.decode("utf-8", errors="replace")


def html_like(headers):
    content_type = (headers.get("Content-Type", "") if headers else "").lower()
    if not content_type:
        return True
    return "html" in content_type or "xml" in content_type


def parse_title(body, headers):
    if not body or not html_like(headers):
        return None
    parser = TitleAndLinksParser()
    try:
        parser.feed(decode_body(body, headers))
        parser.close()
    except Exception:
        return None
    title = " ".join("".join(parser.title_parts).split())
    return title or None


def parse_links(body, headers, base_url):
    if not body or not html_like(headers):
        return []
    parser = TitleAndLinksParser()
    try:
        parser.feed(decode_body(body, headers))
        parser.close()
    except Exception:
        return []
    links = []
    seen = set()
    for href in parser.links:
        absolute = urljoin(base_url, href.strip())
        if absolute in seen:
            continue
        seen.add(absolute)
        links.append(absolute)
    return links


def read_limited(response):
    chunks = []
    total = 0
    while True:
        chunk = response.read(65536)
        if not chunk:
            break
        total += len(chunk)
        if total > MAX_BYTES:
            raise TooLarge(total)
        chunks.append(chunk)
    return b"".join(chunks)


def one_get(url, seq):
    """Perform exactly one GET (no automatic redirects); always returns a record."""
    started_at = utc_now()
    start = time.perf_counter()
    rec = {
        "seq": seq,
        "method": "GET",
        "requested_url": url,
        "status": None,
        "landing_url": None,
        "final_landing_url": None,
        "bytes": 0,
        "sha256": None,
        "title": None,
        "started_at": started_at,
        "elapsed_ms": None,
        "exception": None,
    }
    rec["landing_url"] = url
    rec["final_landing_url"] = url
    body = None
    headers = None
    response = None
    try:
        req = Request(
            url,
            method="GET",
            headers={
                "User-Agent": USER_AGENT,
                "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.1",
                "Accept-Encoding": "identity",
                "Connection": "close",
            },
        )
        try:
            response = OPENER.open(req, timeout=TIMEOUT_SECONDS)
            status = getattr(response, "status", None)
            if status is None:
                status = response.getcode()
            headers = response.headers
        except HTTPError as exc:
            # Non-2xx responses (including non-followed 3xx) arrive here.
            response = exc
            status = exc.code
            headers = exc.headers
        rec["status"] = status
        rec["landing_url"] = url
        rec["final_landing_url"] = url
        location = headers.get("Location") if headers else None
        if location:
            rec["location"] = location
        try:
            body = read_limited(response)
        finally:
            try:
                response.close()
            except Exception:
                pass
        rec["bytes"] = len(body)
        rec["sha256"] = hashlib.sha256(body).hexdigest()
        rec["title"] = parse_title(body, headers)
    except TooLarge as exc:
        rec["bytes"] = exc.count
        rec["exception"] = "response body exceeds %d bytes (12 MiB) limit" % MAX_BYTES
    except URLError as exc:
        reason = getattr(exc, "reason", exc)
        rec["exception"] = "%s: %s" % (type(exc).__name__, reason)
    except Exception as exc:
        rec["exception"] = "%s: %s" % (type(exc).__name__, exc)
    finally:
        rec["elapsed_ms"] = round((time.perf_counter() - start) * 1000.0, 1)
        rec["finished_at"] = utc_now()
    return rec, body, headers


class Fetcher:
    def __init__(self):
        self.requests = []
        self.logical_results = []
        self.exceptions = []

    @property
    def remaining(self):
        return MAX_REQUESTS - len(self.requests)

    def fetch(self, requested_url, purpose):
        """Follow same-site HTTPS redirects manually and return a logical result."""
        started_at = utc_now()
        current = requested_url
        hops = []
        visited = set()
        body = None
        headers = None
        final_record = None
        exception = None

        while True:
            if len(self.requests) >= MAX_REQUESTS:
                exception = "request cap reached (%d)" % MAX_REQUESTS
                break
            if current in visited:
                exception = "redirect loop at %s" % current
                break
            visited.add(current)
            seq = len(self.requests) + 1
            rec, body, headers = one_get(current, seq)
            self.requests.append(rec)
            hops.append(rec)
            if rec["exception"]:
                exception = rec["exception"]
                break
            status = rec["status"]
            location = rec.get("location")
            if status in (301, 302, 303, 307, 308) and location:
                target = urljoin(current, location)
                rec["landing_url"] = target
                rec["final_landing_url"] = target
                parts = urlsplit(target)
                if parts.scheme.lower() != "https":
                    exception = "redirect target is not HTTPS: %s" % target
                    rec["exception"] = exception
                    break
                if (parts.hostname or "").lower() != ALLOWED_HOST:
                    exception = "redirect target leaves site: %s" % target
                    rec["exception"] = exception
                    break
                if len(self.requests) >= MAX_REQUESTS:
                    exception = "request cap reached (%d) before redirect target" % MAX_REQUESTS
                    break
                current = target
                continue
            final_record = rec
            break

        if final_record is not None:
            final_url = final_record["requested_url"]
        elif hops:
            final_url = hops[-1].get("landing_url") or hops[-1]["requested_url"]
        else:
            final_url = current
        if hops:
            for hop in hops:
                hop["final_landing_url"] = final_url
            if final_record is not None:
                final_record["landing_url"] = final_record["requested_url"]

        success = (
            exception is None
            and final_record is not None
            and final_record["status"] == 200
            and final_record["exception"] is None
            and body is not None
            and len(body) > 0
        )
        if not success and exception is None:
            if final_record is not None and final_record["status"] != 200:
                exception = "unexpected HTTP status %s" % final_record["status"]
            elif final_record is not None and (body is None or len(body) == 0):
                exception = "empty response body"
            else:
                exception = "request did not yield a usable response"
            if final_record is not None:
                final_record["exception"] = exception
        if exception and exception not in [self.exceptions]:
            if not any(exception == e for e in self.exceptions):
                self.exceptions.append(exception)
        if exception and final_record is not None and not final_record["exception"]:
            final_record["exception"] = exception
        if exception and final_record is None and hops and not hops[-1]["exception"]:
            hops[-1]["exception"] = exception

        result = {
            "purpose": purpose,
            "requested_url": requested_url,
            "final_landing_url": final_url,
            "status": final_record["status"] if final_record is not None else (
                hops[-1]["status"] if hops else None
            ),
            "success": success,
            "bytes": len(body) if body is not None else 0,
            "sha256": hashlib.sha256(body).hexdigest() if body is not None else None,
            "title": final_record["title"] if final_record is not None else None,
            "exception": exception,
            "request_seqs": [h["seq"] for h in hops],
            "started_at": started_at,
            "finished_at": utc_now(),
        }
        self.logical_results.append(result)
        return result, body, headers

    def note_exception(self, message):
        if message and not any(message == e for e in self.exceptions):
            self.exceptions.append(message)


def is_homepage_url(url):
    parts = urlsplit(url)
    return (
        parts.scheme.lower() == "https"
        and (parts.hostname or "").lower() == ALLOWED_HOST
        and parts.path in ("", "/")
        and not parts.query
    )


def same_site_https(url):
    parts = urlsplit(url)
    return (
        parts.scheme.lower() == "https"
        and (parts.hostname or "").lower() == ALLOWED_HOST
    )


def looks_like_rd_chapter(url):
    """URL-slug-only match; page text is never inspected for meaning."""
    path = urlsplit(url).path.lower()
    return bool(re.search(r"regression[-_]discontinuity", path))


def save_unique(filename, data):
    stem, ext = os.path.splitext(filename)
    index = 0
    while True:
        candidate = filename if index == 0 else "%s_retry%d%s" % (stem, index, ext)
        path = os.path.join(WORKDIR, candidate)
        try:
            with open(path, "xb") as handle:
                handle.write(data)
            return candidate, path
        except FileExistsError:
            index += 1
            if index > 50:
                raise RuntimeError("cannot find a free output filename for %s" % filename)


def write_json_unique(filename, payload):
    data = (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    return save_unique(filename, data)


def main():
    fetcher = Fetcher()
    artifacts = {"chapter": None, "homepage": None, "meta": None}
    homepage_body = None
    homepage_headers = None
    homepage_result = None
    chapter_result = None
    chapter_body = None
    chapter_headers = None

    # Step 1: try the exact allowed chapter URL first.
    direct_result, direct_body, direct_headers = fetcher.fetch(CHAPTER_URL, "chapter_direct")
    if direct_result["success"] and not is_homepage_url(direct_result["final_landing_url"]):
        chapter_result = direct_result
        chapter_body = direct_body
        chapter_headers = direct_headers
    else:
        if direct_result["success"] and is_homepage_url(direct_result["final_landing_url"]):
            # A redirect to the homepage is not the chapter; reuse that body as
            # homepage input while keeping the chapter attempt marked as failed.
            homepage_result = dict(direct_result)
            homepage_result["purpose"] = "homepage_via_chapter_redirect"
            homepage_result["exception"] = None
            homepage_body = direct_body
            homepage_headers = direct_headers
            direct_result["success"] = False
            direct_result["exception"] = (
                "chapter URL landed on the homepage instead of the chapter"
            )
            fetcher.note_exception(direct_result["exception"])
            fetcher.logical_results.append(homepage_result)
        elif direct_result["exception"] is None:
            direct_result["success"] = False
            direct_result["exception"] = "chapter URL unavailable"
            fetcher.note_exception(direct_result["exception"])

    # Step 2: if the chapter URL did not yield the chapter, read the homepage and
    # use only its actual same-site links that match the chapter's URL slug.
    if chapter_result is None:
        if homepage_body is None:
            if fetcher.remaining <= 0:
                fetcher.note_exception("request cap reached before homepage fetch")
            else:
                homepage_result, homepage_body, homepage_headers = fetcher.fetch(
                    HOME_URL, "homepage_fallback"
                )
                if not homepage_result["success"]:
                    fetcher.note_exception(
                        "homepage fetch failed: %s" % (homepage_result["exception"] or "unknown")
                    )

        if homepage_result is not None and homepage_result["success"] and homepage_body:
            saved_home, _ = save_unique("home.html", homepage_body)
            artifacts["homepage"] = {
                "file": saved_home,
                "requested_url": homepage_result["requested_url"],
                "final_landing_url": homepage_result["final_landing_url"],
                "status": homepage_result["status"],
                "bytes": homepage_result["bytes"],
                "sha256": homepage_result["sha256"],
                "title": homepage_result["title"],
            }
            all_links = parse_links(
                homepage_body, homepage_headers, homepage_result["final_landing_url"]
            )
            candidates = []
            for link in all_links:
                if same_site_https(link) and looks_like_rd_chapter(link):
                    normalized = link.split("#", 1)[0]
                    if normalized not in candidates:
                        candidates.append(normalized)
            if not candidates:
                fetcher.note_exception(
                    "no same-site regression-discontinuity chapter link found on homepage"
                )
            else:
                for candidate in candidates:
                    if fetcher.remaining <= 0:
                        fetcher.note_exception(
                            "request cap reached before fallback chapter fetch"
                        )
                        break
                    result, body, headers = fetcher.fetch(candidate, "chapter_from_homepage")
                    if result["success"] and is_homepage_url(result["final_landing_url"]):
                        result["success"] = False
                        result["exception"] = (
                            "homepage link for the chapter landed on the homepage"
                        )
                        fetcher.note_exception(result["exception"])
                    if result["success"] and not is_homepage_url(result["final_landing_url"]):
                        chapter_result = result
                        chapter_body = body
                        chapter_headers = headers
                        break
        else:
            if homepage_body is None:
                fetcher.note_exception("homepage unavailable; cannot resolve chapter fallback")

    # Step 3: save the chapter original only when it was actually obtained.
    if chapter_result is not None and chapter_body is not None:
        saved_rd, _ = save_unique("rd.html", chapter_body)
        artifacts["chapter"] = {
            "file": saved_rd,
            "requested_url": chapter_result["requested_url"],
            "final_landing_url": chapter_result["final_landing_url"],
            "status": chapter_result["status"],
            "bytes": chapter_result["bytes"],
            "sha256": chapter_result["sha256"],
            "title": chapter_result["title"],
        }
    else:
        fetcher.note_exception("no chapter original was saved")

    meta = {
        "task": "GET-only original retrieval of the Regression Discontinuity chapter",
        "generated_at": utc_now(),
        "allowed_urls": [CHAPTER_URL, HOME_URL],
        "limits": {
            "max_requests": MAX_REQUESTS,
            "max_bytes_per_file": MAX_BYTES,
            "timeout_seconds_per_request": TIMEOUT_SECONDS,
            "single_threaded": True,
            "stdlib_only": True,
        },
        "request_count": len(fetcher.requests),
        "requests": fetcher.requests,
        "logical_results": fetcher.logical_results,
        "artifacts": artifacts,
        "exceptions": fetcher.exceptions,
        "success": chapter_result is not None,
    }
    meta_name, _ = write_json_unique("meta.json", meta)

    print("chapter_file=%s" % (artifacts["chapter"]["file"] if artifacts["chapter"] else "none"))
    print("homepage_file=%s" % (artifacts["homepage"]["file"] if artifacts["homepage"] else "none"))
    print("meta_file=%s" % meta_name)
    for rec in fetcher.requests:
        print(
            "GET #%d %s -> status=%s land=%s bytes=%s title=%r exception=%s"
            % (
                rec["seq"],
                rec["requested_url"],
                rec["status"],
                rec["final_landing_url"],
                rec["bytes"],
                ascii(rec["title"]),
                rec["exception"],
            )
        )
    for exc in fetcher.exceptions:
        print("exception: %s" % exc)
    print("request_count=%d" % len(fetcher.requests))
    return 0 if chapter_result is not None else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        # Last-resort record; normal failures are recorded in meta.json by main().
        sys.stderr.write("fatal: %s: %s\n" % (type(exc).__name__, exc))
        sys.exit(2)
