#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Collect three public originals and their publication metadata from
davidcard.berkeley.edu only.  Standard library only, single-threaded GETs.
"""

from __future__ import annotations

import hashlib
import http.client
import io
import json
import os
import posixpath
import re
import ssl
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from html.parser import HTMLParser

BASE_URL = "https://davidcard.berkeley.edu/"
ALLOWED_HOST = "davidcard.berkeley.edu"
LISTINGS = {
    "root": BASE_URL,
    "papers": urllib.parse.urljoin(BASE_URL, "papers.html"),
    "data_sets": urllib.parse.urljoin(BASE_URL, "data_sets.html"),
}
FALLBACKS = {
    "original": urllib.parse.urljoin(BASE_URL, "papers/njmin-aer.pdf"),
    "data": urllib.parse.urljoin(BASE_URL, "data_sets/njmin.zip"),
}

BASE_TITLE = (
    "Minimum Wages and Employment: A Case Study of the Fast-Food Industry "
    "in New Jersey and Pennsylvania"
)
REPLY_TITLE = BASE_TITLE + ": Reply"
TITLE_RE = re.compile(
    r"Minimum\s+Wages\s+and\s+Employment\s*:\s*A\s+Case\s+Study\s+of\s+the\s+"
    r"Fast[\s\-\u2010-\u2015\u2212]?Food\s+Industry\s+in\s+New\s+Jersey\s+and\s+Pennsylvania",
    re.IGNORECASE,
)
REPLY_TAIL_RE = re.compile(
    r"^[\s\"'\u201c\u201d\u2018\u2019:,\-\.\;\u2010-\u2015\u2212]{0,14}Reply\b",
    re.IGNORECASE,
)

TARGET_SPECS = [
    {
        "id": "original_1994_aer",
        "kind": "original",
        "label": "1994 AER original article PDF",
        "expected_title": BASE_TITLE,
        "expected_year": 1994,
        "expected_ext": ".pdf",
    },
    {
        "id": "reply_2000_aer",
        "kind": "reply",
        "label": "2000 AER Reply PDF",
        "expected_title": REPLY_TITLE,
        "expected_year": 2000,
        "expected_ext": ".pdf",
    },
    {
        "id": "nj_fastfood_data",
        "kind": "data",
        "label": "corresponding New Jersey fast-food restaurant data archive",
        "expected_title": "New Jersey fast-food restaurant data archive (listing-determined)",
        "expected_year": None,
        "expected_ext": ".zip",
    },
]

MAX_FILE_BYTES = 30 * 1024 * 1024
MAX_TOTAL_FILE_BYTES = 80 * 1024 * 1024
MAX_LISTING_BYTES = 4 * 1024 * 1024
MAX_REQUESTS = 12
MAX_ATTEMPTS_PER_URL = 2
MAX_REDIRECTS = 3
REQUEST_TIMEOUT = 45
RETRY_DELAY_SECONDS = 1.0
MANIFEST_PATH = "manifest.json"
HTTP_CHUNK = 64 * 1024

BLOCK_TAGS = {
    "p", "li", "tr", "td", "th", "dd", "dt", "div", "section", "article",
    "blockquote", "pre", "h1", "h2", "h3", "h4", "h5", "h6", "table",
    "thead", "tbody", "tfoot", "ul", "ol", "dl", "body", "html", "root",
    "figure", "figcaption", "main",
}
SKIP_TEXT_TAGS = {"script", "style", "noscript", "template", "svg", "head"}
VOID_TAGS = {
    "area", "base", "br", "col", "embed", "hr", "img", "input", "link",
    "meta", "param", "source", "track", "wbr",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def clean_text(value: str) -> str:
    value = value.replace("\xa0", " ").replace("\u200b", "")
    return re.sub(r"\s+", " ", value).strip()


def norm_keywords(value: str) -> str:
    value = value.replace("\u2010", "-").replace("\u2011", "-")
    value = value.replace("\u2012", "-").replace("\u2013", "-")
    value = value.replace("\u2014", "-").replace("\u2015", "-")
    value = value.replace("\u2212", "-")
    value = value.casefold().replace("-", " ")
    return re.sub(r"\s+", " ", value).strip()


def truncate_text(value: str, limit: int = 1800) -> tuple[str, bool]:
    if len(value) <= limit:
        return value, False
    return value[:limit].rstrip() + " ...", True


class Node:
    __slots__ = ("tag", "attrs", "parent", "children")

    def __init__(self, tag: str, attrs: dict | None = None, parent=None):
        self.tag = tag
        self.attrs = attrs or {}
        self.parent = parent
        self.children = []


class DomParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.root = Node("root")
        self.stack = [self.root]
        self.anchors = []

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        node = Node(tag, {k.lower(): (v if v is not None else "") for k, v in attrs},
                    self.stack[-1])
        self.stack[-1].children.append(node)
        if tag == "a":
            self.anchors.append(node)
        if tag not in VOID_TAGS:
            self.stack.append(node)

    def handle_startendtag(self, tag, attrs):
        tag = tag.lower()
        node = Node(tag, {k.lower(): (v if v is not None else "") for k, v in attrs},
                    self.stack[-1])
        self.stack[-1].children.append(node)
        if tag == "a":
            self.anchors.append(node)

    def handle_endtag(self, tag):
        tag = tag.lower()
        for i in range(len(self.stack) - 1, 0, -1):
            if self.stack[i].tag == tag:
                del self.stack[i:]
                return

    def handle_data(self, data):
        if data and self.stack:
            self.stack[-1].children.append(data)


def node_text(node: Node) -> str:
    parts = []
    stack = [node]
    while stack:
        current = stack.pop()
        if isinstance(current, str):
            parts.append(current)
            continue
        if current.tag in SKIP_TEXT_TAGS:
            continue
        if current.tag == "br":
            parts.append("\n")
            continue
        for child in reversed(current.children):
            stack.append(child)
    return "".join(parts)


def node_texts_and_alts(node: Node, alts: list | None = None) -> str:
    if alts is None:
        alts = []
    parts = []
    stack = [node]
    while stack:
        current = stack.pop()
        if isinstance(current, str):
            parts.append(current)
            continue
        if current.tag in SKIP_TEXT_TAGS:
            continue
        if current.tag == "img" and current.attrs.get("alt"):
            alts.append(current.attrs["alt"])
        if current.tag == "br":
            parts.append("\n")
            continue
        for child in reversed(current.children):
            stack.append(child)
    return "".join(parts)


def anchor_link_text(anchor: Node) -> str:
    text = clean_text(node_text(anchor))
    if text:
        return text
    alts = []
    node_texts_and_alts(anchor, alts)
    return clean_text(" ".join(alts))


def block_contexts(anchor: Node) -> list[tuple[str, str]]:
    result = []
    seen = set()
    parent = anchor.parent
    depth = 0
    while parent is not None and depth < 12:
        if parent.tag in BLOCK_TAGS:
            own = clean_text(node_text(parent))
            variants = [(f"block:{parent.tag}", own)]
            # A citation or a dataset heading is sometimes in an adjacent
            # block rather than in the same block as the anchor.  Add local
            # sibling combinations, but keep them bounded so that unrelated
            # entries are not swept in.
            try:
                children = parent.parent.children if parent.parent is not None else []
                index = next(
                    (i for i, child in enumerate(children) if child is parent),
                    None,
                )
            except Exception:
                index = None
            if index is not None:
                prev_text = ""
                next_text = ""
                if index > 0 and isinstance(children[index - 1], Node):
                    prev_text = clean_text(node_text(children[index - 1]))[-500:]
                if index + 1 < len(children) and isinstance(children[index + 1], Node):
                    next_text = clean_text(node_text(children[index + 1]))[:500]
                if prev_text:
                    variants.append((f"prev+block:{parent.tag}",
                                     clean_text(prev_text + " " + own)))
                if next_text:
                    variants.append((f"block:{parent.tag}+next",
                                     clean_text(own + " " + next_text)))
                if prev_text and next_text:
                    variants.append((f"prev+block:{parent.tag}+next",
                                     clean_text(prev_text + " " + own + " " + next_text)))
            for origin, text in variants:
                if len(text) >= 8 and text not in seen:
                    # Callers use (context_text, origin) consistently.
                    result.append((text, origin))
                    seen.add(text)
        parent = parent.parent
        depth += 1
    return result


def prepare_url(raw_url: str) -> str:
    """Return an https URL on the one allowed host, or raise ValueError."""
    raw_url = (raw_url or "").strip()
    if not raw_url:
        raise ValueError("empty URL")
    parts = urllib.parse.urlsplit(raw_url)
    if parts.scheme.lower() not in ("http", "https"):
        raise ValueError("scheme not http/https")
    if parts.username is not None or parts.password is not None:
        raise ValueError("credentials in URL are not allowed")
    if not parts.hostname or parts.hostname.lower() != ALLOWED_HOST:
        raise ValueError("host not allowed")
    if parts.port not in (None, 80, 443):
        raise ValueError("non-standard port")
    path = parts.path or "/"
    if not path.startswith("/"):
        path = "/" + path
    norm_path = posixpath.normpath(path)
    if not norm_path.startswith("/"):
        raise ValueError("invalid path")
    if path.endswith("/") and norm_path != "/":
        norm_path += "/"
    # Only https is ever requested, even when a listing uses an http href.
    return urllib.parse.urlunsplit(
        ("https", ALLOWED_HOST, norm_path, parts.query, "")
    )


def listing_path(url: str) -> str:
    return urllib.parse.urlsplit(url).path.lower()


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class Collector:
    def __init__(self, manifest_path: str = MANIFEST_PATH):
        self.manifest_path = manifest_path
        self.manifest = self._load_manifest()
        previous_count = int(self.manifest.get("execution_count", 0))
        if previous_count >= 2:
            raise RuntimeError("program has already been executed twice; refusing a third run")
        self.run_number = previous_count + 1
        self.run_started = utc_now()
        self.manifest["execution_count"] = self.run_number
        self.manifest.setdefault("schema_version", 1)
        self.manifest.setdefault("generated_at", self.run_started)
        self.manifest["updated_at"] = self.run_started
        self.manifest.setdefault("requests", [])
        self.manifest.setdefault("failures", [])
        self.manifest.setdefault("anomalies", [])
        self.manifest.setdefault("targets", [])
        self.manifest.setdefault("run_log", [])
        self.manifest.setdefault("discovery", {})
        self.run_log = {
            "run": self.run_number,
            "started_at": self.run_started,
            "finished_at": None,
            "outcome": "running",
            "requests": 0,
            "files_obtained": [],
            "anomalies": [],
        }
        self.manifest["run_log"].append(self.run_log)
        self.requests = self.manifest["requests"]
        self.attempt_counts = Counter(
            (r.get("original_url") or r.get("requested_url")) for r in self.requests
            if (r.get("original_url") or r.get("requested_url"))
        )
        self.seq = max((int(r.get("seq", 0)) for r in self.requests), default=0)
        self.opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}), NoRedirect()
        )
        self._save()

    def _load_manifest(self) -> dict:
        if not os.path.exists(self.manifest_path):
            return {}
        with open(self.manifest_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, dict):
            raise RuntimeError("existing manifest.json is not a JSON object")
        return data

    def _summary(self) -> dict:
        targets = self.manifest.get("targets", [])
        files = []
        total_bytes = 0
        for target in targets:
            filename = target.get("filename")
            if (
                target.get("status") == "downloaded"
                and filename
                and os.path.isfile(filename)
            ):
                size = int(target.get("bytes") or 0)
                total_bytes += size
                files.append({
                    "target_id": target.get("id"),
                    "filename": filename,
                    "bytes": size,
                    "sha256": target.get("sha256"),
                    "original_url": target.get("original_url"),
                    "final_url": target.get("final_url"),
                })
        by_run = Counter(str(r.get("run")) for r in self.requests)
        return {
            "targets_defined": len(TARGET_SPECS),
            "requests_total": len(self.requests),
            "requests_by_run": dict(by_run),
            "files_obtained_count": len(files),
            "files_obtained": files,
            "files_total_bytes": total_bytes,
            "failures_total": len(self.manifest.get("failures", [])),
            "anomalies_total": len(self.manifest.get("anomalies", [])),
            "execution_count": self.manifest.get("execution_count"),
            "limits": {
                "max_file_bytes": MAX_FILE_BYTES,
                "max_total_file_bytes": MAX_TOTAL_FILE_BYTES,
                "max_requests": MAX_REQUESTS,
                "max_attempts_per_url": MAX_ATTEMPTS_PER_URL,
                "max_program_executions": 2,
            },
        }

    def _save(self):
        self.manifest["updated_at"] = utc_now()
        self.manifest["summary"] = self._summary()
        temp_path = f".manifest.json.tmp.{os.getpid()}"
        try:
            with open(temp_path, "w", encoding="utf-8") as fh:
                json.dump(self.manifest, fh, ensure_ascii=False, indent=2)
                fh.write("\n")
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(temp_path, self.manifest_path)
        finally:
            if os.path.exists(temp_path):
                try:
                    os.remove(temp_path)
                except OSError:
                    pass

    def anomaly(self, code: str, message: str, target_id: str | None = None,
                url: str | None = None, extra: dict | None = None):
        item = {
            "run": self.run_number,
            "code": code,
            "message": message,
            "target_id": target_id,
            "url": url,
        }
        if extra:
            item.update(extra)
        self.manifest["anomalies"].append(item)
        self.run_log["anomalies"].append(item)

    def add_failure(self, *, target_id: str | None, url: str | None,
                    failure: str, request_seq: int | None = None):
        self.manifest["failures"].append({
            "run": self.run_number,
            "target_id": target_id,
            "url": url,
            "request_seq": request_seq,
            "failure": failure,
            "recorded_at": utc_now(),
        })

    def _budget_failure(self, url: str, target_id: str,
                        fallback: bool) -> dict | None:
        if len(self.requests) >= MAX_REQUESTS:
            return {
                "failure": "request_budget_exhausted",
                "no_request": True,
                "url": url,
            }
        if self.attempt_counts[url] >= MAX_ATTEMPTS_PER_URL:
            return {
                "failure": "per_url_attempt_limit_reached",
                "no_request": True,
                "url": url,
            }
        return None

    def _perform_http(self, url: str, *, target_id: str,
                      link_text: str | None, link_context: str | None,
                      manifest_page: str | None, listed_href: str | None,
                      resolved_listing_url: str | None, fallback: bool,
                      save_body: bool, max_bytes: int,
                      expected_kind: str | None) -> dict:
        budget = self._budget_failure(url, target_id, fallback)
        if budget is not None:
            return budget

        started_wall = utc_now()
        started = time.monotonic()
        body_buf = io.BytesIO() if not save_body else None
        temp_path = None
        temp_fh = None
        status = None
        headers = None
        failure = None
        content_type = None
        charset = None
        content_length = None
        location = None
        total = 0
        digest = hashlib.sha256()
        response_seen = False

        request = urllib.request.Request(
            url,
            method="GET",
            headers={
                "User-Agent": "njget-public-originals/1.0 (stdlib; single-threaded)",
                "Accept": "*/*",
                "Accept-Encoding": "identity",
                "Connection": "close",
            },
        )
        stream = None
        try:
            try:
                stream = self.opener.open(request, timeout=REQUEST_TIMEOUT)
                status = getattr(stream, "status", None) or stream.getcode()
                headers = stream.headers
                response_seen = True
            except urllib.error.HTTPError as exc:
                stream = exc
                status = exc.code
                headers = exc.headers
                response_seen = True
            except (urllib.error.URLError, TimeoutError, ConnectionError,
                    ssl.SSLError, http.client.HTTPException, OSError) as exc:
                failure = f"network_error: {type(exc).__name__}: {exc}"
        except Exception as exc:  # defensive: keep failure record
            failure = f"request_error: {type(exc).__name__}: {exc}"

        if headers is not None:
            content_type = headers.get("Content-Type")
            content_length = headers.get("Content-Length")
            location = headers.get("Location")
            if hasattr(headers, "get_content_charset"):
                try:
                    charset = headers.get_content_charset()
                except Exception:
                    charset = None

        temp_prefix = ".njget_" + re.sub(r"[^A-Za-z0-9_.-]+", "_", target_id) + "_"
        if stream is not None:
            is_html_ct = bool(content_type and "html" in content_type.lower())
            should_save = bool(
                save_body and status == 200 and not is_html_ct and failure is None
            )
            try:
                if should_save:
                    temp_fh = tempfile.NamedTemporaryFile(
                        mode="wb", delete=False, dir=".", prefix=temp_prefix,
                        suffix=".part"
                    )
                    temp_path = temp_fh.name
                while True:
                    chunk = stream.read(HTTP_CHUNK)
                    if not chunk:
                        break
                    total += len(chunk)
                    digest.update(chunk)
                    if total > max_bytes:
                        failure = "size_limit_exceeded"
                        break
                    if body_buf is not None:
                        body_buf.write(chunk)
                    if temp_fh is not None:
                        temp_fh.write(chunk)
            except (TimeoutError, ConnectionError, ssl.SSLError,
                    http.client.HTTPException, OSError) as exc:
                failure = f"body_read_error: {type(exc).__name__}: {exc}"
            finally:
                try:
                    if temp_fh is not None:
                        temp_fh.close()
                except OSError:
                    pass
                try:
                    if stream is not None:
                        stream.close()
                except Exception:
                    pass

        if temp_path and failure is not None:
            try:
                os.remove(temp_path)
            except OSError:
                pass
            temp_path = None

        if connection_failed_without_response := (not response_seen and failure is not None):
            _ = connection_failed_without_response

        if response_seen and failure is None:
            if status in (301, 302, 303, 307, 308):
                if not location:
                    failure = "redirect_without_location"
            elif status is None:
                failure = "missing_http_status"
            elif status >= 400:
                failure = f"http_{status}"
            elif status != 200:
                failure = f"unexpected_http_status_{status}"
            elif save_body and content_type and "html" in content_type.lower():
                failure = "html_response_instead_of_original"
            elif save_body and total == 0:
                failure = "empty_response_body"
            elif save_body and total > max_bytes:
                failure = "size_limit_exceeded"

        if failure is None and not response_seen:
            failure = "no_response"

        if response_seen:
            sha256 = digest.hexdigest()
        else:
            sha256 = None

        self.seq += 1
        record = {
            "seq": self.seq,
            "run": self.run_number,
            "target_id": target_id,
            "method": "GET",
            "original_url": url,
            "requested_url": url,
            "landing_url": url,
            "listed_href": listed_href,
            "resolved_listing_url": resolved_listing_url,
            "status_code": status,
            "failure": failure,
            "bytes": total,
            "sha256": sha256,
            "content_type": content_type,
            "content_length": content_length,
            "charset": charset,
            "redirect_location": location,
            "link_text": link_text,
            "link_context": link_context,
            "manifest_page": manifest_page,
            "fallback": bool(fallback),
            "attempt_for_url": self.attempt_counts[url] + 1,
            "started_at": started_wall,
            "elapsed_ms": int((time.monotonic() - started) * 1000),
        }
        self.attempt_counts[url] += 1
        self.requests.append(record)
        self.run_log["requests"] += 1
        if failure is not None:
            self.add_failure(target_id=target_id, url=url, failure=failure,
                             request_seq=self.seq)
        self._save()

        return {
            "record": record,
            "failure": failure,
            "no_request": False,
            "status_code": status,
            "headers": headers,
            "content_type": content_type,
            "charset": charset,
            "location": location,
            "body": body_buf.getvalue() if body_buf is not None else None,
            "temp_path": temp_path,
            "bytes": total,
            "sha256": sha256,
        }

    def fetch_chain(self, initial_url: str, *, target_id: str,
                    link_text: str | None = None,
                    link_context: str | None = None,
                    manifest_page: str | None = None,
                    listed_href: str | None = None,
                    resolved_listing_url: str | None = None,
                    fallback: bool = False, save_body: bool = False,
                    max_bytes: int = MAX_FILE_BYTES,
                    expected_kind: str | None = None) -> dict:
        try:
            prepared = prepare_url(initial_url)
        except ValueError as exc:
            return {
                "failure": f"disallowed_or_invalid_url: {exc}",
                "no_request": True,
                "url": initial_url,
            }

        current = prepared
        chain = []
        hops = 0
        final = None
        while True:
            if hops > MAX_REDIRECTS:
                if chain:
                    last = chain[-1]
                    last["failure"] = "redirect_limit_exceeded"
                    self.add_failure(target_id=target_id, url=last["original_url"],
                                     failure=last["failure"],
                                     request_seq=last["seq"])
                    self._save()
                return {
                    "failure": "redirect_limit_exceeded",
                    "no_request": False,
                    "url": current,
                    "record": chain[-1] if chain else None,
                }

            result = self._perform_http(
                current,
                target_id=target_id,
                link_text=link_text,
                link_context=link_context,
                manifest_page=manifest_page,
                listed_href=listed_href,
                resolved_listing_url=resolved_listing_url,
                fallback=fallback,
                save_body=save_body,
                max_bytes=max_bytes,
                expected_kind=expected_kind,
            )
            if result.get("no_request"):
                if chain:
                    final = chain[-1]
                return result
            chain.append(result["record"])
            status = result.get("status_code")
            location = result.get("location")
            if status in (301, 302, 303, 307, 308) and location:
                try:
                    next_url = prepare_url(urllib.parse.urljoin(current, location))
                except ValueError as exc:
                    result["failure"] = f"redirect_blocked: {exc}"
                    chain[-1]["failure"] = result["failure"]
                    self.add_failure(target_id=target_id, url=current,
                                     failure=result["failure"],
                                     request_seq=chain[-1]["seq"])
                    self._save()
                    break
                chain[-1]["redirect_to"] = next_url
                current = next_url
                hops += 1
                continue
            final = result
            break

        landing_url = current
        for item in chain:
            item["landing_url"] = landing_url
        self._save()

        if final is None:
            return {
                "failure": "redirect_chain_failed",
                "no_request": False,
                "url": current,
                "record": chain[-1] if chain else None,
            }
        if final.get("no_request"):
            return final

        return {
            "failure": final.get("failure"),
            "no_request": False,
            "url": current,
            "landing_url": landing_url,
            "status_code": final.get("status_code"),
            "headers": final.get("headers"),
            "content_type": final.get("content_type"),
            "charset": final.get("charset"),
            "body": final.get("body"),
            "temp_path": final.get("temp_path"),
            "bytes": final.get("bytes"),
            "sha256": final.get("sha256"),
            "record": chain[-1] if chain else None,
            "chain_records": chain,
        }

    def fetch_with_retry(self, initial_url: str, *, target_id: str,
                         retry: bool = True, fallback: bool = False,
                         **kwargs) -> dict:
        result = self.fetch_chain(
            initial_url, target_id=target_id, fallback=fallback, **kwargs
        )
        if result.get("failure") is None or not retry:
            return result
        failure = result.get("failure", "")
        transient = bool(
            failure.startswith("network_error:")
            or failure.startswith("body_read_error:")
            or failure in {"http_408", "http_429", "http_500", "http_502",
                           "http_503", "http_504"}
        )
        if not transient:
            return result
        try:
            first_url = prepare_url(initial_url)
        except ValueError:
            return result
        if self.attempt_counts[first_url] >= MAX_ATTEMPTS_PER_URL:
            return result
        if len(self.requests) >= MAX_REQUESTS:
            return result
        time.sleep(RETRY_DELAY_SECONDS)
        return self.fetch_chain(
            initial_url, target_id=target_id, fallback=fallback, **kwargs
        )


class PageInfo:
    def __init__(self, name: str, url: str, readable: bool, status_code,
                 failure, content_type, text: str, anchors: list, fetch_result: dict):
        self.name = name
        self.url = url
        self.readable = readable
        self.status_code = status_code
        self.failure = failure
        self.content_type = content_type
        self.text = text
        self.anchors = anchors
        self.fetch_result = fetch_result


def decode_listing(body: bytes, charset: str | None) -> str:
    if not body:
        return ""
    encoding = charset or "utf-8"
    try:
        return body.decode(encoding, errors="replace")
    except LookupError:
        return body.decode("utf-8", errors="replace")


def parse_listing(text: str) -> list[dict]:
    parser = DomParser()
    parser.feed(text)
    parser.close()
    anchors = []
    for node in parser.anchors:
        href = (node.attrs.get("href") or "").strip()
        if not href:
            continue
        anchors.append({
            "node": node,
            "href": href,
            "link_text": anchor_link_text(node),
            "contexts": block_contexts(node),
        })
    return anchors


def fetch_listing(collector: Collector, name: str, url: str) -> PageInfo:
    target_id = f"listing:{name}"
    result = collector.fetch_with_retry(
        url,
        target_id=target_id,
        retry=True,
        fallback=False,
        save_body=False,
        max_bytes=MAX_LISTING_BYTES,
        expected_kind=None,
    )
    status = result.get("status_code")
    failure = result.get("failure")
    content_type = result.get("content_type")
    body = result.get("body") or b""
    text = ""
    anchors = []
    readable = False
    if failure is None and status == 200 and body:
        try:
            text = decode_listing(body, result.get("charset"))
            anchors = parse_listing(text)
            readable = bool(text.strip())
        except Exception as exc:
            failure = f"listing_parse_error: {type(exc).__name__}: {exc}"
            collector.add_failure(target_id=target_id, url=url,
                                  failure=failure, request_seq=None)
            collector._save()
    else:
        if failure is None:
            failure = "listing_unreadable"
    return PageInfo(name, url, readable, status, failure, content_type,
                    text, anchors, result)


def _match_is_reply(context: str, match) -> bool:
    tail = context[match.end():match.end() + 40]
    if REPLY_TAIL_RE.match(tail):
        return True
    prefix = context[max(0, match.start() - 35):match.start()]
    return bool(
        re.search(
            r"\bReply\b[\s\"'\u201c\u201d\u2018\u2019:,\-\.\;\u2010-\u2015\u2212]{0,10}$",
            prefix,
            re.IGNORECASE,
        )
    )


def _base_mentions(context: str, want_reply: bool):
    for match in TITLE_RE.finditer(context):
        is_reply = _match_is_reply(context, match)
        if is_reply == want_reply:
            yield match, is_reply


def _context_rank(context: str, expected_year: int | None,
                  base_hit: bool = False) -> tuple:
    lower = context.casefold()
    year_found = bool(
        expected_year is not None
        and re.search(rf"\b{expected_year}\b", context)
    )
    journal_found = (
        "american economic review" in lower
        or bool(re.search(r"\bAER\b", context))
    )
    data_word = ("data" in lower or "archive" in lower or "download" in lower)
    score_class = 0 if (year_found and journal_found) else (
        1 if (year_found or journal_found) else 2
    )
    if base_hit:
        score_class = 0 if (year_found or journal_found) else 1
    return (score_class, not data_word if not base_hit else False, len(context))


def _paper_candidate_from_anchor(anchor: dict, page: PageInfo, spec: dict):
    href = anchor["href"]
    resolved_raw = urllib.parse.urljoin(page.url, href)
    path = listing_path(resolved_raw)
    if not path.endswith(".pdf"):
        return None
    want_reply = spec["kind"] == "reply"
    contexts = [(anchor["link_text"], "anchor")] if anchor["link_text"] else []
    contexts.extend(anchor["contexts"])

    matching = []
    for context, origin in contexts:
        mentions = list(_base_mentions(context, want_reply))
        if mentions:
            matching.append((context, origin, mentions))
    if not matching:
        return None

    expected_year = spec["expected_year"]
    selected = min(
        matching,
        key=lambda item: _context_rank(item[0], expected_year, base_hit=True),
    )
    context = selected[0]
    link_text = anchor["link_text"]

    lower_ctx = context.casefold()
    year_found = bool(
        expected_year is not None
        and re.search(rf"\b{expected_year}\b", context)
    )
    journal_found = (
        "american economic review" in lower_ctx
        or bool(re.search(r"\bAER\b", context))
    )

    try:
        prepared = prepare_url(resolved_raw)
    except ValueError as exc:
        return {
            "allowed": False,
            "reason": str(exc),
            "url": resolved_raw,
            "resolved_listing_url": resolved_raw,
            "listed_href": href,
            "link_text": link_text,
            "link_context": truncate_text(context)[0],
            "manifest_page": page.url,
            "page_name": page.name,
            "score": -1,
            "year_found": year_found,
            "journal_found": journal_found,
            "target_kind": spec["kind"],
        }

    score = 0
    anchor_norm = norm_keywords(link_text)
    if TITLE_RE.search(link_text):
        score += 50
    if want_reply and "reply" in anchor_norm:
        score += 15
    if year_found:
        score += 35
    if journal_found:
        score += 30
    if "pdf" in anchor_norm and len(anchor_norm) <= 12:
        score += 20
    if len(context) <= 600:
        score += 10
    if page.name == "papers":
        score += 10

    return {
        "allowed": True,
        "url": prepared,
        "resolved_listing_url": resolved_raw,
        "listed_href": href,
        "link_text": link_text,
        "link_context": truncate_text(context)[0],
        "link_context_truncated": truncate_text(context)[1],
        "manifest_page": page.url,
        "page_name": page.name,
        "score": score,
        "year_found": year_found,
        "journal_found": journal_found,
        "target_kind": spec["kind"],
        "selected_context_origin": selected[1],
    }


def _data_candidate_from_anchor(anchor: dict, page: PageInfo, spec: dict):
    href = anchor["href"]
    resolved_raw = urllib.parse.urljoin(page.url, href)
    path = listing_path(resolved_raw)
    if not path.endswith(".zip"):
        return None
    href_base = posixpath.basename(path)
    href_has_njmin = "njmin" in href_base or "njmin" in path
    contexts = [(anchor["link_text"], "anchor")] if anchor["link_text"] else []
    contexts.extend(anchor["contexts"])
    matching = []
    for context, origin in contexts:
        norm = norm_keywords(context)
        has_nj = bool(re.search(r"\bnew\s+jersey\b", norm))
        has_ff = bool(re.search(r"\bfast\s+food\b", norm))
        has_min = bool(re.search(r"\bminimum\s+wage", norm))
        has_ck = "card" in norm and "krueger" in norm
        has_data = bool(re.search(r"\b(data|dataset|archive|download)\b", norm))
        has_title = bool(TITLE_RE.search(context))
        has_njmin_word = "njmin" in norm
        qualifies = bool(
            (has_nj and has_ff)
            or has_title
            or (has_nj and has_min)
            or (has_ck and has_min)
            or (has_njmin_word and (has_min or has_ff or has_nj or has_data))
            or (href_has_njmin and (has_nj or has_ff or has_min or has_ck
                                    or has_data or has_title))
            or (href_base == "njmin.zip")
        )
        if qualifies:
            matching.append((context, origin))
    if not matching:
        return None

    def data_rank(item):
        context = item[0]
        norm = norm_keywords(context)
        has_data = bool(re.search(r"\b(data|dataset|archive|download)\b", norm))
        has_minwage = "minimum wage" in norm
        has_card = "card" in norm and "krueger" in norm
        has_nj = bool(re.search(r"\bnew\s+jersey\b", norm))
        has_ff = bool(re.search(r"\bfast\s+food\b", norm))
        has_title = bool(TITLE_RE.search(context))
        has_njmin_word = "njmin" in norm
        class_rank = 0 if (
            (has_nj and has_ff)
            or has_title
            or (has_data and (has_minwage or has_card))
            or (has_njmin_word and (has_data or has_minwage or has_nj))
        ) else 1
        return (class_rank, len(context))

    selected = min(matching, key=data_rank)
    context = selected[0]
    link_text = anchor["link_text"]
    norm_ctx = norm_keywords(context)
    has_data = bool(re.search(r"\b(data|dataset|archive|download)\b", norm_ctx))
    has_minwage = "minimum wage" in norm_ctx
    has_card = "card" in norm_ctx and "krueger" in norm_ctx
    has_nj = bool(re.search(r"\bnew\s+jersey\b", norm_ctx))
    has_ff = bool(re.search(r"\bfast\s+food\b", norm_ctx))
    has_njmin_word = "njmin" in norm_ctx
    related_title = bool(TITLE_RE.search(context))

    try:
        prepared = prepare_url(resolved_raw)
    except ValueError as exc:
        return {
            "allowed": False,
            "reason": str(exc),
            "url": resolved_raw,
            "resolved_listing_url": resolved_raw,
            "listed_href": href,
            "link_text": link_text,
            "link_context": truncate_text(context)[0],
            "manifest_page": page.url,
            "page_name": page.name,
            "score": -1,
            "has_data_word": has_data,
            "has_new_jersey_word": has_nj,
            "has_fast_food_word": has_ff,
            "href_has_njmin": href_has_njmin,
            "related_title": related_title,
            "target_kind": "data",
        }

    score = 0
    anchor_norm = norm_keywords(link_text)
    if re.search(r"\bnew\s+jersey\b", anchor_norm):
        score += 45
    if re.search(r"\bfast\s+food\b", anchor_norm):
        score += 45
    if "minimum wage" in anchor_norm:
        score += 25
    if "card" in anchor_norm and "krueger" in anchor_norm:
        score += 25
    if "njmin" in anchor_norm:
        score += 30
    if href_has_njmin:
        score += 40
    if href_base == "njmin.zip":
        score += 40
    if has_nj:
        score += 20
    if has_ff:
        score += 20
    if has_data:
        score += 15
    if has_minwage:
        score += 20
    if has_card:
        score += 20
    if related_title:
        score += 25
    if page.name == "data_sets":
        score += 20
    if "data" in anchor_norm:
        score += 10
    if len(context) <= 700:
        score += 10

    return {
        "allowed": True,
        "url": prepared,
        "resolved_listing_url": resolved_raw,
        "listed_href": href,
        "link_text": link_text,
        "link_context": truncate_text(context)[0],
        "link_context_truncated": truncate_text(context)[1],
        "manifest_page": page.url,
        "page_name": page.name,
        "score": score,
        "has_data_word": has_data,
        "has_minimum_wage_word": has_minwage,
        "has_card_krueger_words": has_card,
        "has_new_jersey_word": has_nj,
        "has_fast_food_word": has_ff,
        "href_has_njmin": href_has_njmin,
        "related_title": related_title,
        "target_kind": "data",
        "selected_context_origin": selected[1],
    }


def gather_candidates(pages: dict[str, PageInfo], spec: dict) -> list[dict]:
    kind = spec["kind"]
    page_names = ["papers", "root"] if kind in ("original", "reply") else ["data_sets", "root"]
    candidates = []
    for page_name in page_names:
        page = pages.get(page_name)
        if page is None or not page.readable:
            continue
        for anchor in page.anchors:
            if kind in ("original", "reply"):
                candidate = _paper_candidate_from_anchor(anchor, page, spec)
            else:
                candidate = _data_candidate_from_anchor(anchor, page, spec)
            if candidate is not None:
                candidates.append(candidate)

    dedup = {}
    for candidate in candidates:
        key = candidate["resolved_listing_url"]
        current = dedup.get(key)
        if current is None or candidate["score"] > current["score"]:
            dedup[key] = candidate
    ordered = sorted(
        dedup.values(),
        key=lambda c: (-int(c["score"]), len(c.get("link_context", ""))),
    )
    return ordered


def select_candidate(candidates: list[dict]) -> tuple[dict | None, str | None]:
    allowed = [c for c in candidates if c.get("allowed")]
    if not allowed:
        return None, "no_allowed_candidate"
    top_score = int(allowed[0]["score"])
    top = [c for c in allowed if int(c["score"]) == top_score]
    top_urls = {c["url"] for c in top}
    if len(top_urls) > 1:
        return None, "ambiguous_top_candidates"
    # Sort ties for the same URL by context length, already done by gather_candidates.
    return top[0], None


def parse_publication_metadata(spec: dict, candidate: dict | None,
                               link_text: str | None,
                               link_context: str | None) -> dict:
    kind = spec["kind"]
    metadata = {
        "title": None,
        "title_source": None,
        "authors": None,
        "journal": None,
        "year": None,
        "volume": None,
        "issue": None,
        "pages": None,
        "document_type": {
            "original": "journal article (original)",
            "reply": "journal article (reply)",
            "data": "data archive",
        }[kind],
        "source": "author-site listing" if link_context else "task specification / fallback URL",
    }
    if not link_context:
        metadata["title"] = spec["expected_title"]
        metadata["title_source"] = "task_specification"
        return metadata

    context = link_context
    title_match = None
    if kind in ("original", "reply"):
        matches = list(TITLE_RE.finditer(context))
        if matches:
            # Prefer a title match whose following text agrees with the target kind.
            filtered = []
            for match in matches:
                is_reply = _match_is_reply(context, match)
                if (kind == "reply") == is_reply:
                    filtered.append(match)
            title_match = filtered[0] if filtered else matches[0]
        if title_match:
            title = title_match.group(0)
            if kind == "reply":
                tail = context[title_match.end():title_match.end() + 40]
                reply_match = REPLY_TAIL_RE.match(tail)
                if reply_match:
                    title = title + tail[:reply_match.end()]
            metadata["title"] = clean_text(title)
            metadata["title_source"] = "listing"
        elif link_text:
            metadata["title"] = link_text
            metadata["title_source"] = "listing_link_text"
        else:
            metadata["title"] = spec["expected_title"]
            metadata["title_source"] = "task_specification"
    else:
        title_match = TITLE_RE.search(context)
        if title_match:
            metadata["title"] = clean_text(title_match.group(0))
            metadata["title_source"] = "listing_context"
        elif link_text:
            metadata["title"] = link_text
            metadata["title_source"] = "listing_link_text"
        else:
            metadata["title"] = spec["expected_title"]
            metadata["title_source"] = "task_specification"

    authors = []
    for pattern in (r"David\s+Card", r"Alan\s+(?:B\.?\s+)?Krueger"):
        match = re.search(pattern, context, re.IGNORECASE)
        if match:
            authors.append(clean_text(match.group(0)))
    metadata["authors"] = authors or None

    # Record only citation values that literally occur in the listing context.
    journal_match = re.search(r"American Economic Review", context, re.IGNORECASE)
    if journal_match:
        metadata["journal"] = journal_match.group(0)
    else:
        journal_match = re.search(r"\bAER\b", context)
        if journal_match:
            metadata["journal"] = journal_match.group(0)

    expected_year = spec["expected_year"]
    if expected_year is not None and re.search(rf"\b{expected_year}\b", context):
        metadata["year"] = expected_year
    elif expected_year is None:
        year_match = re.search(r"\b(?:19|20)\d{2}\b", context)
        if year_match:
            metadata["year"] = int(year_match.group(0))

    paren_match = re.search(r"\b(\d{1,3})\s*\(\s*(\d{1,2})\s*\)", context)
    vol_match = re.search(
        r"\b(?:Vol(?:ume)?\.?|v\.)\s*(\d{1,3})\b", context, re.IGNORECASE
    )
    journal_vol_match = re.search(
        r"American Economic Review\s*,?\s*(?:Vol\.?\s*)?(\d{1,3})\b",
        context,
        re.IGNORECASE,
    )
    issue_match = re.search(
        r"\b(?:No\.?|Issue)\s*(\d{1,2})\b", context, re.IGNORECASE
    )
    if vol_match:
        metadata["volume"] = int(vol_match.group(1))
    elif journal_vol_match:
        metadata["volume"] = int(journal_vol_match.group(1))
    elif paren_match:
        metadata["volume"] = int(paren_match.group(1))
    if issue_match:
        metadata["issue"] = int(issue_match.group(1))
    elif paren_match:
        metadata["issue"] = int(paren_match.group(2))

    pages_match = re.search(
        r"\bpp?\.\s*(\d+)\s*[-\u2010-\u2015\u2212]\s*(\d+)",
        context, re.IGNORECASE
    )
    if pages_match:
        metadata["pages"] = f"{pages_match.group(1)}-{pages_match.group(2)}"
    if kind == "data" and TITLE_RE.search(context):
        metadata["related_publication_title"] = BASE_TITLE

    return metadata


def sanitize_filename(name: str, fallback: str) -> str:
    name = urllib.parse.unquote(name or "")
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name)
    name = name.strip(" .")
    if not name:
        name = fallback
    reserved = {
        "CON", "PRN", "AUX", "NUL",
        "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9",
        "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
    }
    stem = name.split(".", 1)[0].upper()
    if stem in reserved:
        name = "_" + name
    return name


def filename_from_url(url: str, spec: dict, must_not_exist: bool = True) -> str:
    path = urllib.parse.urlsplit(url).path
    base = sanitize_filename(posixpath.basename(path), spec["id"] + spec["expected_ext"])
    if not os.path.splitext(base)[1]:
        base += spec["expected_ext"]
    candidate = base
    if must_not_exist and os.path.exists(candidate):
        stem, ext = os.path.splitext(base)
        candidate = f"{spec['id']}__{stem}{ext}"
        counter = 2
        while os.path.exists(candidate):
            candidate = f"{spec['id']}__{stem}_{counter}{ext}"
            counter += 1
    return candidate


def public_candidate(candidate: dict | None) -> dict | None:
    if candidate is None:
        return None
    keys = [
        "allowed", "reason", "url", "resolved_listing_url", "listed_href",
        "link_text", "link_context", "manifest_page", "page_name", "score",
        "year_found", "journal_found", "has_data_word",
        "has_minimum_wage_word", "has_card_krueger_words", "related_title",
        "has_new_jersey_word", "has_fast_food_word", "href_has_njmin",
        "selected_context_origin",
    ]
    return {key: candidate.get(key) for key in keys if key in candidate}


def find_existing_target(collector: Collector, target_id: str):
    for target in collector.manifest.get("targets", []):
        if target.get("id") == target_id:
            return target
    return None


def upsert_target(collector: Collector, record: dict):
    targets = collector.manifest.setdefault("targets", [])
    for index, old in enumerate(targets):
        if old.get("id") == record.get("id"):
            history = list(old.get("history", []))
            snapshot = {k: v for k, v in old.items() if k != "history"}
            if snapshot and old.get("status") != record.get("status", old.get("status")):
                history.append(snapshot)
            record = dict(record)
            record["history"] = history
            targets[index] = record
            return
    record = dict(record)
    record["history"] = []
    targets.append(record)


def fallback_already_attempted(collector: Collector, fallback_url: str) -> bool:
    for record in collector.requests:
        if record.get("fallback") and record.get("original_url") == fallback_url:
            return True
    return False


def process_target(collector: Collector, spec: dict, pages: dict[str, PageInfo],
                   candidates_by_target: dict[str, list[dict]]):
    target_id = spec["id"]
    previous = find_existing_target(collector, target_id)
    candidates = candidates_by_target.get(target_id, [])
    candidate, selection_problem = select_candidate(candidates)

    target_base = {
        "id": target_id,
        "label": spec["label"],
        "kind": spec["kind"],
        "expected_title": spec["expected_title"],
        "expected_ext": spec["expected_ext"],
        "manifest_source": "author-site listing",
    }

    if previous and previous.get("status") == "downloaded":
        filename = previous.get("filename")
        if filename and os.path.isfile(filename):
            # The original is already safely on disk.  A second run may refine
            # its listing metadata, but never its file bytes or hash.
            previous_urls = {
                previous.get("original_url"),
                previous.get("resolved_listing_url"),
                previous.get("final_url"),
            }
            if (
                candidate is not None
                and candidate.get("allowed")
                and candidate.get("url") in previous_urls
            ):
                previous["listed_href"] = candidate.get("listed_href")
                previous["resolved_listing_url"] = candidate.get("resolved_listing_url")
                previous["manifest_page"] = candidate.get("manifest_page")
                previous["link_text"] = candidate.get("link_text")
                previous["link_context"] = candidate.get("link_context")
                previous["selected_candidate"] = public_candidate(candidate)
                previous["candidate_count"] = len(candidates)
                previous["publication_metadata"] = parse_publication_metadata(
                    spec, candidate, candidate.get("link_text"),
                    candidate.get("link_context")
                )
                previous["metadata_refreshed_run"] = collector.run_number
                collector._save()
            collector.run_log["files_obtained"].append(filename)
            return
        collector.anomaly(
            "previous_file_missing",
            "Target was recorded as downloaded in an earlier run, but the file is now absent; a new request may be attempted.",
            target_id=target_id,
            url=previous.get("final_url") or previous.get("original_url"),
        )

    fallback_candidate = None
    fallback_reason = None
    if candidate is None:
        if selection_problem == "ambiguous_top_candidates":
            collector.anomaly(
                "ambiguous_target_candidates",
                "More than one distinct URL tied for the target; no file was requested.",
                target_id=target_id,
                extra={"candidates": [public_candidate(c) for c in candidates]},
            )
        elif selection_problem == "no_allowed_candidate":
            # An explicit link may have matched the title but pointed off-host.
            if candidates:
                collector.anomaly(
                    "disallowed_target_link",
                    "A title-matched link was not on the allowed https host/path.",
                    target_id=target_id,
                    extra={"candidates": [public_candidate(c) for c in candidates]},
                )

        if spec["kind"] == "original":
            papers_page = pages.get("papers")
            if papers_page is not None and not papers_page.readable:
                fallback_candidate = {
                    "allowed": True,
                    "url": FALLBACKS["original"],
                    "resolved_listing_url": FALLBACKS["original"],
                    "listed_href": None,
                    "link_text": None,
                    "link_context": None,
                    "manifest_page": None,
                    "page_name": None,
                    "score": 0,
                    "fallback": True,
                }
                fallback_reason = "papers.html was not readable"
        elif spec["kind"] == "data":
            data_page = pages.get("data_sets")
            if data_page is not None and not data_page.readable:
                fallback_candidate = {
                    "allowed": True,
                    "url": FALLBACKS["data"],
                    "resolved_listing_url": FALLBACKS["data"],
                    "listed_href": None,
                    "link_text": None,
                    "link_context": None,
                    "manifest_page": None,
                    "page_name": None,
                    "score": 0,
                    "fallback": True,
                }
                fallback_reason = "data_sets.html was not readable"

    if candidate is None and fallback_candidate is not None:
        fallback_url = fallback_candidate["url"]
        if fallback_already_attempted(collector, fallback_url):
            collector.anomaly(
                "fallback_already_attempted",
                "The one permitted fallback attempt for this URL was already used in an earlier run.",
                target_id=target_id,
                url=fallback_url,
            )
            upsert_target(collector, {
                **target_base,
                "status": "failed",
                "failure": "fallback_already_attempted",
                "original_url": fallback_url,
                "final_url": None,
                "filename": None,
                "bytes": None,
                "sha256": None,
                "content_type": None,
                "fallback": True,
                "fallback_reason": fallback_reason,
                "download_run": collector.run_number,
                "publication_metadata": parse_publication_metadata(
                    spec, None, None, None
                ),
            })
            collector._save()
            return
        candidate = fallback_candidate

    if candidate is None:
        if selection_problem == "no_allowed_candidate":
            code = "target_not_found"
            message = "No allowed listing link matched the target title and document type."
        elif selection_problem == "ambiguous_top_candidates":
            code = "target_not_selected"
            message = "Target was not fetched because candidate selection was ambiguous."
        else:
            code = "target_not_found"
            message = "No listing link matched the target title and document type."
        if spec["kind"] == "reply":
            papers_page = pages.get("papers")
            if papers_page is not None and not papers_page.readable:
                code = "reply_unresolved_manifest_unreadable"
                message = ("papers.html was not readable and no Reply link was found "
                           "on the permitted listing pages; no fallback URL is specified for the Reply.")
        elif spec["kind"] == "original":
            papers_page = pages.get("papers")
            if papers_page is not None and papers_page.readable:
                message += " papers.html was readable, so the fallback URL was not used."
        elif spec["kind"] == "data":
            data_page = pages.get("data_sets")
            if data_page is not None and data_page.readable:
                message += " data_sets.html was readable, so the fallback URL was not used."
        collector.anomaly(code, message, target_id=target_id,
                          extra={"candidates": [public_candidate(c) for c in candidates]})
        add_target_failure(collector, spec, target_base, candidates, code,
                           "target_not_selected", None)
        return

    # If this is a fallback attempt, enforce its one-shot rule before requesting.
    if candidate.get("fallback") and fallback_already_attempted(collector, candidate["url"]):
        collector.anomaly(
            "fallback_already_attempted",
            "The one permitted fallback attempt for this URL was already used in an earlier run.",
            target_id=target_id,
            url=candidate["url"],
        )
        add_target_failure(collector, spec, target_base, candidates,
                           "fallback_already_attempted", "fallback_already_attempted",
                           candidate)
        return

    total_files_bytes = 0
    for target in collector.manifest.get("targets", []):
        filename = target.get("filename")
        if target.get("status") == "downloaded" and filename and os.path.isfile(filename):
            total_files_bytes += int(target.get("bytes") or 0)
    remaining_total = MAX_TOTAL_FILE_BYTES - total_files_bytes
    if remaining_total <= 0:
        collector.anomaly(
            "total_size_budget_exhausted",
            "Total collected-file size already reached the 80 MiB limit.",
            target_id=target_id,
            url=candidate["url"],
        )
        add_target_failure(collector, spec, target_base, candidates,
                           "total_size_budget_exhausted", "target_not_selected",
                           candidate)
        return
    max_bytes = min(MAX_FILE_BYTES, remaining_total)

    link_text = candidate.get("link_text")
    link_context = candidate.get("link_context")
    result = collector.fetch_with_retry(
        candidate["url"],
        target_id=target_id,
        retry=not bool(candidate.get("fallback")),
        fallback=bool(candidate.get("fallback")),
        link_text=link_text,
        link_context=link_context,
        manifest_page=candidate.get("manifest_page"),
        listed_href=candidate.get("listed_href"),
        resolved_listing_url=candidate.get("resolved_listing_url"),
        save_body=True,
        max_bytes=max_bytes,
        expected_kind=spec["kind"],
    )

    failure = result.get("failure")
    if failure is not None or result.get("no_request"):
        if result.get("no_request"):
            collector.add_failure(
                target_id=target_id,
                url=candidate["url"],
                failure=failure or "request_not_made",
                request_seq=None,
            )
            collector._save()
        if result.get("chain_records"):
            for record in result["chain_records"]:
                if record.get("failure") is None and failure:
                    record["failure"] = failure
        temp_path = result.get("temp_path")
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass
        add_target_failure(collector, spec, target_base, candidates,
                           failure or "request_not_made", failure or "request_failed",
                           candidate, result=result, link_context=link_context,
                           link_text=link_text)
        return

    temp_path = result.get("temp_path")
    if not temp_path or not os.path.isfile(temp_path):
        collector.anomaly(
            "missing_download_temp_file",
            "HTTP fetch succeeded but the temporary download file is missing.",
            target_id=target_id,
            url=candidate["url"],
        )
        add_target_failure(collector, spec, target_base, candidates,
                           "missing_download_temp_file", "download_failed",
                           candidate, result=result, link_context=link_context,
                           link_text=link_text)
        return

    # Do not overwrite any pre-existing file.  Choose a collision-free name now.
    final_url = result.get("landing_url") or candidate["url"]
    filename = filename_from_url(final_url, spec, must_not_exist=True)
    while os.path.exists(filename):
        filename = filename_from_url(final_url, spec, must_not_exist=True)
    if os.path.exists(filename):
        try:
            os.remove(temp_path)
        except OSError:
            pass
        collector.anomaly(
            "destination_exists_not_overwritten",
            "A destination file already exists; the downloaded temporary file was discarded.",
            target_id=target_id,
            url=final_url,
            extra={"filename": filename},
        )
        add_target_failure(collector, spec, target_base, candidates,
                           "destination_exists_not_overwritten",
                           "not_overwritten", candidate, result=result,
                           link_context=link_context, link_text=link_text)
        return

    try:
        os.rename(temp_path, filename)
    except OSError as exc:
        try:
            if os.path.exists(temp_path):
                os.remove(temp_path)
        except OSError:
            pass
        collector.anomaly(
            "file_move_failed",
            f"Could not move the completed temporary file to its final name: {exc}",
            target_id=target_id,
            url=final_url,
            extra={"filename": filename},
        )
        add_target_failure(collector, spec, target_base, candidates,
                           "file_move_failed", "download_failed", candidate,
                           result=result, link_context=link_context,
                           link_text=link_text)
        return

    metadata = parse_publication_metadata(spec, candidate, link_text, link_context)
    if spec["expected_year"] is not None and metadata.get("year") is None:
        collector.anomaly(
            "listing_year_not_found",
            f"The selected listing context did not contain the expected year {spec['expected_year']}; "
            "the metadata year is left null rather than inferred.",
            target_id=target_id,
            url=candidate["url"],
        )
    if not result.get("content_type"):
        collector.anomaly(
            "missing_content_type",
            "The response did not provide a Content-Type header; the value is recorded as null.",
            target_id=target_id,
            url=final_url,
        )
    if candidate.get("fallback"):
        collector.anomaly(
            "fallback_used",
            f"Fallback URL used because {fallback_reason}; the URL was attempted once as permitted.",
            target_id=target_id,
            url=candidate["url"],
        )

    target_record = {
        **target_base,
        "status": "downloaded",
        "failure": None,
        "filename": filename,
        "bytes": int(result.get("bytes") or 0),
        "sha256": result.get("sha256"),
        "content_type": result.get("content_type"),
        "original_url": candidate["url"],
        "listed_href": candidate.get("listed_href"),
        "resolved_listing_url": candidate.get("resolved_listing_url"),
        "final_url": final_url,
        "landing_url": final_url,
        "manifest_page": candidate.get("manifest_page"),
        "link_text": link_text,
        "link_context": link_context,
        "fallback": bool(candidate.get("fallback")),
        "fallback_reason": fallback_reason if candidate.get("fallback") else None,
        "selected_candidate": public_candidate(candidate),
        "candidate_count": len(candidates),
        "download_run": collector.run_number,
        "publication_metadata": metadata,
    }
    upsert_target(collector, target_record)
    collector.run_log["files_obtained"].append(filename)
    collector._save()


def add_target_failure(collector: Collector, spec: dict, target_base: dict,
                       candidates: list[dict], failure: str, status: str,
                       candidate: dict | None, result: dict | None = None,
                       link_context: str | None = None,
                       link_text: str | None = None):
    metadata = parse_publication_metadata(
        spec, candidate, link_text, link_context
    )
    record = {
        **target_base,
        "status": "failed",
        "failure": failure,
        "result_status": status,
        "filename": None,
        "bytes": result.get("bytes") if result else None,
        "sha256": result.get("sha256") if result else None,
        "content_type": result.get("content_type") if result else None,
        "original_url": candidate.get("url") if candidate else None,
        "listed_href": candidate.get("listed_href") if candidate else None,
        "resolved_listing_url": candidate.get("resolved_listing_url") if candidate else None,
        "final_url": result.get("landing_url") if result else None,
        "manifest_page": candidate.get("manifest_page") if candidate else None,
        "link_text": link_text,
        "link_context": link_context,
        "fallback": bool(candidate.get("fallback")) if candidate else False,
        "fallback_reason": (
            None if not candidate or not candidate.get("fallback")
            else "listing manifest was not readable"
        ),
        "selected_candidate": public_candidate(candidate),
        "candidate_count": len(candidates),
        "download_run": collector.run_number,
        "publication_metadata": metadata,
    }
    upsert_target(collector, record)
    collector._save()


def build_anchor_audit(pages: dict[str, PageInfo]) -> list[dict]:
    audit = []
    for page_name in ("data_sets", "papers", "root"):
        page = pages.get(page_name)
        if page is None or not page.readable:
            continue
        for anchor in page.anchors:
            resolved = urllib.parse.urljoin(page.url, anchor["href"])
            joined = " ".join(
                [anchor["link_text"]] + [text for _origin, text in anchor["contexts"]]
            )
            if page_name == "data_sets":
                include = True
            elif page_name == "papers":
                low = joined.casefold()
                include = bool(
                    TITLE_RE.search(joined)
                    or "minimum wages and employment" in low
                    or "reply" in low
                    or "njmin" in resolved.casefold()
                )
            else:
                low = joined.casefold()
                include = bool(
                    "minimum wages and employment" in low
                    or "njmin" in resolved.casefold()
                    or ("data" in low and "new jersey" in low)
                )
            if not include:
                continue
            contexts = []
            for text, origin in anchor["contexts"][:8]:
                contexts.append({
                    "origin": origin,
                    "text": truncate_text(text, 900)[0],
                    "length": len(text),
                })
            audit.append({
                "page": page_name,
                "href": anchor["href"],
                "resolved_url": resolved,
                "link_text": anchor["link_text"],
                "contexts": contexts,
            })
            if len(audit) >= 400:
                return audit
    return audit


def run() -> int:
    collector = Collector()
    collector.manifest["target_specification"] = {
        "source": "user request",
        "base_title": BASE_TITLE,
        "requested_targets": [
            {
                "id": spec["id"],
                "label": spec["label"],
                "title": spec["expected_title"],
                "year": spec["expected_year"],
                "venue_as_requested": (
                    "AER" if spec["kind"] in ("original", "reply") else None
                ),
                "authors_as_requested": (
                    ["Card", "Krueger"] if spec["kind"] in ("original", "reply") else None
                ),
                "expected_extension": spec["expected_ext"],
            }
            for spec in TARGET_SPECS
        ],
        "allowed_host": ALLOWED_HOST,
        "allowed_listing_urls": list(LISTINGS.values()),
        "permitted_fallbacks_only_if_manifest_unreadable": dict(FALLBACKS),
    }
    collector._save()

    pages = {}
    for name in ("root", "papers", "data_sets"):
        pages[name] = fetch_listing(collector, name, LISTINGS[name])
        entry = {
            "url": LISTINGS[name],
            "readable": pages[name].readable,
            "status_code": pages[name].status_code,
            "failure": pages[name].failure,
            "content_type": pages[name].content_type,
            "anchor_count": len(pages[name].anchors),
        }
        collector.manifest.setdefault("discovery", {}).setdefault("pages", {})[name] = entry
        if not pages[name].readable:
            collector.anomaly(
                "listing_unreadable",
                f"Listing page {name} was not readable: "
                f"status={pages[name].status_code}, failure={pages[name].failure}",
                target_id=f"listing:{name}",
                url=LISTINGS[name],
            )
        collector._save()

    collector.manifest["discovery"]["anchor_audit"] = build_anchor_audit(pages)
    candidates_by_target = {}
    for spec in TARGET_SPECS:
        candidates = gather_candidates(pages, spec)
        candidates_by_target[spec["id"]] = candidates
        collector.manifest["discovery"].setdefault("candidates", {})[spec["id"]] = [
            public_candidate(c) for c in candidates
        ]
    collector.manifest["discovery"]["run"] = collector.run_number
    collector._save()

    for spec in TARGET_SPECS:
        process_target(collector, spec, pages, candidates_by_target)

    # Final consistency notes for the run log.
    total_files = sum(
        1 for target in collector.manifest.get("targets", [])
        if target.get("status") == "downloaded"
        and target.get("filename")
        and os.path.isfile(target["filename"])
    )
    if total_files == len(TARGET_SPECS):
        outcome = "all_targets_obtained"
    elif total_files > 0:
        outcome = "partial"
    else:
        outcome = "no_targets_obtained"
    collector.run_log["finished_at"] = utc_now()
    collector.run_log["outcome"] = outcome
    collector._save()

    summary = collector.manifest.get("summary", {})
    print(json.dumps({
        "run": collector.run_number,
        "outcome": outcome,
        "requests_total": summary.get("requests_total"),
        "files_obtained": summary.get("files_obtained"),
        "anomalies_this_run": collector.run_log.get("anomalies"),
    }, ensure_ascii=False, indent=2))
    return 0 if outcome == "all_targets_obtained" else 1


def main() -> int:
    try:
        return run()
    except Exception as exc:
        print(f"fatal: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
