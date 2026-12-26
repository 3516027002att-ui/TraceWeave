#!/usr/bin/env python3
"""Fetch fixed-commit files for the public all-MiniLM-L6-v2 ONNX model."""

import hashlib
import http.client
import json
import re
import socket
import ssl
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from urllib.parse import urljoin, urlsplit


MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
HF_BASE = "https://huggingface.co"
API_URL = f"{HF_BASE}/api/models/{MODEL_ID}"
REPO_BASE = f"{HF_BASE}/{MODEL_ID}"

CHUNK = 1024 * 1024
MAX_FILE = 120 * 1024 * 1024
MAX_TOTAL = 140 * 1024 * 1024
MAX_METADATA = 2 * 1024 * 1024
REQUEST_TIMEOUT = 90.0
TOTAL_DEADLINE = 18 * 60.0
MAX_REDIRECTS = 12

FILES = (
    ("tokenizer.json", "tokenizer.json"),
    ("config.json", "config.json"),
    ("1_Pooling/config.json", "pooling.json"),
    ("README.md", "README.md"),
    ("modules.json", "modules.json"),
    ("sentence_bert_config.json", "sentence_bert_config.json"),
    ("onnx/model.onnx", "model.onnx"),
)

REDIRECT_CODES = (301, 302, 303, 307, 308)
SHA_RE = re.compile(r"[0-9a-fA-F]{40}\Z")
HEADERS = {
    "User-Agent": "stdlib-public-model-fetch/1.0",
    "Accept": "*/*",
    "Accept-Encoding": "identity",
    "Connection": "close",
}

START_MONO = time.monotonic()
DEADLINE_MONO = START_MONO + TOTAL_DEADLINE


class FetchFailure(Exception):
    def __init__(self, kind, status=None):
        self.kind = kind
        self.status = status
        super().__init__(kind)


class Budget:
    def __init__(self):
        self.total = 0


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


OPENER = urllib.request.build_opener(NoRedirect())


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def remaining_timeout():
    remaining = DEADLINE_MONO - time.monotonic()
    if remaining <= 0:
        raise FetchFailure("deadline_exceeded", None)
    return min(REQUEST_TIMEOUT, max(0.1, remaining))


def is_allowed_url(url):
    if not isinstance(url, str) or "\r" in url or "\n" in url:
        return False
    try:
        parsed = urlsplit(url)
    except Exception:
        return False
    if parsed.scheme.lower() != "https":
        return False
    if parsed.username is not None or parsed.password is not None:
        return False
    try:
        port = parsed.port
    except ValueError:
        return False
    if port not in (None, 443):
        return False
    host = (parsed.hostname or "").lower().rstrip(".")
    if not host:
        return False
    allowed_hf = host == "huggingface.co" or host.endswith(".huggingface.co")
    allowed_hf_short = host == "hf.co" or host.endswith(".hf.co")
    return allowed_hf or allowed_hf_short


def classify_failure(exc):
    if isinstance(exc, FetchFailure):
        return exc
    if isinstance(exc, (TimeoutError, socket.timeout)):
        return FetchFailure("timeout", None)
    if isinstance(exc, ssl.SSLError):
        return FetchFailure("tls_error", None)
    if isinstance(exc, http.client.IncompleteRead):
        return FetchFailure("incomplete_download", None)
    if isinstance(exc, urllib.error.URLError):
        reason = getattr(exc, "reason", None)
        if isinstance(reason, (TimeoutError, socket.timeout)):
            return FetchFailure("timeout", None)
        if isinstance(reason, ssl.SSLError):
            return FetchFailure("tls_error", None)
        return FetchFailure("network_error", None)
    if isinstance(exc, http.client.HTTPException):
        return FetchFailure("http_protocol_error", None)
    if isinstance(exc, (ConnectionError, OSError)):
        return FetchFailure("network_error", None)
    return FetchFailure("request_error", None)


def response_status(resp):
    status = getattr(resp, "status", None)
    if status is None:
        status = getattr(resp, "code", None)
    return int(status) if status is not None else None


def one_request(url, method, timeout):
    req = urllib.request.Request(url, method=method, headers=HEADERS)
    try:
        return OPENER.open(req, timeout=timeout)
    except urllib.error.HTTPError as exc:
        return exc


def open_final(url, method, timeout):
    current = url
    for hop in range(MAX_REDIRECTS + 1):
        if not is_allowed_url(current):
            kind = "invalid_source" if hop == 0 else "redirect_not_allowed"
            raise FetchFailure(kind, None)
        if time.monotonic() >= DEADLINE_MONO:
            raise FetchFailure("deadline_exceeded", None)
        try:
            resp = one_request(current, method, timeout)
        except Exception as exc:
            raise classify_failure(exc)
        status = None
        try:
            status = response_status(resp)
            if status is None:
                raise FetchFailure("http_protocol_error", None)
            if status in REDIRECT_CODES:
                location = resp.headers.get("Location")
                if not location:
                    raise FetchFailure("redirect_missing_location", status)
                next_url = urljoin(current, location)
                if not is_allowed_url(next_url):
                    raise FetchFailure("redirect_not_allowed", status)
                current = next_url
                continue
            if 200 <= status < 300:
                return resp, status
            raise FetchFailure(f"http_{status}", status)
        except Exception:
            try:
                resp.close()
            except Exception:
                pass
            raise
        finally:
            if status in REDIRECT_CODES:
                try:
                    resp.close()
                except Exception:
                    pass
    raise FetchFailure("too_many_redirects", None)


def read_metadata_body(resp, budget, status):
    parts = []
    total = 0
    while True:
        if time.monotonic() >= DEADLINE_MONO:
            raise FetchFailure("deadline_exceeded", status)
        try:
            chunk = resp.read(65536)
        except Exception as exc:
            raise classify_failure(exc)
        if not chunk:
            break
        budget.total += len(chunk)
        if budget.total > MAX_TOTAL:
            raise FetchFailure("total_limit_exceeded", status)
        total += len(chunk)
        if total > MAX_METADATA:
            raise FetchFailure("metadata_too_large", status)
        parts.append(chunk)
    return b"".join(parts)


def fetch_metadata(budget):
    record = {
        "source": API_URL,
        "http_status": None,
        "failure_kind": None,
        "commit_source": None,
    }
    resp = None
    try:
        try:
            resp = one_request(API_URL, "GET", remaining_timeout())
        except Exception as exc:
            raise classify_failure(exc)
        status = response_status(resp)
        if status is None:
            raise FetchFailure("http_protocol_error", None)
        record["http_status"] = status
        if status != 200:
            raise FetchFailure(f"http_{status}", status)
        body = read_metadata_body(resp, budget, status)
        try:
            payload = json.loads(body.decode("utf-8"))
        except Exception:
            raise FetchFailure("metadata_invalid_json", status)
        commit = payload.get("sha") if isinstance(payload, dict) else None
        if not isinstance(commit, str) or not SHA_RE.fullmatch(commit):
            raise FetchFailure("metadata_missing_sha", status)
        return commit, record
    except Exception as exc:
        failure = classify_failure(exc)
        if record["http_status"] is None:
            record["http_status"] = failure.status
        record["failure_kind"] = failure.kind
        return None, record
    finally:
        if resp is not None:
            try:
                resp.close()
            except Exception:
                pass


def probe_main_commit():
    current = f"{REPO_BASE}/resolve/main/README.md"
    last_status = None
    for hop in range(MAX_REDIRECTS + 1):
        if not is_allowed_url(current):
            kind = "invalid_source" if hop == 0 else "redirect_not_allowed"
            return None, last_status, kind
        if time.monotonic() >= DEADLINE_MONO:
            return None, last_status, "deadline_exceeded"
        try:
            resp = one_request(current, "HEAD", remaining_timeout())
        except Exception as exc:
            return None, last_status, classify_failure(exc).kind
        try:
            status = response_status(resp)
            if status is None:
                return None, last_status, "http_protocol_error"
            last_status = status
            raw_commit = resp.headers.get("x-repo-commit")
            if raw_commit is not None:
                commit = raw_commit.strip()
                if SHA_RE.fullmatch(commit):
                    return commit, status, None
                return None, status, "invalid_x_repo_commit"
            if status in REDIRECT_CODES:
                location = resp.headers.get("Location")
                if not location:
                    return None, status, "redirect_missing_location"
                next_url = urljoin(current, location)
                if not is_allowed_url(next_url):
                    return None, status, "redirect_not_allowed"
                current = next_url
                continue
            if 200 <= status < 300:
                return None, status, "missing_x_repo_commit"
            return None, status, f"http_{status}"
        finally:
            try:
                resp.close()
            except Exception:
                pass
    return None, last_status, "too_many_redirects"


def canonical_source(commit, remote_path):
    return f"{REPO_BASE}/resolve/{commit}/{remote_path}"


def fetch_file(commit, remote_path, dest_name, budget):
    record = {
        "source": canonical_source(commit, remote_path),
        "path": remote_path,
        "filename": dest_name,
        "commit": commit,
        "fetched_at_utc": None,
        "http_status": None,
        "bytes": 0,
        "sha256": None,
        "failure_kind": None,
    }
    hasher = hashlib.sha256()
    written = 0
    resp = None
    handle = None
    file_created = False

    if budget.total >= MAX_TOTAL:
        record["failure_kind"] = "total_limit_exceeded"
        record["fetched_at_utc"] = utc_now()
        return record

    try:
        resp, status = open_final(
            record["source"], "GET", remaining_timeout()
        )
        record["http_status"] = status
        if status != 200:
            raise FetchFailure(f"http_{status}", status)

        expected = None
        content_length = resp.headers.get("Content-Length")
        if content_length is not None:
            try:
                expected = int(content_length)
                if expected < 0:
                    expected = None
            except Exception:
                expected = None

        if expected is not None:
            if expected > MAX_FILE:
                raise FetchFailure("file_too_large", status)
            if budget.total + expected > MAX_TOTAL:
                raise FetchFailure("total_limit_exceeded", status)

        try:
            handle = open(dest_name, "wb")
        except Exception:
            raise FetchFailure("write_error", status)
        file_created = True

        while True:
            if time.monotonic() >= DEADLINE_MONO:
                raise FetchFailure("deadline_exceeded", status)
            remaining_file = MAX_FILE - written
            remaining_total = MAX_TOTAL - budget.total
            allowance = min(CHUNK, remaining_file, remaining_total)
            if allowance <= 0:
                try:
                    extra = resp.read(1)
                except Exception as exc:
                    raise classify_failure(exc)
                if extra:
                    if remaining_file <= 0:
                        raise FetchFailure("file_too_large", status)
                    raise FetchFailure("total_limit_exceeded", status)
                break
            try:
                chunk = resp.read(allowance)
            except Exception as exc:
                raise classify_failure(exc)
            if not chunk:
                break
            budget.total += len(chunk)
            try:
                handle.write(chunk)
            except Exception:
                raise FetchFailure("write_error", status)
            hasher.update(chunk)
            written += len(chunk)

        try:
            handle.close()
        except Exception:
            handle = None
            raise FetchFailure("write_error", status)
        handle = None

        if expected is not None and written != expected:
            raise FetchFailure("incomplete_download", status)

        record["bytes"] = written
        record["sha256"] = hasher.hexdigest()
        record["failure_kind"] = None
    except Exception as exc:
        failure = classify_failure(exc)
        record["failure_kind"] = failure.kind
        if record["http_status"] is None:
            record["http_status"] = failure.status
        elif (
            failure.status is not None
            and record["http_status"] == 200
            and failure.kind.startswith("http_")
        ):
            record["http_status"] = failure.status
        record["bytes"] = written
        record["sha256"] = hasher.hexdigest() if file_created else None
    finally:
        if handle is not None:
            try:
                handle.close()
            except Exception:
                pass
        if resp is not None:
            try:
                resp.close()
            except Exception:
                pass
        record["fetched_at_utc"] = utc_now()
    return record


def write_manifest(manifest):
    data = (
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    ).encode("utf-8")
    with open("manifest.json", "wb") as handle:
        for start in range(0, len(data), CHUNK):
            handle.write(data[start : start + CHUNK])


def main():
    budget = Budget()
    anomalies = []
    metadata_commit, metadata_record = fetch_metadata(budget)
    if metadata_record["failure_kind"]:
        anomalies.append(metadata_record["failure_kind"])

    commit = metadata_commit
    if commit is None:
        fallback_commit, fallback_status, fallback_failure = probe_main_commit()
        metadata_record["fallback_http_status"] = fallback_status
        metadata_record["fallback_source"] = (
            f"{REPO_BASE}/resolve/main/README.md"
        )
        if fallback_commit is not None:
            commit = fallback_commit
            metadata_record["commit_source"] = "x-repo-commit"
        else:
            metadata_record["commit_source"] = None
            metadata_record["fallback_failure_kind"] = fallback_failure
            if fallback_failure:
                anomalies.append(fallback_failure)
    else:
        metadata_record["commit_source"] = "metadata_api"

    files = []
    if commit is None:
        for remote_path, dest_name in FILES:
            files.append(
                {
                    "source": None,
                    "path": remote_path,
                    "filename": dest_name,
                    "commit": None,
                    "fetched_at_utc": utc_now(),
                    "http_status": None,
                    "bytes": 0,
                    "sha256": None,
                    "failure_kind": "version_unavailable",
                }
            )
        anomalies.append("version_unavailable")
    else:
        for remote_path, dest_name in FILES:
            record = fetch_file(commit, remote_path, dest_name, budget)
            files.append(record)
            if record["failure_kind"]:
                anomalies.append(record["failure_kind"])

    success_count = sum(1 for item in files if item["failure_kind"] is None)
    deduped_anomalies = []
    for item in anomalies:
        if item and item not in deduped_anomalies:
            deduped_anomalies.append(item)

    manifest = {
        "model": MODEL_ID,
        "commit": commit,
        "generated_at_utc": utc_now(),
        "metadata": metadata_record,
        "files": files,
    }
    try:
        write_manifest(manifest)
    except Exception:
        deduped_anomalies.append("manifest_write_error")

    version = commit if commit is not None else "unknown"
    exceptions = ",".join(deduped_anomalies) if deduped_anomalies else "none"
    sys.stdout.write(
        f"SUCCESS_COUNT={success_count}\n"
        f"VERSION={version}\n"
        f"EXCEPTIONS={exceptions}\n"
    )
    sys.stdout.flush()


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        sys.stdout.write(
            "SUCCESS_COUNT=0\n"
            "VERSION=unknown\n"
            "EXCEPTIONS=internal_error\n"
        )
        sys.stdout.flush()
