#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Sequentially fetch the requested public rdrobust source files.

Only GET requests to the allowed GitHub raw/contents endpoints are made.
Downloaded files are stored byte-for-byte; no downloaded code is executed.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

MAX_REQUESTS = 8
MAX_FILE_BYTES = 2 * 1024 * 1024
REQUEST_TIMEOUT = 45

BASE = Path.cwd()
INFO_PATH = BASE / "info.json"

RAW_RD = "https://raw.githubusercontent.com/rdpackages/rdrobust/master/"
RAW_CRAN = "https://raw.githubusercontent.com/cran/rdrobust/master/"
API_CONTENTS = "https://api.github.com/repos/rdpackages/rdrobust/contents"

TARGETS = [
    {
        "filename": "rdrobust.R",
        "primary": RAW_RD + "R/rdrobust/R/rdrobust.R",
        "cran": RAW_CRAN + "R/rdrobust.R",
        "api_dirs": ["R/rdrobust", "R"],
        "kind": "r",
    },
    {
        "filename": "rdrobust.py",
        "primary": RAW_RD + "Python/rdrobust/src/rdrobust/rdrobust.py",
        "api_dirs": [
            "Python/rdrobust/src/rdrobust",
            "Python/rdrobust/src",
            "Python/rdrobust",
            "Python",
        ],
        "kind": "python",
    },
    {
        "filename": "rdrobust.ado",
        "primary": RAW_RD + "stata/rdrobust.ado",
        "kind": "stata",
    },
]

ORDER = [target["filename"] for target in TARGETS]

request_count = 0
request_log = []
records = {}
script_executions = 1
run_started_at = ""


def now_iso() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )


def is_allowed_url(url: str) -> bool:
    try:
        parsed = urllib.parse.urlsplit(url)
    except Exception:
        return False
    if parsed.scheme != "https":
        return False
    if parsed.username or parsed.password or parsed.port not in (None, 443):
        return False
    host = (parsed.hostname or "").lower()
    path = parsed.path
    if host == "api.github.com":
        return (
            path == "/repos/rdpackages/rdrobust"
            or path.startswith("/repos/rdpackages/rdrobust/")
        )
    if host == "raw.githubusercontent.com":
        return (
            path.startswith("/rdpackages/rdrobust/")
            or path.startswith("/cran/rdrobust/")
        )
    return False


def raw_url_for_path(path: str) -> str:
    encoded = "/".join(
        urllib.parse.quote(segment, safe="")
        for segment in path.split("/")
        if segment
    )
    return RAW_RD + encoded


class RestrictedRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urllib.parse.urljoin(req.full_url, newurl)
        if not is_allowed_url(target):
            raise urllib.error.URLError(
                f"blocked redirect to disallowed URL: {target}"
            )
        return super().redirect_request(req, fp, code, msg, headers, target)


OPENER = urllib.request.build_opener(RestrictedRedirectHandler())


class FetchError(Exception):
    def __init__(self, message: str, status=None):
        super().__init__(message)
        self.status = status


def current_info() -> dict:
    files = [records[name] for name in ORDER if name in records]
    return {
        "generated_at": now_iso(),
        "source": "source.py",
        "script_executions": script_executions,
        "run_started_at": run_started_at,
        "request_count": request_count,
        "max_requests": MAX_REQUESTS,
        "success_count": sum(
            1 for item in files if item.get("status") == "ok"
        ),
        "files": files,
        "requests": request_log,
    }


def persist_info(safe: bool = False) -> None:
    try:
        payload = json.dumps(
            current_info(), ensure_ascii=False, indent=2
        ) + "\n"
        tmp_path = BASE / "info.json.tmp"
        tmp_path.write_text(payload, encoding="utf-8")
        os.replace(tmp_path, INFO_PATH)
    except Exception as exc:
        print(f"[warn] could not write info.json: {exc}", file=sys.stderr)
        if not safe:
            raise


def safe_get(url: str, headers=None, reserve: int = 0, purpose: str = ""):
    global request_count

    if not is_allowed_url(url):
        raise FetchError(f"disallowed URL: {url}")

    if request_count >= MAX_REQUESTS - reserve:
        raise FetchError(
            "request budget insufficient "
            f"(used {request_count}/{MAX_REQUESTS}, reserve {reserve})"
        )

    request_count += 1
    entry = {
        "n": request_count,
        "method": "GET",
        "url": url,
        "purpose": purpose,
        "started_at": now_iso(),
        "http_status": None,
        "final_url": None,
        "bytes": 0,
        "error": None,
    }
    request_log.append(entry)

    request_headers = {
        "User-Agent": "rdrobust-source-fetcher/1.0 (Python stdlib urllib)",
        "Accept-Encoding": "identity",
    }
    if headers:
        request_headers.update(headers)

    req = urllib.request.Request(
        url, headers=request_headers, method="GET"
    )

    try:
        with OPENER.open(req, timeout=REQUEST_TIMEOUT) as resp:
            status = getattr(resp, "status", None) or resp.getcode()
            status_int = int(status) if status is not None else 0
            final_url = resp.geturl()
            entry["http_status"] = status_int
            entry["final_url"] = final_url

            if not is_allowed_url(final_url):
                raise FetchError(
                    f"redirected to disallowed URL: {final_url}",
                    status_int,
                )

            content_length = resp.headers.get("Content-Length")
            if content_length:
                try:
                    if int(content_length) > MAX_FILE_BYTES:
                        raise FetchError(
                            "response too large: Content-Length="
                            f"{content_length} > {MAX_FILE_BYTES}",
                            status_int,
                        )
                except ValueError:
                    pass

            chunks = []
            total = 0
            while True:
                chunk = resp.read(65536)
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_FILE_BYTES:
                    raise FetchError(
                        f"response exceeds {MAX_FILE_BYTES} bytes",
                        status_int,
                    )
                chunks.append(chunk)

            data = b"".join(chunks)
            entry["bytes"] = len(data)
            entry["finished_at"] = now_iso()
            persist_info(safe=True)
            return data, status_int, final_url

    except FetchError as exc:
        entry["error"] = str(exc)
        entry["finished_at"] = now_iso()
        persist_info(safe=True)
        raise

    except urllib.error.HTTPError as exc:
        status = exc.code
        entry["http_status"] = status
        entry["final_url"] = exc.geturl()
        entry["error"] = f"HTTP {status}: {exc.reason}"
        entry["finished_at"] = now_iso()
        try:
            exc.read(4096)
        except Exception:
            pass
        persist_info(safe=True)
        raise FetchError(entry["error"], status) from exc

    except Exception as exc:
        entry["error"] = f"{type(exc).__name__}: {exc}"
        entry["finished_at"] = now_iso()
        persist_info(safe=True)
        raise FetchError(entry["error"], None) from exc


def save_success(
    target: dict,
    url: str,
    data: bytes,
    http_status: int,
    final_url: str,
    via: str,
) -> bool:
    filename = target["filename"]
    path = BASE / filename
    try:
        path.write_bytes(data)
    except Exception as exc:
        records[filename] = {
            "filename": filename,
            "url": final_url or url,
            "time": now_iso(),
            "bytes": 0,
            "sha256": None,
            "status": "failed",
            "exception": f"file write failed: {type(exc).__name__}: {exc}",
            "http_status": http_status,
            "via": via,
        }
        persist_info(safe=True)
        return False

    records[filename] = {
        "filename": filename,
        "url": final_url or url,
        "time": now_iso(),
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "status": "ok",
        "exception": None,
        "http_status": http_status,
        "via": via,
    }
    persist_info(safe=True)
    return True


def save_failure(
    target: dict,
    url: str,
    message: str,
    http_status=None,
    via: str = "none",
) -> None:
    filename = target["filename"]
    records[filename] = {
        "filename": filename,
        "url": url,
        "time": now_iso(),
        "bytes": 0,
        "sha256": None,
        "status": "failed",
        "exception": message,
        "http_status": http_status,
        "via": via,
    }
    persist_info(safe=True)


def already_ok(filename: str) -> bool:
    record = records.get(filename)
    if not record or record.get("status") != "ok":
        return False
    path = BASE / filename
    return path.is_file()


def api_list(dir_path: str, reserve: int, purpose: str):
    clean = dir_path.strip("/")
    if clean:
        url = (
            API_CONTENTS
            + "/"
            + urllib.parse.quote(clean, safe="/")
            + "?ref=master"
        )
    else:
        url = API_CONTENTS + "?ref=master"

    data, status, _ = safe_get(
        url,
        headers={
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        },
        reserve=reserve,
        purpose=purpose,
    )
    try:
        parsed = json.loads(data.decode("utf-8"))
    except Exception as exc:
        raise FetchError(
            f"invalid JSON from contents API: {exc}", status
        ) from exc

    if isinstance(parsed, list):
        return parsed
    if isinstance(parsed, dict):
        return [parsed]
    return []


def find_file_entry(entries, filename: str):
    for entry in entries:
        if (
            isinstance(entry, dict)
            and entry.get("type") == "file"
            and entry.get("name") == filename
        ):
            return entry
    lowered = filename.lower()
    for entry in entries:
        if (
            isinstance(entry, dict)
            and entry.get("type") == "file"
            and str(entry.get("name", "")).lower() == lowered
        ):
            return entry
    return None


def entry_url(entry: dict, dir_path: str, filename: str) -> str:
    download_url = entry.get("download_url")
    if download_url and is_allowed_url(download_url):
        return download_url
    path = entry.get("path")
    if not path:
        joined = (
            dir_path.strip("/") + "/" + filename
            if dir_path.strip("/")
            else filename
        )
        path = joined
    return raw_url_for_path(path)


def fetch_target(target: dict, later_primaries: int) -> None:
    filename = target["filename"]
    primary = target["primary"]
    kind = target["kind"]

    if already_ok(filename):
        print(f"[skip] {filename} already present")
        return

    errors = []
    last_status = None

    try:
        data, status, final_url = safe_get(
            primary,
            headers={"Accept": "*/*"},
            reserve=later_primaries,
            purpose=f"{filename}:primary",
        )
        if save_success(target, primary, data, status, final_url, "primary"):
            print(f"[ok] {filename} <- {final_url} ({len(data)} bytes)")
        return
    except FetchError as exc:
        last_status = exc.status
        errors.append(f"primary {primary}: {exc}")
        print(f"[miss] {filename} primary: {exc}", file=sys.stderr)

    if kind == "r" and target.get("cran"):
        cran_url = target["cran"]
        try:
            data, status, final_url = safe_get(
                cran_url,
                headers={"Accept": "*/*"},
                reserve=later_primaries,
                purpose=f"{filename}:cran",
            )
            if save_success(
                target, cran_url, data, status, final_url, "cran"
            ):
                print(f"[ok] {filename} <- {final_url} ({len(data)} bytes)")
            return
        except FetchError as exc:
            last_status = exc.status if exc.status is not None else last_status
            errors.append(f"cran {cran_url}: {exc}")
            print(f"[miss] {filename} cran: {exc}", file=sys.stderr)

    if kind == "stata":
        if request_count + 2 + later_primaries <= MAX_REQUESTS:
            entries = []
            try:
                entries = api_list(
                    "",
                    reserve=later_primaries + 1,
                    purpose=f"{filename}:api-root",
                )
            except FetchError as exc:
                last_status = (
                    exc.status if exc.status is not None else last_status
                )
                errors.append(f"api root: {exc}")
                print(
                    f"[miss] {filename} api root: {exc}", file=sys.stderr
                )

            stata_dir = None
            for entry in entries:
                if (
                    isinstance(entry, dict)
                    and entry.get("type") == "dir"
                    and str(entry.get("name", "")).lower() == "stata"
                ):
                    stata_dir = entry
                    break

            if stata_dir is not None:
                dir_path = stata_dir.get("path") or stata_dir.get("name")
                fallback_url = raw_url_for_path(
                    f"{dir_path}/{filename}"
                )
                try:
                    data, status, final_url = safe_get(
                        fallback_url,
                        headers={"Accept": "*/*"},
                        reserve=later_primaries,
                        purpose=f"{filename}:api-raw",
                    )
                    if save_success(
                        target,
                        fallback_url,
                        data,
                        status,
                        final_url,
                        "contents_api",
                    ):
                        print(
                            f"[ok] {filename} <- {final_url} "
                            f"({len(data)} bytes)"
                        )
                    return
                except FetchError as exc:
                    last_status = (
                        exc.status if exc.status is not None else last_status
                    )
                    errors.append(f"api raw {fallback_url}: {exc}")
                    print(
                        f"[miss] {filename} api raw: {exc}",
                        file=sys.stderr,
                    )
            elif entries:
                errors.append("api root: no stata directory found")
        else:
            errors.append("request budget insufficient for stata fallback")
    else:
        for dir_path in target.get("api_dirs", []):
            if request_count + 2 + later_primaries > MAX_REQUESTS:
                errors.append(
                    f"request budget insufficient for contents fallback at {dir_path}"
                )
                break

            try:
                entries = api_list(
                    dir_path,
                    reserve=later_primaries + 1,
                    purpose=f"{filename}:api-list:{dir_path}",
                )
            except FetchError as exc:
                last_status = (
                    exc.status if exc.status is not None else last_status
                )
                errors.append(f"api list {dir_path}: {exc}")
                print(
                    f"[miss] {filename} api list {dir_path}: {exc}",
                    file=sys.stderr,
                )
                if exc.status in (403, 429):
                    break
                continue

            entry = find_file_entry(entries, filename)
            if entry is None:
                errors.append(f"api list {dir_path}: no {filename}")
                continue

            fallback_url = entry_url(entry, dir_path, filename)
            try:
                data, status, final_url = safe_get(
                    fallback_url,
                    headers={"Accept": "*/*"},
                    reserve=later_primaries,
                    purpose=f"{filename}:api-raw:{dir_path}",
                )
                if save_success(
                    target,
                    fallback_url,
                    data,
                    status,
                    final_url,
                    "contents_api",
                ):
                    print(
                        f"[ok] {filename} <- {final_url} "
                        f"({len(data)} bytes)"
                    )
                return
            except FetchError as exc:
                last_status = (
                    exc.status if exc.status is not None else last_status
                )
                errors.append(f"api raw {fallback_url}: {exc}")
                print(
                    f"[miss] {filename} api raw: {exc}", file=sys.stderr
                )

    message = " | ".join(errors) if errors else "not found"
    save_failure(
        target,
        primary,
        message,
        http_status=last_status,
        via="fallback_failed",
    )
    print(f"[fail] {filename}: {message}", file=sys.stderr)


def load_previous_info():
    if not INFO_PATH.is_file():
        return None
    try:
        parsed = json.loads(INFO_PATH.read_text(encoding="utf-8"))
    except Exception:
        return None
    if parsed.get("source") != "source.py":
        return None
    if not isinstance(parsed.get("files"), list):
        return None
    return parsed


def main() -> int:
    global request_count, request_log, records, script_executions
    global run_started_at

    previous = load_previous_info()
    if previous:
        script_executions = int(previous.get("script_executions", 0)) + 1
        old_log = previous.get("requests")
        request_log = old_log if isinstance(old_log, list) else []
        old_count = int(previous.get("request_count", 0))
        request_count = max(old_count, len(request_log))
        records = {}
        for item in previous.get("files", []):
            if (
                isinstance(item, dict)
                and item.get("filename") in ORDER
            ):
                records[item["filename"]] = item
    else:
        script_executions = 1
        request_count = 0
        request_log = []
        records = {}

    run_started_at = now_iso()
    persist_info(safe=True)

    total = len(TARGETS)
    for index, target in enumerate(TARGETS):
        later_primaries = total - index - 1
        try:
            fetch_target(target, later_primaries)
        except Exception as exc:
            save_failure(
                target,
                target["primary"],
                f"unexpected error: {type(exc).__name__}: {exc}",
                via="unexpected_error",
            )
            print(
                f"[fail] {target['filename']}: unexpected error: {exc}",
                file=sys.stderr,
            )
        persist_info(safe=True)

    for target in TARGETS:
        if target["filename"] not in records:
            save_failure(
                target,
                target["primary"],
                "not processed",
                via="not_processed",
            )

    persist_info()

    ok_files = [
        name
        for name in ORDER
        if records.get(name, {}).get("status") == "ok"
    ]
    failed_files = [name for name in ORDER if name not in ok_files]
    print("SUMMARY")
    print("files=" + (",".join(ok_files) if ok_files else "(none)"))
    print("failed=" + (",".join(failed_files) if failed_files else "(none)"))
    print(f"requests={request_count}")
    print(f"script_executions={script_executions}")
    return 0 if len(ok_files) == len(TARGETS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
