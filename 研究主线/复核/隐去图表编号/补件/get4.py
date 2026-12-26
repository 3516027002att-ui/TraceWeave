#!/usr/bin/env python3
import hashlib
import http.client
import json
import ssl
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

HOST = "journals.plos.org"
MAX_BYTES = 12 * 1024 * 1024
TIMEOUT_SECONDS = 40.0
INTERVAL_SECONDS = 1.1
BASE_DIR = Path(__file__).resolve().parent

ITEMS = (
    ("h1", "0330660"),
    ("h2", "0330932"),
    ("h4", "0292259"),
    ("t0", "0322068"),
)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept": "application/xml,text/xml;q=0.9,*/*;q=0.8",
    "Accept-Encoding": "identity",
    "Accept-Language": "en-US,en;q=0.9",
    "Connection": "close",
}


def utc_now():
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


def local_name(tag):
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def article_matches(raw, expected_doi):
    root = ET.fromstring(raw)
    if local_name(root.tag) != "article":
        return False
    for element in root.iter():
        if local_name(element.tag) != "article-id":
            continue
        pub_id_type = (element.attrib.get("pub-id-type") or "").strip().lower()
        if pub_id_type == "doi" and (element.text or "").strip() == expected_doi:
            return True
    return False


def cap_error(error):
    if error is None:
        return None
    return error.replace("\r", " ").replace("\n", " ")[:300]


def fetch_one(code, article_id):
    url = (
        f"https://{HOST}/plosone/article/file"
        f"?id=10.1371/journal.pone.{article_id}&type=manuscript"
    )
    path = (
        f"/plosone/article/file"
        f"?id=10.1371/journal.pone.{article_id}&type=manuscript"
    )
    expected_doi = f"10.1371/journal.pone.{article_id}"
    utc = utc_now()

    status = None
    raw = None
    error = None
    conn = None
    resp = None
    body = bytearray()

    try:
        context = ssl.create_default_context()
        conn = http.client.HTTPSConnection(
            HOST, 443, timeout=TIMEOUT_SECONDS, context=context
        )
        conn.request("GET", path, headers=HEADERS)
        resp = conn.getresponse()
        status = int(resp.status)

        over_limit = False
        content_length = resp.getheader("Content-Length")
        if content_length is not None:
            try:
                if int(content_length) > MAX_BYTES:
                    over_limit = True
            except ValueError:
                pass

        if over_limit:
            error = "response exceeds 12 MiB limit"
        else:
            while True:
                chunk = resp.read(65536)
                if not chunk:
                    break
                body.extend(chunk)
                if len(body) > MAX_BYTES:
                    over_limit = True
                    error = "response exceeds 12 MiB limit"
                    break
            if not over_limit:
                raw = bytes(body)

        if status != 200 and error is None:
            error = f"HTTP status {status}"
    except Exception as exc:
        raw = None
        error = f"{type(exc).__name__}: {exc}"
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

    valid = False
    if raw is not None and status == 200 and error is None:
        try:
            if article_matches(raw, expected_doi):
                valid = True
            else:
                error = "XML root or DOI article-id check failed"
        except ET.ParseError as exc:
            error = f"XML parse error: {exc}"
        except Exception as exc:
            error = f"XML validation error: {type(exc).__name__}: {exc}"

    saved_filename = None
    raw_bytes = 0
    digest = None
    if raw is not None:
        filename = f"{code}.xml" if valid else f"{code}.failed"
        (BASE_DIR / filename).write_bytes(raw)
        saved_filename = filename
        raw_bytes = len(raw)
        digest = hashlib.sha256(raw).hexdigest()

    return {
        "code": code,
        "url": url,
        "utc": utc,
        "http_status": status,
        "saved_filename": saved_filename,
        "raw_bytes": raw_bytes,
        "sha256": digest,
        "error": cap_error(error),
    }


def main():
    records = []
    for index, (code, article_id) in enumerate(ITEMS):
        if index > 0:
            time.sleep(INTERVAL_SECONDS)
        records.append(fetch_one(code, article_id))

    log_path = BASE_DIR / "log.json"
    with log_path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(records, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    success_count = sum(
        1
        for record in records
        if record["error"] is None
        and record["saved_filename"] == f'{record["code"]}.xml'
    )
    exceptions = [
        f'{record["code"]}: {record["error"]}'
        for record in records
        if record["error"] is not None
    ]
    print(
        json.dumps(
            {"success": success_count, "exceptions": exceptions},
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
