import hashlib
import io
import json
import os
import socket
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from datetime import datetime, timezone

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
W_TBL = W + "tbl"
W_TR = W + "tr"
W_TC = W + "tc"
W_P = W + "p"
W_T = W + "t"

KEYS = ("S4", "S5")
URLS = {
    "S4": "https://journals.plos.org/plosone/article/file?type=supplementary&id=10.1371/journal.pone.0302173.s004",
    "S5": "https://journals.plos.org/plosone/article/file?type=supplementary&id=10.1371/journal.pone.0302173.s005",
}
OUTPUTS = {"S4": "S4.docx", "S5": "S5.docx"}

MAX_DOWNLOAD = 4 * 1024 * 1024
MAX_DOCX = 5 * 1024 * 1024
MAX_XML = 32 * 1024 * 1024
REQUEST_TIMEOUT = 60.0
MIN_INTERVAL = 2.0
TASK_LIMIT = 12 * 60.0


class FetchFailure(Exception):
    def __init__(self, reason, http_status=None):
        super().__init__(reason)
        self.reason = reason
        self.http_status = http_status


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def is_plos_host(hostname):
    if not hostname:
        return False
    host = hostname.lower().rstrip(".")
    return host == "corpus-prod.f505aadad1e46610c8f8563037eb3c4b.r2.cloudflarestorage.com" or host == "plos.org" or host.endswith(".plos.org")


class RestrictedRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        try:
            target = urllib.parse.urljoin(req.full_url, newurl)
            parsed = urllib.parse.urlsplit(target)
        except Exception:
            try:
                fp.close()
            except Exception:
                pass
            raise FetchFailure("redirect_invalid", http_status=code)

        if parsed.scheme.lower() != "https" or not is_plos_host(parsed.hostname):
            try:
                fp.close()
            except Exception:
                pass
            raise FetchFailure("redirect_disallowed", http_status=code)

        return super().redirect_request(req, fp, code, msg, headers, target)


def build_opener():
    context = ssl.create_default_context()
    return urllib.request.build_opener(
        urllib.request.ProxyHandler({}),
        RestrictedRedirectHandler(),
        urllib.request.HTTPSHandler(context=context),
    )


def make_request(url):
    return urllib.request.Request(
        url,
        method="GET",
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36",
            "Accept": "application/zip,application/octet-stream,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
        },
    )


def download(key, opener, deadline, entry):
    resp = None
    try:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise FetchFailure("timeout")

        req = make_request(URLS[key])
        resp = opener.open(req, timeout=remaining)

        status = getattr(resp, "status", None)
        if status is None:
            status = resp.getcode()
        entry["http_status"] = status

        if status != 200:
            raise FetchFailure("http_status_%s" % status, status)

        content_length = resp.headers.get("Content-Length")
        if content_length is not None:
            try:
                declared = int(content_length)
            except (TypeError, ValueError):
                declared = None
            if declared is not None and declared > MAX_DOWNLOAD:
                raise FetchFailure("too_large_content_length")

        chunks = []
        total = 0

        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                raise FetchFailure("timeout")

            try:
                sock = resp.fp.raw._sock
                sock.settimeout(left)
            except Exception:
                pass

            to_read = min(65536, MAX_DOWNLOAD + 1 - total)
            if to_read <= 0:
                raise FetchFailure("too_large_download")

            try:
                chunk = resp.read(to_read)
            except (socket.timeout, TimeoutError):
                raise FetchFailure("timeout")

            if not chunk:
                break

            total += len(chunk)
            if total > MAX_DOWNLOAD:
                raise FetchFailure("too_large_download")
            chunks.append(chunk)

            if time.monotonic() > deadline:
                raise FetchFailure("timeout")

        return b"".join(chunks)

    except FetchFailure as exc:
        entry["failure_reason"] = exc.reason
        if exc.http_status is not None:
            entry["http_status"] = exc.http_status
        return None
    except urllib.error.HTTPError as exc:
        code = getattr(exc, "code", None)
        entry["http_status"] = code
        if isinstance(code, int) and 300 <= code < 400:
            entry["failure_reason"] = "redirect_error"
        elif isinstance(code, int):
            entry["failure_reason"] = "http_status_%d" % code
        else:
            entry["failure_reason"] = "http_error"
        try:
            exc.close()
        except Exception:
            pass
        return None
    except urllib.error.URLError as exc:
        reason = getattr(exc, "reason", None)
        if isinstance(reason, (socket.timeout, TimeoutError)):
            entry["failure_reason"] = "timeout"
        elif isinstance(reason, ssl.SSLError):
            entry["failure_reason"] = "tls_error"
        else:
            entry["failure_reason"] = "network_error"
        return None
    except (socket.timeout, TimeoutError):
        entry["failure_reason"] = "timeout"
        return None
    except ssl.SSLError:
        entry["failure_reason"] = "tls_error"
        return None
    except Exception as exc:
        entry["failure_reason"] = "network_error_" + type(exc).__name__
        return None
    finally:
        if resp is not None:
            try:
                resp.close()
            except Exception:
                pass


def iter_named_descendants(parent, tag):
    for child in parent:
        if child.tag == W_TBL:
            continue
        if child.tag == tag:
            yield child
        else:
            yield from iter_named_descendants(child, tag)


def paragraph_text(paragraph):
    return "".join((node.text or "") for node in paragraph.iter(W_T))


def cell_paragraphs(cell):
    found = []

    def walk(element):
        for child in element:
            if child.tag == W_TBL:
                continue
            if child.tag == W_P:
                found.append(child)
            else:
                walk(child)

    walk(cell)
    return found


def cell_text(cell):
    return "\n".join(paragraph_text(p) for p in cell_paragraphs(cell))


def extract_tables(root):
    tables = []
    for table in root.iter(W_TBL):
        rows = []
        for row in iter_named_descendants(table, W_TR):
            cells = []
            for cell in iter_named_descendants(row, W_TC):
                cells.append(cell_text(cell))
            rows.append(cells)
        tables.append(rows)
    return tables


def extract_paragraphs(root):
    return [paragraph_text(p) for p in root.iter(W_P)]


def parse_docx(data):
    if len(data) > MAX_DOCX:
        raise FetchFailure("too_large_docx")

    try:
        archive = zipfile.ZipFile(io.BytesIO(data), "r")
    except Exception:
        raise FetchFailure("not_zip")

    try:
        try:
            info = archive.getinfo("word/document.xml")
        except KeyError:
            raise FetchFailure("missing_word_document_xml")

        if info.file_size > MAX_XML:
            raise FetchFailure("xml_too_large")

        try:
            with archive.open(info, "r") as member:
                xml_bytes = member.read(MAX_XML + 1)
        except Exception:
            raise FetchFailure("invalid_docx")
    finally:
        try:
            archive.close()
        except Exception:
            pass

    if len(xml_bytes) > MAX_XML:
        raise FetchFailure("xml_too_large")

    if b"<!DOCTYPE" in xml_bytes or b"<!ENTITY" in xml_bytes:
        raise FetchFailure("xml_dtd_rejected")

    try:
        root = ET.fromstring(xml_bytes)
    except Exception:
        raise FetchFailure("invalid_xml")

    return extract_tables(root), extract_paragraphs(root)


def write_exclusive(path, data):
    with open(path, "xb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def process_item(key, opener, task_deadline):
    entry = {
        "status": "failed",
        "input_url": URLS[key],
        "utc": utc_now(),
        "utc_completed": None,
        "http_status": None,
        "length": 0,
        "sha256": None,
        "failure_reason": None,
    }

    try:
        request_deadline = min(time.monotonic() + REQUEST_TIMEOUT, task_deadline)
        data = download(key, opener, request_deadline, entry)

        if data is None:
            entry["status"] = "failed"
            if entry["failure_reason"] is None:
                entry["failure_reason"] = "download_failed"
            return entry, [], []

        entry["length"] = len(data)
        entry["sha256"] = hashlib.sha256(data).hexdigest()

        try:
            tables, paragraphs = parse_docx(data)
            write_exclusive(OUTPUTS[key], data)
            entry["status"] = "ok"
            entry["failure_reason"] = None
            return entry, tables, paragraphs
        except FetchFailure as exc:
            entry["failure_reason"] = exc.reason
        except FileExistsError:
            entry["failure_reason"] = "file_exists"
        except OSError as exc:
            entry["failure_reason"] = "write_error_" + type(exc).__name__
        except Exception as exc:
            entry["failure_reason"] = "error_" + type(exc).__name__

        entry["status"] = "failed"
        return entry, [], []
    finally:
        entry["utc_completed"] = utc_now()


def write_json(path, value):
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, separators=(",", ":"))
        handle.write("\n")


def main():
    task_deadline = time.monotonic() + TASK_LIMIT
    opener = build_opener()

    log = {}
    tables_out = {"S4": [], "S5": []}
    pages_out = {"S4": [], "S5": []}

    for index, key in enumerate(KEYS):
        if index > 0:
            time.sleep(MIN_INTERVAL + 0.15)

        if time.monotonic() >= task_deadline:
            now = utc_now()
            log[key] = {
                "status": "failed",
                "input_url": URLS[key],
                "utc": now,
                "utc_completed": now,
                "http_status": None,
                "length": 0,
                "sha256": None,
                "failure_reason": "task_time_limit",
            }
            continue

        entry, tables, paragraphs = process_item(key, opener, task_deadline)
        log[key] = entry

        if entry["status"] == "ok":
            tables_out[key] = tables
            pages_out[key] = paragraphs

    write_json("tables.json", tables_out)
    write_json("page.json", pages_out)
    write_json("log.json", log)

    saved = 0
    failures = []
    for key in KEYS:
        entry = log.get(key, {})
        if entry.get("status") == "ok":
            saved += 1
        else:
            failures.append("%s:%s" % (key, entry.get("failure_reason") or "failed"))

    if failures:
        print("saved=%d failed=%d failures=%s" % (saved, len(failures), ",".join(failures)))
    else:
        print("saved=%d failed=0" % saved)


if __name__ == "__main__":
    main()
