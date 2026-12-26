#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import hashlib
import json
import os
import re
import socket
import ssl
import time
from datetime import datetime, timezone
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import (
    HTTPRedirectHandler,
    HTTPSHandler,
    ProxyHandler,
    Request,
    build_opener,
)

try:
    import psutil
except Exception:
    psutil = None

BASE_SEARCH = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
BASE_FT = "https://www.ebi.ac.uk/europepmc/webservices/rest/{}/fullTextXML"
ALLOWED_HOST = "www.ebi.ac.uk"

MAX_RESPONSE = 16 * 1024 * 1024
REQUEST_TIMEOUT = 35.0
MIN_INTERVAL = 1.2
TOTAL_TIME_LIMIT = 35 * 60.0
MAX_WORKING_SET = 260 * 1024 * 1024
MIN_AVAILABLE_MEMORY = 2600 * 1024 * 1024
MAX_DIR_REQUESTS = 5
MAX_FT_REQUESTS = 110

CATEGORIES = [
    (
        "u",
        'TITLE:"urbanization" OR TITLE:"urban development" OR TITLE:"urban agglomeration"',
    ),
    ("d", 'TITLE:"digital economy" OR TITLE:"digital finance"'),
    ("w", 'TITLE:"wage" OR TITLE:"labor market" OR TITLE:"income inequality"'),
    (
        "t",
        'TITLE:"public transport" OR TITLE:"public transit" OR TITLE:"rail transit" OR TITLE:"urban mobility"',
    ),
    (
        "s",
        'TITLE:"educational attainment" OR TITLE:"school choice" OR TITLE:"student achievement" OR TITLE:"education inequality"',
    ),
]

BASE_QUERY = (
    'JOURNAL:"PLoS One" AND OPEN_ACCESS:Y AND HAS_FT:Y AND '
    "FIRST_PDATE:[2020-01-01 TO 2025-12-31]"
)

RE_DOI_PREFIX = re.compile(r"^10\.1371/journal\.pone\.", re.IGNORECASE)
RE_PMCID = re.compile(r"PMC[0-9]+")

RE_CORRECTION = re.compile(
    r"^\s*(?:correction|author\s+correction|publisher\s+correction|erratum|"
    r"retraction|retracted(?:\s+article)?|withdrawal|expression\s+of\s+concern)\b",
    re.IGNORECASE,
)

RE_REVIEW = re.compile(
    r"\b(?:systematic|scoping|narrative|literature|integrative|umbrella|mini|"
    r"critical|rapid|evidence|structured|evidence[- ]based)\s+review\b"
    r"|\bmeta[- ]analysis\b"
    r"|\breview\s+of\s+(?:the\s+)?(?:literature|evidence|studies)\b"
    r"|^\s*(?:a|an|the)?\s*(?:systematic|scoping|narrative|literature|integrative|"
    r"umbrella|mini|critical|rapid|evidence|structured|evidence[- ]based)?\s*review\b"
    r"|\breview\s*[:：]"
    r"|\breview\s*$",
    re.IGNORECASE,
)

RE_BIOMED = re.compile(
    r"\b(?:genes?|genetic|genetics|genomic|genomics|genomes?|transcriptom\w*|"
    r"proteom\w*|proteins?|peptides?|enzymes?|receptors?|cells?|cellular|"
    r"molecular|biomarkers?|microbiome|microbiota|bacteri\w*|viruses?|viral|"
    r"infections?|infectious|cancers?|tumors?|tumours?|carcinoma|leukemia|"
    r"diabetes|cardiovascular|cardiac|neurons?|neuronal|mice|mouse|rats?|"
    r"zebrafish|in\s+vitro|in\s+vivo|clinical\s+trials?|"
    r"randomi[sz]ed\s+controlled\s+trials?|patients?|dna|rna|mrna|crispr|"
    r"knockouts?|antibod\w*|immune|inflammation|serum|plasma|tissues?|liver|"
    r"kidney|lungs?|surger(?:y|ies)|surgical|vaccines?|vaccination|"
    r"pathogens?|assays?|pcr|genome[- ]wide|gwas|polygenic)\b",
    re.IGNORECASE,
)

RE_CYBER = re.compile(
    r"\b(?:cybersecurity|cyber[- ]security|cyberattacks?|cyber[- ]attacks?|"
    r"cyber[- ]defen[cs]e|cyber[- ]threats?|malware|ransomware|phishing|"
    r"intrusion\s+detection|botnets?|denial[- ]of[- ]service|ddos|"
    r"network\s+security|information\s+security|cryptograph\w*|encryptions?|"
    r"encrypted|cipher(?:text)?|cryptosystems?|blockchain\s+security|"
    r"smart\s+contract\s+security|zero[- ]knowledge|quantum\s+key\s+distribution|"
    r"side[- ]channel|digital\s+signatures?|hash\s+functions?|passwords?|"
    r"authentication\s+protocols?|adversarial\s+attacks?|network\s+attacks?|"
    r"attack\s+detection|vulnerability\s+detection|"
    r"software\s+vulnerabilit(?:y|ies))\b",
    re.IGNORECASE,
)


class ResponseTooLarge(Exception):
    pass


class SafeRedirectHandler(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        parts = urlsplit(newurl)
        if (
            parts.scheme != "https"
            or parts.hostname != ALLOWED_HOST
            or parts.port not in (None, 443)
            or parts.username is not None
            or parts.password is not None
        ):
            raise HTTPError(req.full_url, code, "redirect to disallowed URL", headers, fp)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


OPENER = None
OVERALL_START = time.monotonic()
LAST_REQUEST_END = None
STOP_REASON = ""
WIN_MEM_API = None


def utc_now():
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


def norm_doi(value):
    if not isinstance(value, str):
        return ""
    result = value.strip()
    lower = result.lower()
    for prefix in (
        "https://doi.org/",
        "http://doi.org/",
        "https://dx.doi.org/",
        "http://dx.doi.org/",
        "doi:",
    ):
        if lower.startswith(prefix):
            result = result[len(prefix) :].strip()
            break
    return result


def get_memory_stats():
    global WIN_MEM_API
    if psutil is not None:
        try:
            proc = psutil.Process()
            info = proc.memory_info()
            working_set = getattr(info, "wset", None)
            if working_set is None:
                working_set = info.rss
            available = psutil.virtual_memory().available
            return float(working_set), float(available)
        except Exception:
            pass

    if os.name == "nt":
        try:
            if WIN_MEM_API is None:
                import ctypes
                from ctypes import wintypes

                class MEMORYSTATUSEX(ctypes.Structure):
                    _fields_ = [
                        ("dwLength", wintypes.DWORD),
                        ("dwMemoryLoad", wintypes.DWORD),
                        ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                    ]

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

                kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
                psapi = ctypes.WinDLL("psapi", use_last_error=True)
                kernel32.GetCurrentProcess.restype = wintypes.HANDLE
                psapi.GetProcessMemoryInfo.argtypes = [
                    wintypes.HANDLE,
                    ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
                    wintypes.DWORD,
                ]
                psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
                kernel32.GlobalMemoryStatusEx.argtypes = [
                    ctypes.POINTER(MEMORYSTATUSEX)
                ]
                kernel32.GlobalMemoryStatusEx.restype = wintypes.BOOL
                WIN_MEM_API = (
                    ctypes,
                    MEMORYSTATUSEX,
                    PROCESS_MEMORY_COUNTERS,
                    kernel32,
                    psapi,
                )

            ctypes, MEMORYSTATUSEX, PROCESS_MEMORY_COUNTERS, kernel32, psapi = (
                WIN_MEM_API
            )
            status = MEMORYSTATUSEX()
            status.dwLength = ctypes.sizeof(status)
            if not kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return None, None
            counters = PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(counters)
            handle = kernel32.GetCurrentProcess()
            if not psapi.GetProcessMemoryInfo(
                handle, ctypes.byref(counters), counters.cb
            ):
                return None, None
            return float(counters.WorkingSetSize), float(status.ullAvailPhys)
        except Exception:
            return None, None

    try:
        available = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        return None, float(available)
    except Exception:
        return None, None


def check_limits():
    global STOP_REASON
    if STOP_REASON:
        return STOP_REASON
    if time.monotonic() - OVERALL_START >= TOTAL_TIME_LIMIT:
        STOP_REASON = "time_limit"
        return STOP_REASON
    working_set, available = get_memory_stats()
    if working_set is not None and working_set >= MAX_WORKING_SET:
        STOP_REASON = "process_working_set_limit"
        return STOP_REASON
    if available is not None and available < MIN_AVAILABLE_MEMORY:
        STOP_REASON = "system_available_memory_low"
        return STOP_REASON
    return ""


def validate_url(url):
    parts = urlsplit(url)
    if (
        parts.scheme != "https"
        or parts.hostname != ALLOWED_HOST
        or parts.port not in (None, 443)
        or parts.username is not None
        or parts.password is not None
    ):
        raise ValueError("disallowed URL")


def fetch_url(url):
    global LAST_REQUEST_END
    try:
        validate_url(url)
    except Exception as exc:
        now = utc_now()
        return None, now, now, "{}: {}".format(type(exc).__name__, exc)[:300]

    start_dt = utc_now()
    end_dt = start_dt
    body = None
    err = ""
    try:
        if LAST_REQUEST_END is not None:
            wait = MIN_INTERVAL - (time.monotonic() - LAST_REQUEST_END)
            if wait > 0:
                time.sleep(wait)

        remaining = TOTAL_TIME_LIMIT - (time.monotonic() - OVERALL_START)
        if remaining <= 0:
            raise TimeoutError("total time limit")
        timeout = min(REQUEST_TIMEOUT, remaining)

        req = Request(
            url,
            headers={
                "User-Agent": "fetch.py/1.0",
                "Accept": "*/*",
            },
        )
        with OPENER.open(req, timeout=timeout) as resp:
            status = getattr(resp, "status", None)
            if status is None:
                status = resp.getcode()
            if status != 200:
                raise RuntimeError("HTTP status {}".format(status))

            content_length = resp.headers.get("Content-Length")
            if content_length:
                try:
                    if int(content_length) > MAX_RESPONSE:
                        raise ResponseTooLarge("response exceeds 16 MiB")
                except ValueError:
                    pass

            deadline = time.monotonic() + timeout
            buffer = bytearray()
            while True:
                if time.monotonic() > deadline:
                    raise TimeoutError("request timeout")
                chunk = resp.read(65536)
                if not chunk:
                    break
                buffer.extend(chunk)
                if len(buffer) > MAX_RESPONSE:
                    raise ResponseTooLarge("response exceeds 16 MiB")
            body = bytes(buffer)
    except HTTPError as exc:
        err = "HTTP {} {}".format(exc.code, getattr(exc, "reason", "")).strip()
        try:
            exc.close()
        except Exception:
            pass
    except URLError as exc:
        err = "URLError {}".format(getattr(exc, "reason", exc))
    except (socket.timeout, TimeoutError) as exc:
        err = str(exc) or "timeout"
    except ResponseTooLarge as exc:
        err = str(exc)
    except Exception as exc:
        err = "{}: {}".format(type(exc).__name__, exc)
    finally:
        LAST_REQUEST_END = time.monotonic()
        end_dt = utc_now()

    if err:
        return None, start_dt, end_dt, err[:300]
    return body, start_dt, end_dt, ""


def write_exclusive(path, data):
    with open(path, "xb") as handle:
        handle.write(data)


def title_skip_reason(title):
    if not isinstance(title, str) or not title.strip():
        return ""
    text = re.sub(r"<[^>]*>", " ", title)
    text = re.sub(r"\s+", " ", text).strip()
    lower = text.lower()
    if RE_CORRECTION.search(lower):
        return "title_correction_retraction"
    if RE_REVIEW.search(lower):
        return "title_review"

    bio_text = re.sub(
        r"\b(?:artificial\s+|deep\s+|convolutional\s+|recurrent\s+)?neural\s+networks?\b",
        " ",
        lower,
    )
    bio_text = re.sub(
        r"\b(?:cell|cellular|mobile|smart)\s+phones?\b", " ", bio_text
    )
    if RE_BIOMED.search(bio_text):
        return "title_biomedical"
    if RE_CYBER.search(lower):
        return "title_cyber_crypto"
    return ""


def log_entry(log_fp, **fields):
    entry = {
        "code": fields.get("code", ""),
        "url": fields.get("url", ""),
        "start": fields.get("start", ""),
        "end": fields.get("end", ""),
        "status": fields.get("status", ""),
        "file": fields.get("file", ""),
        "bytes": int(fields.get("bytes", 0)),
        "sha256": fields.get("sha256", ""),
        "pmcid": fields.get("pmcid", ""),
        "doi": fields.get("doi", ""),
        "skip": fields.get("skip", ""),
        "error": fields.get("error", ""),
    }
    log_fp.write(json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n")
    log_fp.flush()


def main():
    global OPENER
    context = ssl.create_default_context()
    OPENER = build_opener(
        ProxyHandler({}),
        HTTPSHandler(context=context),
        SafeRedirectHandler(),
    )

    with open("old.json", "r", encoding="utf-8") as handle:
        old_data = json.load(handle)

    old_dois = set()
    if isinstance(old_data, list):
        for value in old_data:
            if isinstance(value, str):
                key = norm_doi(value).lower()
                if key:
                    old_dois.add(key)

    per_category = {
        letter: {"success": 0, "skip": 0, "error": 0}
        for letter, _ in CATEGORIES
    }
    seen_dois = set()
    dir_requests = 0
    ft_requests = 0

    with open("log.jsonl", "x", encoding="utf-8", newline="\n") as log_fp:
        for letter, expression in CATEGORIES:
            query = BASE_QUERY + " AND (" + expression + ")"
            search_url = BASE_SEARCH + "?" + urlencode(
                [
                    ("format", "json"),
                    ("pageSize", "22"),
                    ("resultType", "core"),
                    ("query", query),
                ]
            )

            reason = check_limits()
            if reason:
                log_entry(
                    log_fp,
                    code=letter,
                    url=search_url,
                    status="skipped",
                    skip=reason,
                )
                continue

            if dir_requests >= MAX_DIR_REQUESTS:
                log_entry(
                    log_fp,
                    code=letter,
                    url=search_url,
                    status="skipped",
                    skip="directory_limit",
                )
                continue

            dir_requests += 1
            body, start_dt, end_dt, err = fetch_url(search_url)
            if err:
                log_entry(
                    log_fp,
                    code=letter,
                    url=search_url,
                    start=start_dt,
                    end=end_dt,
                    status="error",
                    error=err,
                )
                continue

            raw_sha = hashlib.sha256(body).hexdigest()
            raw_file = letter + ".json"
            save_error = ""
            try:
                write_exclusive(raw_file, body)
            except FileExistsError:
                save_error = "file exists: " + raw_file
            except Exception as exc:
                save_error = "write error: {}: {}".format(type(exc).__name__, exc)

            if save_error:
                log_entry(
                    log_fp,
                    code=letter,
                    url=search_url,
                    start=start_dt,
                    end=end_dt,
                    status="error",
                    bytes=len(body),
                    sha256=raw_sha,
                    error=save_error[:300],
                )
                continue

            parse_error = ""
            results = []
            try:
                data = json.loads(body)
                result_list = data.get("resultList") if isinstance(data, dict) else None
                raw_results = (
                    result_list.get("result") if isinstance(result_list, dict) else None
                )
                if isinstance(raw_results, list):
                    results = raw_results[:22]
            except Exception as exc:
                parse_error = "invalid JSON: {}: {}".format(type(exc).__name__, exc)

            if parse_error:
                log_entry(
                    log_fp,
                    code=letter,
                    url=search_url,
                    start=start_dt,
                    end=end_dt,
                    status="error",
                    file=raw_file,
                    bytes=len(body),
                    sha256=raw_sha,
                    error=parse_error[:300],
                )
                continue

            log_entry(
                log_fp,
                code=letter,
                url=search_url,
                start=start_dt,
                end=end_dt,
                status="ok",
                file=raw_file,
                bytes=len(body),
                sha256=raw_sha,
            )
            body = None
            data = None

            for index, item in enumerate(results):
                code = "{}{:02d}".format(letter, index)
                if not isinstance(item, dict):
                    log_entry(
                        log_fp,
                        code=code,
                        status="skipped",
                        skip="invalid_result_item",
                    )
                    per_category[letter]["skip"] += 1
                    continue

                raw_doi = item.get("doi")
                raw_doi = raw_doi.strip() if isinstance(raw_doi, str) else ""
                raw_pmcid = item.get("pmcid")
                raw_pmcid = raw_pmcid.strip() if isinstance(raw_pmcid, str) else ""
                raw_title = item.get("title")
                raw_title = raw_title if isinstance(raw_title, str) else ""

                doi_value = norm_doi(raw_doi)
                doi_key = doi_value.lower()
                pmcid_ok = isinstance(raw_pmcid, str) and bool(
                    RE_PMCID.fullmatch(raw_pmcid)
                )
                ft_url = BASE_FT.format(raw_pmcid) if pmcid_ok else ""

                reason = check_limits()
                if reason:
                    log_entry(
                        log_fp,
                        code=code,
                        url=ft_url,
                        status="skipped",
                        pmcid=raw_pmcid,
                        doi=raw_doi,
                        skip=reason,
                    )
                    per_category[letter]["skip"] += 1
                    continue

                skip_reason = ""
                if not doi_value or not RE_DOI_PREFIX.match(doi_value):
                    skip_reason = "doi_prefix"
                elif not pmcid_ok:
                    skip_reason = "pmcid_invalid"
                elif doi_key in old_dois:
                    skip_reason = "old_doi"
                elif doi_key in seen_dois:
                    skip_reason = "duplicate_doi"
                else:
                    skip_reason = title_skip_reason(raw_title)

                if skip_reason:
                    log_entry(
                        log_fp,
                        code=code,
                        url=ft_url,
                        status="skipped",
                        pmcid=raw_pmcid,
                        doi=raw_doi,
                        skip=skip_reason,
                    )
                    per_category[letter]["skip"] += 1
                    continue

                seen_dois.add(doi_key)

                if ft_requests >= MAX_FT_REQUESTS:
                    log_entry(
                        log_fp,
                        code=code,
                        url=ft_url,
                        status="skipped",
                        pmcid=raw_pmcid,
                        doi=raw_doi,
                        skip="fulltext_limit",
                    )
                    per_category[letter]["skip"] += 1
                    continue

                ft_requests += 1
                xml_body, start_dt, end_dt, err = fetch_url(ft_url)
                if err:
                    log_entry(
                        log_fp,
                        code=code,
                        url=ft_url,
                        start=start_dt,
                        end=end_dt,
                        status="error",
                        pmcid=raw_pmcid,
                        doi=raw_doi,
                        error=err,
                    )
                    per_category[letter]["error"] += 1
                    continue

                if not xml_body:
                    log_entry(
                        log_fp,
                        code=code,
                        url=ft_url,
                        start=start_dt,
                        end=end_dt,
                        status="error",
                        pmcid=raw_pmcid,
                        doi=raw_doi,
                        error="empty response",
                    )
                    per_category[letter]["error"] += 1
                    continue

                xml_sha = hashlib.sha256(xml_body).hexdigest()
                xml_file = code + ".xml"
                write_error = ""
                try:
                    write_exclusive(xml_file, xml_body)
                except FileExistsError:
                    write_error = "file exists: " + xml_file
                except Exception as exc:
                    write_error = "write error: {}: {}".format(
                        type(exc).__name__, exc
                    )

                if write_error:
                    log_entry(
                        log_fp,
                        code=code,
                        url=ft_url,
                        start=start_dt,
                        end=end_dt,
                        status="error",
                        bytes=len(xml_body),
                        sha256=xml_sha,
                        pmcid=raw_pmcid,
                        doi=raw_doi,
                        error=write_error[:300],
                    )
                    per_category[letter]["error"] += 1
                    xml_body = None
                    continue

                log_entry(
                    log_fp,
                    code=code,
                    url=ft_url,
                    start=start_dt,
                    end=end_dt,
                    status="ok",
                    file=xml_file,
                    bytes=len(xml_body),
                    sha256=xml_sha,
                    pmcid=raw_pmcid,
                    doi=raw_doi,
                )
                per_category[letter]["success"] += 1
                xml_body = None

    for letter, _ in CATEGORIES:
        stats = per_category[letter]
        success = stats["success"]
        failure = stats["error"] + stats["skip"]
        print("{}: 成功 {}，失败 {}".format(letter, success, failure))


if __name__ == "__main__":
    main()
