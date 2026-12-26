#!/usr/bin/env python3
"""Fetch public Europe PMC metadata and full-text XML for the specified task."""

import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.parsers.expat
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path.cwd()
SEARCH_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
FULLTEXT_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML"
ALLOWED_HOST = "www.ebi.ac.uk"
DOI_PREFIX = "10.1371/journal.pone."
PMCID_RE = re.compile(r"PMC[0-9]+")
REQUEST_TIMEOUT = 45
MIN_REQUEST_INTERVAL = 1.05
TOTAL_TIME_BUDGET = 1140.0
MIN_REMAINING_TO_START = 50.0

CATEGORIES = ("h", "t", "i")
QUERIES = {
    "h": 'JOURNAL:"PLoS One" AND OPEN_ACCESS:Y AND HAS_FT:Y AND FIRST_PDATE:[2020-01-01 TO 2025-12-31] AND (TITLE:"housing prices" OR TITLE:"housing affordability")',
    "t": 'JOURNAL:"PLoS One" AND OPEN_ACCESS:Y AND HAS_FT:Y AND FIRST_PDATE:[2020-01-01 TO 2025-12-31] AND (TITLE:"public transport" OR TITLE:"urban mobility")',
    "i": 'JOURNAL:"PLoS One" AND OPEN_ACCESS:Y AND HAS_FT:Y AND FIRST_PDATE:[2020-01-01 TO 2025-12-31] AND (TITLE:"income inequality" OR TITLE:"intergenerational mobility")',
}

START_MONOTONIC = time.monotonic()
LAST_REQUEST_END = [None]


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def allowed_url(url):
    parts = urllib.parse.urlsplit(url)
    return (
        parts.scheme == "https"
        and parts.hostname == ALLOWED_HOST
        and parts.port in (None, 443)
        and parts.username is None
        and parts.password is None
    )


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


OPENER = urllib.request.build_opener(NoRedirect())


def pace():
    if LAST_REQUEST_END[0] is not None:
        wait = MIN_REQUEST_INTERVAL - (time.monotonic() - LAST_REQUEST_END[0])
        if wait > 0:
            time.sleep(wait + 0.05)


def remaining_budget():
    return TOTAL_TIME_BUDGET - (time.monotonic() - START_MONOTONIC)


def http_get_to_file(url, target_name, category, kind, index):
    meta = {
        "category": category,
        "kind": kind,
        "index": index,
        "url": url,
        "utc": None,
        "utc_end": None,
        "http_status": None,
        "saved_filename": None,
        "raw_bytes": 0,
        "sha256": None,
        "elapsed_ms": None,
        "error": None,
        "validation_error": None,
    }
    if not allowed_url(url):
        meta["error"] = "blocked_non_allowlisted_url"
        return meta, False

    pace()
    if remaining_budget() < MIN_REMAINING_TO_START:
        meta["utc"] = utc_now()
        meta["utc_end"] = meta["utc"]
        meta["error"] = "overall_time_budget_guard"
        return meta, False

    meta["utc"] = utc_now()
    request_started = time.monotonic()
    target_path = ROOT / target_name
    resp = None
    digest = hashlib.sha256()
    byte_count = 0
    response_received = False
    try:
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": "get.py/1.0 (public Europe PMC retrieval)",
                "Accept": "application/json, application/xml;q=0.9, */*;q=0.1",
                "Accept-Encoding": "identity",
            },
            method="GET",
        )
        try:
            resp = OPENER.open(req, timeout=REQUEST_TIMEOUT)
            status = resp.getcode()
            if status is None:
                status = 200
            response_received = True
        except urllib.error.HTTPError as exc:
            resp = exc
            status = exc.code
            response_received = True
            if 300 <= status < 400:
                meta["error"] = "redirect_not_followed"
            else:
                meta["error"] = "http_status_%s" % status
        except Exception as exc:
            meta["error"] = "request_error:%s:%s" % (type(exc).__name__, exc)
            return meta, False

        meta["http_status"] = status
        try:
            with open(target_path, "wb") as out:
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    out.write(chunk)
                    digest.update(chunk)
                    byte_count += len(chunk)
        except Exception as exc:
            stream_error = "stream_error:%s:%s" % (type(exc).__name__, exc)
            if meta["error"]:
                meta["error"] += ";" + stream_error
            else:
                meta["error"] = stream_error

        if target_path.exists():
            meta["saved_filename"] = target_path.name
        meta["raw_bytes"] = byte_count
        meta["sha256"] = digest.hexdigest() if (response_received or target_path.exists()) else None

        if meta["error"] is None:
            if status is None or not (200 <= status < 300):
                meta["error"] = "http_status_%s" % status
            elif byte_count == 0:
                meta["error"] = "empty_response"
        return meta, target_path.exists()
    finally:
        if resp is not None:
            try:
                resp.close()
            except Exception:
                pass
        LAST_REQUEST_END[0] = time.monotonic()
        meta["utc_end"] = utc_now()
        meta["elapsed_ms"] = int(round((time.monotonic() - request_started) * 1000))


# Titles are screened only for clearly out-of-scope directions. These
# substitutions remove non-medical uses of otherwise ambiguous words.
TITLE_SCRUB_PATTERNS = [
    re.compile(r"\b(?:financial|economic|fiscal|banking|credit|market|budget(?:ary)?)\s+health\b", re.I),
    re.compile(
        r"\bhealth\s+of\s+(?:the\s+)?(?:economy|housing\s+market|mortgage\s+market|banking\s+(?:sector|system)|financial\s+system|credit\s+market|public\s+finances?)\b",
        re.I,
    ),
    re.compile(r"\b(?:great|global|economic|financial|world|post-?war|agricultural)\s+depression\b", re.I),
    re.compile(r"\bdepression\s+of\s+(?:the\s+)?(?:18|19|20)\d{2}s?\b", re.I),
    re.compile(r"\bpatient\s+capital\b", re.I),
    re.compile(r"\brat\s+race\b", re.I),
]

TITLE_RULES = [
    (
        "medical_or_disease",
        re.compile(
            r"\b(?:"
            r"health|healthcare|health-care|healthy|medical|medicine|medicines?|medication|medications|"
            r"pharma(?:ceutical|ceuticals)?|clinical|clinics?|hospitals?|patients?|physicians?|"
            r"nurs(?:e|es|ing)|surger(?:y|ies)|surgical|"
            r"diagnos(?:is|es|tic|tics)|therap(?:y|ies|eutic|eutics)|"
            r"vaccin(?:e|es|ation|ations|ated)|immuni[sz]\w*|"
            r"disease(?:s)?|illness(?:es)?|disorder(?:s)?|syndrome(?:s)?|"
            r"infection(?:s)?|infectious|infected|virus(?:es)?|viral|"
            r"cancer(?:s)?|tumou?rs?|diabet(?:es|ic)|obes(?:e|ity)|"
            r"covid(?:-?19)?|sars(?:-?cov(?:-?2)?)?|coronavirus(?:es)?|pandemic(?:s)?|epidemic(?:s)?|"
            r"mortality|morbidity|deaths?|suicid(?:e|es|al)|"
            r"depress(?:ion|ions|ive)|anxiety|psychiatric|psychiatry|psychology|psychological|"
            r"drugs?|opioids?|smoking|tobacco|alcohol(?:ic)?|hiv(?:\s*/\s*aids)?|"
            r"tuberculosis|malaria|cardiovascular|hypertension|stroke|dementia|alzheimer(?:'s)?|"
            r"autism|adhd|disabilit(?:y|ies)|disabled|injur(?:y|ies)|"
            r"pregnan(?:cy|t)|prenatal|preterm|neonatal|birth outcomes?|low birth weight|"
            r"nutrition(?:al)?|diet(?:ary)?|physical activity|sedentary|dental|oral health|"
            r"life expectancy|contracept\w*|abortion|epidemiolog\w*|patholog\w*|"
            r"hematolog\w*|immunolog\w*|histolog\w*|cytolog\w*"
            r")\b",
            re.I,
        ),
    ),
    (
        "biomedical_experiment",
        re.compile(
            r"\b(?:"
            r"genes?|genetic|genetics|genome|genomes|genomic|genomics|dna|rna|genotyp\w*|phenotyp\w*|"
            r"proteins?|enzymes?|molecular|biomarkers?|"
            r"bacteri(?:a|um|al)|microb(?:e|es|ial|iology|iome|iota)|fung(?:us|i|al)|pathogens?|pathogenic|"
            r"antibod(?:y|ies)|antigens?|hormones?|metaboli(?:c|sm)|"
            r"cellular|stem[- ]cells?|t[- ]cells?|b[- ]cells?|blood cells?|immune cells?|host cells?|"
            r"tumou?r cells?|cancer cells?|cell lines?|cell membranes?|cell proliferation|cell death|"
            r"cell signaling|cell signalling|single[- ]cell|"
            r"mice|mouse model|rats?|zebrafish|drosophila|caenorhabditis|animal models?|laboratory animals?|"
            r"animal experiments?|animal studies|"
            r"in vitro|in vivo|ex vivo|assays?|biops(?:y|ies)|tissues?|organs?|organelles?|organisms?|"
            r"blood|serum|plasma|urine|"
            r"immune system|immune response|immune function|autoimmune|"
            r"neuron(?:s|al)?|synap(?:se|ses|tic)|"
            r"cell cultures?|bacterial cultures?|tissue cultures?|"
            r"next[- ]generation sequencing|whole[- ]genome|"
            r"gene sequencing|genome sequencing|dna sequencing|rna sequencing|exome sequencing|transcriptome|"
            r"crispr|pcr|chromatography|spectrometry|"
            r"species|biodiversity"
            r")\b",
            re.I,
        ),
    ),
    (
        "cyber_attack_or_security",
        re.compile(
            r"\b(?:"
            r"cyber(?:security|attack\w*|crime\w*|defen[cs]e\w*|threat\w*|war\w*|bullying|victimization|harassment)?|"
            r"malware|ransomware|spyware|adware|phishing|botnets?|keyloggers?|rootkits?|trojans?|"
            r"ddos|denial[- ]of[- ]service|intrusion (?:detection|prevention)|firewalls?|"
            r"hack(?:er|ers|ing|ed)?|"
            r"network (?:security|attacks?|intrusions?|defen[cs]e)|"
            r"(?:information|computer|data|software|network) security|"
            r"(?:security|software) vulnerabilit(?:y|ies)|zero[- ]day|"
            r"computer virus(?:es)?|exploit code|"
            r"password(?:s)?|passphrases?|passcodes?|authentication|"
            r"public[- ]key|private[- ]key|digital signatures?"
            r")\b",
            re.I,
        ),
    ),
    (
        "cryptography",
        re.compile(
            r"\b(?:"
            r"encrypt(?:ion|ions|ed|ing)?|decrypt(?:ion|ions|ed|ing)?|"
            r"cryptograph\w*|cryptanalysis|cryptosystems?|"
            r"cipher(?:s|text|texts)?|plaintext|"
            r"hash functions?|digital signatures?|quantum cryptography"
            r")\b",
            re.I,
        ),
    ),
    (
        "crypto_or_blockchain",
        re.compile(
            r"\b(?:blockchains?|bitcoin|cryptocurrenc(?:y|ies)|crypto[- ]?assets?|cryptocoins?|"
            r"ethereum|stablecoins?|smart contracts?|non[- ]fungible tokens?|nfts?)\b",
            re.I,
        ),
    ),
]


def screen_title(title):
    scrubbed = title
    for pattern in TITLE_SCRUB_PATTERNS:
        scrubbed = pattern.sub(" ", scrubbed)
    hits = []
    seen = set()
    for category, pattern in TITLE_RULES:
        match = pattern.search(scrubbed)
        if match:
            term = re.sub(r"\s+", " ", match.group(0)).strip()[:80]
            hit = "%s:%s" % (category, term)
            if hit.lower() not in seen:
                seen.add(hit.lower())
                hits.append(hit)
    return hits


def extract_search_results(category, meta):
    path = ROOT / (category + ".json")
    if meta["error"] is not None:
        return None
    try:
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except Exception as exc:
        message = "invalid_json:%s:%s" % (type(exc).__name__, exc)
        meta["validation_error"] = message
        return None

    if not isinstance(payload, dict):
        meta["validation_error"] = "json_root_is_not_object"
        return None
    result_list = payload.get("resultList")
    if not isinstance(result_list, dict):
        meta["validation_error"] = "missing_or_invalid_resultList"
        return None
    results = result_list.get("result")
    if not isinstance(results, list):
        meta["validation_error"] = "missing_or_invalid_resultList.result"
        return None
    if len(results) == 0:
        meta["validation_error"] = "empty_result_list"
        return None

    selected = results[:8]
    return {
        "hit_count": payload.get("hitCount"),
        "returned_count": len(results),
        "considered_count": len(selected),
        "items": selected,
    }


def validate_xml_file(path):
    root_name = []
    parser = xml.parsers.expat.ParserCreate()

    def start_element(name, attrs):
        if not root_name:
            root_name.append(name)

    parser.StartElementHandler = start_element
    try:
        with open(path, "rb") as handle:
            while True:
                chunk = handle.read(65536)
                if not chunk:
                    break
                parser.Parse(chunk, False)
        parser.Parse(b"", True)
    except Exception as exc:
        return None, "invalid_xml:%s:%s" % (type(exc).__name__, exc)

    if not root_name:
        return None, "invalid_xml:missing_root_element"
    local_name = root_name[0].rsplit(":", 1)[-1].lower()
    if local_name not in ("article", "pmc-articleset", "articleset"):
        return local_name, "unexpected_xml_root:%s" % local_name
    return local_name, None


def write_log(log_data):
    with open(ROOT / "log.json", "w", encoding="utf-8") as handle:
        json.dump(log_data, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def main():
    log_data = {
        "started_utc": utc_now(),
        "finished_utc": None,
        "scope": {
            "allowed_host": ALLOWED_HOST,
            "categories": list(CATEGORIES),
            "page_size": 8,
            "request_timeout_seconds": REQUEST_TIMEOUT,
            "minimum_request_interval_seconds": MIN_REQUEST_INTERVAL,
            "max_independent_fulltext_requests": 24,
            "doi_prefix": DOI_PREFIX,
            "pmcid_pattern": "PMC[0-9]+",
        },
        "search_summary": {},
        "requests": [],
        "skipped": [],
        "exceptions": [],
        "summary": {},
    }
    requests_log = log_data["requests"]
    skipped_log = log_data["skipped"]
    exceptions_log = log_data["exceptions"]
    search_payloads = {}
    candidates = []

    for category in CATEGORIES:
        params = [
            ("query", QUERIES[category]),
            ("format", "json"),
            ("pageSize", "8"),
            ("resultType", "core"),
        ]
        url = SEARCH_URL + "?" + urllib.parse.urlencode(params)
        meta, file_exists = http_get_to_file(url, category + ".json", category, "search", None)
        parsed = extract_search_results(category, meta)
        requests_log.append(meta)
        if meta["error"] or meta["validation_error"]:
            message = meta["error"] or meta["validation_error"]
            exceptions_log.append(
                {
                    "category": category,
                    "kind": "search",
                    "index": None,
                    "url": url,
                    "utc": meta["utc"],
                    "http_status": meta["http_status"],
                    "saved_filename": meta["saved_filename"],
                    "error": message,
                }
            )
        if parsed is not None:
            search_payloads[category] = parsed
            log_data["search_summary"][category] = {
                "hit_count": parsed["hit_count"],
                "returned_count": parsed["returned_count"],
                "considered_count": parsed["considered_count"],
            }
        else:
            search_payloads[category] = None
            log_data["search_summary"][category] = {
                "hit_count": None,
                "returned_count": 0,
                "considered_count": 0,
            }

    for category in CATEGORIES:
        parsed = search_payloads.get(category)
        if parsed is None:
            continue
        for index, item in enumerate(parsed["items"]):
            if not isinstance(item, dict):
                skipped_log.append(
                    {
                        "category": category,
                        "index": index,
                        "doi": None,
                        "pmcid": None,
                        "reason": "result_item_is_not_an_object",
                    }
                )
                continue

            doi_value = item.get("doi")
            pmcid_value = item.get("pmcid")
            reasons = []
            if not isinstance(doi_value, str):
                reasons.append("doi_missing_or_not_string")
            elif not doi_value.startswith(DOI_PREFIX):
                reasons.append("doi_prefix_not_10.1371/journal.pone.")

            if not isinstance(pmcid_value, str):
                reasons.append("pmcid_missing_or_not_string")
            elif PMCID_RE.fullmatch(pmcid_value) is None:
                reasons.append("pmcid_not_fullmatch_PMC[0-9]+")

            if reasons:
                skipped_log.append(
                    {
                        "category": category,
                        "index": index,
                        "doi": doi_value if isinstance(doi_value, str) else None,
                        "pmcid": pmcid_value if isinstance(pmcid_value, str) else None,
                        "reason": ";".join(reasons),
                    }
                )
                continue

            title_value = item.get("title")
            if not isinstance(title_value, str) or not title_value.strip():
                skipped_log.append(
                    {
                        "category": category,
                        "index": index,
                        "doi": doi_value,
                        "pmcid": pmcid_value,
                        "reason": "title_missing_or_empty",
                    }
                )
                continue

            title_hits = screen_title(title_value)
            if title_hits:
                skipped_log.append(
                    {
                        "category": category,
                        "index": index,
                        "doi": doi_value,
                        "pmcid": pmcid_value,
                        "reason": "title_off_topic:" + "|".join(title_hits),
                    }
                )
                continue

            candidates.append(
                {
                    "category": category,
                    "index": index,
                    "doi": doi_value,
                    "pmcid": pmcid_value,
                    "url": FULLTEXT_URL.format(pmcid=pmcid_value),
                }
            )

    success_count = 0
    for candidate in candidates:
        category = candidate["category"]
        index = candidate["index"]
        base = "%s%d" % (category, index)
        part_name = base + ".part"
        final_name = base + ".xml"
        failed_name = base + ".failed"
        url = candidate["url"]

        meta, part_exists = http_get_to_file(url, part_name, category, "fulltext", index)
        part_path = ROOT / part_name
        final_path = ROOT / final_name
        failed_path = ROOT / failed_name

        if meta["error"] is None:
            if part_exists:
                root_name, validation_error = validate_xml_file(part_path)
                if validation_error is None:
                    os.replace(part_path, final_path)
                    meta["saved_filename"] = final_name
                    meta["validation_error"] = None
                    meta["xml_root"] = root_name
                    success_count += 1
                else:
                    os.replace(part_path, failed_path)
                    meta["saved_filename"] = failed_name
                    meta["validation_error"] = validation_error
            else:
                meta["validation_error"] = "response_not_saved"
        else:
            if part_exists:
                os.replace(part_path, failed_path)
                meta["saved_filename"] = failed_name
            else:
                meta["saved_filename"] = None

        requests_log.append(meta)
        if meta["error"] or meta["validation_error"]:
            exceptions_log.append(
                {
                    "category": category,
                    "kind": "fulltext",
                    "index": index,
                    "url": url,
                    "utc": meta["utc"],
                    "http_status": meta["http_status"],
                    "saved_filename": meta["saved_filename"],
                    "error": meta["error"] or meta["validation_error"],
                }
            )

    log_data["finished_utc"] = utc_now()
    log_data["summary"] = {
        "remaining_budget_seconds": round(remaining_budget(), 2),
        "success_count": success_count,
        "exception_count": len(exceptions_log),
        "skip_count": len(skipped_log),
        "file_count": None,
    }
    write_log(log_data)

    file_count = 0
    with os.scandir(ROOT) as entries:
        for entry in entries:
            if entry.is_file():
                file_count += 1
    log_data["summary"]["file_count"] = file_count
    write_log(log_data)

    printable = {
        "file_count": file_count,
        "success_count": success_count,
        "exception_count": len(exceptions_log),
        "exceptions": [
            {
                "category": item.get("category"),
                "kind": item.get("kind"),
                "index": item.get("index"),
                "http_status": item.get("http_status"),
                "error": item.get("error"),
            }
            for item in exceptions_log
        ],
    }
    print(json.dumps(printable, ensure_ascii=False))


if __name__ == "__main__":
    main()
