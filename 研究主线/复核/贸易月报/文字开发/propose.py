#!/usr/bin/env python3
"""Offline rule-based candidate proposer for monthly goods-and-services releases."""

import json
import os
import re
import sys


MONTHS = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]
MONTH_CANON = {m.lower(): m for m in MONTHS}
MONTH = r"(?:" + "|".join(MONTHS) + r")"
NUM = r"\d+(?:\.\d+)?"


def canon_month(value):
    if not value:
        return ""
    low = value.lower()
    if low in MONTH_CANON:
        return MONTH_CANON[low]
    return value[:1].upper() + value[1:].lower()


def direction_value(word):
    low = word.lower()
    if low in {
        "up", "upward", "upwards", "higher", "more", "increase", "increased",
        "increases", "increasing", "rose", "rise", "rises", "rising", "grew",
        "grow", "grows", "growing", "gain", "gained", "gains", "advanced",
        "advance", "climbed", "climb", "jumped", "jump", "growth",
    }:
        return 1
    if low in {
        "down", "downward", "downwards", "lower", "less", "decrease",
        "decreased", "decreases", "decreasing", "fell", "fall", "falls",
        "falling", "declined", "decline", "declines", "declining", "dropped",
        "drop", "drops", "dropping", "reduction", "reduced", "slid",
        "slipped", "cut",
    }:
        return -1
    return 0


def sentence_spans(text):
    """Split into sentences while keeping exact offsets; periods stay in spans."""
    spans = []
    n = len(text)
    start = 0
    i = 0
    abbrevs = ("u.s.", "inc.", "no.", "vs.", "mr.", "mrs.", "dr.", "e.g.", "i.e.", "approx.", "st.")
    while i < n:
        ch = text[i]
        if ch in ".!?":
            if ch == "." and i > 0 and i + 1 < n and text[i - 1].isdigit() and text[i + 1].isdigit():
                i += 1
                continue
            if ch == ".":
                tail = text[max(0, i - 6):i + 1].lower()
                if any(tail.endswith(a) for a in abbrevs):
                    i += 1
                    continue
            if i + 1 == n or text[i + 1].isspace():
                end = i + 1
                spans.append((start, end))
                start = end
                while start < n and text[start].isspace():
                    start += 1
        i += 1
    if start < n:
        spans.append((start, n))
    cleaned = []
    for s, e in spans:
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        if s < e:
            cleaned.append((s, e))
    return cleaned


def trim_quote_end(text, start, end):
    end = min(len(text), end)
    while end > start and text[end - 1].isspace():
        end -= 1
    while end > start and text[end - 1] in ".,;:!?":
        end -= 1
        while end > start and text[end - 1].isspace():
            end -= 1
    return end


def make_quote(item, start, end):
    text = item.get("text", "")
    start = max(0, min(len(text), int(start)))
    end = max(start, min(len(text), int(end)))
    return [item.get("id"), start, end, text[start:end]]


def full_item_quote(item):
    text = item.get("text", "")
    return [item.get("id"), 0, len(text), text]


def has_month_word(month, text):
    if not month:
        return True
    pat = re.compile(r"(?<![A-Za-z])" + re.escape(month) + r"(?![A-Za-z])")
    return bool(pat.search(text))


# Reference month must be explicitly attached to a comparison phrase.
REF_RE = re.compile(
    r"(?i:\b(?:from|than|versus|vs\.?|compared\s+(?:with|to)|relative\s+to|over)\b)\s+"
    r"(?:(?:\$?\s*" + NUM + r"\s+billion(?:\s+dollars)?)\s+(?i:in)\s+)?"
    r"(?i:in\s+)?(?:the\s+)?(?P<month>" + MONTH + r")\b"
)


def find_reference(text, current):
    for m in REF_RE.finditer(text):
        month = canon_month(m.group("month"))
        trailing = text[m.end():]
        if re.match(r"\s+(?:19|20)\d{2}\b", trailing):
            continue
        if current and month.lower() == current.lower():
            continue
        return month
    return ""


# ----- M: headline total deficit -----
RE_B1 = re.compile(
    r"(?P<lead>(?i:The)\s+)?"
    r"(?i:goods\s+and\s+services\s+deficit)\s+"
    r"(?i:(?:was|is|totaled|stood\s+at))\s+"
    r"\$\s*(?P<repcur>" + NUM + r")\s+billion(?:\s+dollars)?\s+"
    r"(?i:in)\s+(?P<curmonth>" + MONTH + r")\s*,\s*"
    r"(?P<dir>(?i:up|down|increased|decreased|rose|fell|grew|declined|higher|lower|more|less))\s+"
    r"(?:(?P<lt>less\s+than)\s+)?\$\s*(?P<amount>" + NUM + r")\s+billion(?:\s+dollars)?\s+"
    r"(?i:from)\s+"
    r"(?:(?P<refmonthA>" + MONTH + r")(?:['\u2019]s)?\s+)?"
    r"\$\s*(?P<prev>" + NUM + r")\s+billion(?:\s+dollars)?"
    r"(?:\s+(?i:in)\s+(?P<refmonthB>" + MONTH + r"))?"
    r"(?P<tail>\s*,\s*(?i:revised))?"
)

RE_B_VERB = re.compile(
    r"(?P<lead>(?i:The)\s+)?"
    r"(?i:goods\s+and\s+services\s+deficit)\s+"
    r"(?P<dir>(?i:increased|decreased|rose|fell|grew|declined))\s+"
    r"(?:(?i:by)\s+)?(?:(?P<lt>less\s+than)\s+)?\$\s*(?P<amount>" + NUM + r")\s+billion(?:\s+dollars)?"
    r"(?:\s+(?i:to)\s+\$\s*(?P<cur>" + NUM + r")\s+billion)?"
    r"(?:\s+(?i:in)\s+(?P<curmonth>" + MONTH + r"))?"
    r"(?:\s+(?i:from)\s+(?:(?P<refmonthA>" + MONTH + r")(?:['\u2019]s)?\s+)?"
    r"\$\s*(?P<prev>" + NUM + r")\s+billion(?:\s+dollars)?"
    r"(?:\s+(?i:in)\s+(?P<refmonthB>" + MONTH + r"))?)?"
)


# ----- M: total exports/imports -----
RE_TOTAL_CHANGE = re.compile(
    r"(?P<amtlt>less\s+than\s+)?\$\s*(?P<amount>" + NUM + r")\s+billion(?:\s+dollars)?\s+"
    r"(?P<dir>(?i:more|less|higher|lower))\s+(?i:than)\s+"
    r"(?P<refmonth>" + MONTH + r")\s+(?P<kind>(?i:exports|imports))\b"
)

TOTAL_SUBJECT_PREFIX_RE = re.compile(
    r"(?:(?i:The|In)\s+)?(?:'?(?P<curmonth>" + MONTH + r")['\u2019]?s?\s*,?\s*)?"
    r"(?i:exports|imports)\s+(?i:were|was|totaled|stood\s+at)\s+\$"
)

RE_TOTAL_VERB = re.compile(
    r"(?P<subj>(?:(?i:The)\s+)?(?:"
    r"(?i:exports)\s+of\s+goods\s+and\s+services"
    r"|(?i:imports)\s+of\s+goods\s+and\s+services"
    r"|(?i:goods\s+and\s+services)\s+(?i:exports|imports)"
    r"|(?i:total)\s+(?i:exports|imports)"
    r"|(?i:exports|imports)"
    r"))\s+(?:(?i:were|was)\s+)?"
    r"(?P<dir>(?i:increased|decreased|rose|fell|grew|declined|dropped|up|down|higher|lower))\s+"
    r"(?:(?i:by)\s+)?(?:(?P<lt>less\s+than)\s+)?\$\s*(?P<amount>" + NUM + r")\s+billion(?:\s+dollars)?"
)

# ----- M: goods/services exports/imports -----
GS_SUBJ = (
    r"(?:"
    r"(?i:exports)\s+of\s+(?:(?i:goods|merchandise)(?!\s+and\s+services)|(?i:services))"
    r"|(?:(?i:goods|merchandise)|(?i:services))\s+(?i:exports)"
    r"|(?i:imports)\s+of\s+(?:(?i:goods|merchandise)(?!\s+and\s+services)|(?i:services))"
    r"|(?:(?i:goods|merchandise)|(?i:services))\s+(?i:imports)"
    r")"
)

RE_GS_VERB = re.compile(
    r"(?P<subj>(?:(?i:The)\s+)?"
    + GS_SUBJ +
    r")\s+(?:(?i:were|was)\s+)?"
    r"(?P<dir>(?i:increased|decreased|rose|fell|grew|declined|dropped|up|down|higher|lower))\s+"
    r"(?:(?i:by)\s+)?(?:(?P<lt>less\s+than)\s+)?\$\s*(?P<amount>" + NUM + r")\s+billion(?:\s+dollars)?"
)

RE_GS_INV_A = re.compile(
    r"(?P<lead>(?:(?i:an?|the)\s+)?)"
    r"(?P<dir>(?i:increase|decrease|rise|fall|drop|decline|gain|growth|reduction|jump|climb))\s+"
    r"(?:(?i:of)\s+)?(?:(?P<lt>less\s+than)\s+)?\$\s*(?P<amount>" + NUM + r")\s+billion(?:\s+dollars)?\s+"
    r"(?i:in)\s+(?P<subj>" + GS_SUBJ + r")"
)

RE_GS_INV_B = re.compile(
    r"(?P<lead>(?:(?i:an?|the)\s+)?)"
    r"(?:(?P<lt>less\s+than)\s+)?\$\s*(?P<amount>" + NUM + r")\s+billion(?:\s+dollars)?\s+"
    r"(?P<dir>(?i:increase|decrease|rise|fall|drop|decline|gain|growth|reduction|jump|climb))\s+"
    r"(?i:in)\s+(?P<subj>" + GS_SUBJ + r")"
)

RE_GS_INV_C = re.compile(
    r"(?P<subj>" + GS_SUBJ + r")\s+"
    r"(?i:posted|recorded|had|showed|saw|registered)\s+"
    r"(?:(?i:an?|the)\s+)?"
    r"(?P<dir>(?i:increase|decrease|rise|fall|drop|decline|gain|growth|reduction|jump|climb))\s+"
    r"(?i:of)\s+(?:(?P<lt>less\s+than)\s+)?\$\s*(?P<amount>" + NUM + r")\s+billion(?:\s+dollars)?"
)

RE_GS_INV_D = re.compile(
    r"(?P<subj>" + GS_SUBJ + r")\s+"
    r"(?i:posted|recorded|had|showed|saw|registered)\s+"
    r"(?:(?i:an?|the)\s+)?(?:(?P<lt>less\s+than)\s+)?\$\s*(?P<amount>" + NUM + r")\s+billion(?:\s+dollars)?\s+"
    r"(?P<dir>(?i:increase|decrease|rise|fall|drop|decline|gain|growth|reduction|jump|climb))"
)

# ----- M: reflected goods-deficit / services-surplus components -----
REFLECT_RE = re.compile(
    r"(?i:\bgoods\s+and\s+services\s+deficit\s+reflected\b)"
)


def find_component(sentence, noun_re):
    patterns = [
        re.compile(
            r"(?P<lead>(?:(?i:an?|the)\s+)?)"
            r"(?P<dir>(?i:increase|decrease|rise|fall|drop|decline|gain|growth|reduction|jump|climb))\s+"
            r"(?i:in)\s+(?:the\s+)?(?P<noun>" + noun_re + r")\s+"
            r"(?:(?i:of)\s+)?(?:(?P<lt>less\s+than)\s+)?\$\s*(?P<amount>" + NUM + r")\s+billion(?:\s+dollars)?"
            r"(?:\s+(?i:to)\s+\$\s*" + NUM + r"\s+billion)?"
        ),
        re.compile(
            r"(?P<lead>(?:(?i:an?|the)\s+)?)"
            r"(?P<dir>(?i:increase|decrease|rise|fall|drop|decline|gain|growth|reduction|jump|climb))\s+"
            r"(?:(?i:of)\s+)?(?:(?P<lt>less\s+than)\s+)?\$\s*(?P<amount>" + NUM + r")\s+billion(?:\s+dollars)?\s+"
            r"(?i:in)\s+(?:the\s+)?(?P<noun>" + noun_re + r")"
            r"(?:\s+(?i:to)\s+\$\s*" + NUM + r"\s+billion)?"
        ),
        re.compile(
            r"(?P<lead>(?:(?i:an?|the)\s+)?)"
            r"(?:(?P<lt>less\s+than)\s+)?\$\s*(?P<amount>" + NUM + r")\s+billion(?:\s+dollars)?\s+"
            r"(?P<dir>(?i:increase|decrease|rise|fall|drop|decline|gain|growth|reduction|jump|climb))\s+"
            r"(?i:in)\s+(?:the\s+)?(?P<noun>" + noun_re + r")"
            r"(?:\s+(?i:to)\s+\$\s*" + NUM + r"\s+billion)?"
        ),
        re.compile(
            r"(?:(?i:the)\s+)?(?P<noun>" + noun_re + r")\s+"
            r"(?P<dir>(?i:increased|decreased|rose|fell|grew|declined|dropped|up|down|higher|lower))\s+"
            r"(?:(?i:by)\s+)?(?:(?P<lt>less\s+than)\s+)?\$\s*(?P<amount>" + NUM + r")\s+billion(?:\s+dollars)?"
            r"(?:\s+(?i:to)\s+\$\s*" + NUM + r"\s+billion)?"
        ),
    ]
    for pat in patterns:
        m = pat.search(sentence)
        if m:
            return m
    return None


# ----- R: revisions to prior month's goods/services exports/imports -----
RE_REV_HEAD = re.compile(
    r"^\s*(?i:Revisions)\s+(?i:to)\s+(?P<month>" + MONTH + r")\b(.*)$"
)
RE_REVISIONS_ONLY = re.compile(r"^\s*(?i:Revisions)\s*:?\s*$")

RE_R = re.compile(
    r"(?P<subj>(?i:Exports|Imports)\s+of\s+(?i:goods|services)"
    r"|(?i:goods|services)\s+(?i:exports|imports))"
    r"\s+(?:(?i:were|was)\s+)?(?i:revised)\s+"
    r"(?P<dir>(?i:up|down|upward|downward|higher|lower))\s+"
    r"(?:(?i:by)\s+)?(?:(?P<lt>less\s+than)\s+)?\$\s*(?P<amount>" + NUM + r")\s+billion(?:\s+dollars)?"
)

COORD_RE = re.compile(
    r"(?i)(?:\s+(?:and|while|whereas|but)\s+(?=(?:the\s+)?(?:u\.s\.\s+)?"
    r"(?:goods|services|merchandise|exports|imports|total)\b)|;)"
)


def clause_end(sentence, match_end):
    m = COORD_RE.search(sentence, match_end)
    end = m.start() if m else len(sentence)
    return trim_quote_end(sentence, 0, end)


def subject_col_gs(subject):
    low = subject.lower()
    is_import = "import" in low
    is_service = "service" in low
    if is_import:
        return "J" if is_service else "I"
    return "G" if is_service else "F"


def item_excluded(text):
    low = text.lower()
    pat = (
        r"\b(?:average|averages|averaging|annual|annually|year[- ]to[- ]date|ytd|"
        r"cumulative|real|not\s+seasonally\s+adjusted|year[- ]over[- ]year|"
        r"three[- ]month|moving\s+average|monthly\s+average|census\s+basis)\b"
    )
    if re.search(pat, low):
        return True
    if re.search(r"\b(?:deficit|surplus|balance)\s+with\s+[A-Z]", text):
        return True
    return False


def sentence_excluded(text):
    low = text.lower()
    pat = (
        r"\b(?:average|averages|annual|annually|year[- ]to[- ]date|ytd|"
        r"cumulative|real|not\s+seasonally\s+adjusted|year[- ]over[- ]year|"
        r"three[- ]month|moving\s+average|census\s+basis)\b"
    )
    if re.search(pat, low):
        return True
    if re.search(r"\b(?:deficit|surplus|balance)\s+with\s+[A-Z]", text):
        return True
    if re.search(r"\b(?:19|20)\d{2}\b", text):
        if re.search(r"(?i)\b(?:from|than|compared|versus|period|year|over)\b[^.]{0,50}\b(?:19|20)\d{2}\b", text):
            return True
    return False


def classify_section(text):
    low = text.lower()
    if re.match(r"(?i)^real\b", text) or "real goods in" in low:
        return "real", True
    if "goods by selected countries" in low or "countries and areas" in low:
        return "regional", True
    if re.search(r"(?i)three[- ]month\s+moving\s+average|moving\s+average|monthly\s+average", text):
        return "averages", True
    if re.match(r"(?i)^(?:annual|year)\b", text):
        return "annual", True
    if re.match(r"(?i)^(?:exports|imports)\s*\(", text) or re.match(r"(?i)^exports,\s*imports\b", text):
        return "general", True
    return None, False


def propose(doc):
    if not isinstance(doc, list):
        return []

    # Find title and its month.
    title_item = None
    title_idx = None
    for i, item in enumerate(doc):
        if not isinstance(item, dict):
            continue
        text = item.get("text", "")
        if isinstance(text, str) and str(item.get("tag", "")).lower() == "title":
            title_item = item
            title_idx = i
            break
    if title_item is None:
        for i, item in enumerate(doc):
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                if "International Trade in Goods and Services" in item.get("text", ""):
                    title_item = item
                    title_idx = i
                    break
    title_text = title_item.get("text", "") if isinstance(title_item, dict) else ""
    mmonth = re.search(r"\b(" + MONTH + r")\b", title_text, re.I)
    current_doc = canon_month(mmonth.group(1)) if mmonth else ""
    if not current_doc:
        for item in doc:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                mm = re.search(r"\b(" + MONTH + r")\b", item.get("text", ""))
                if mm:
                    current_doc = canon_month(mm.group(1))
                    break

    title_q = full_item_quote(title_item) if isinstance(title_item, dict) else None

    candidates = []
    seq = 0

    def add_candidate(item, idx, start_abs, kind, col, direction, amount, lt,
                      current, reference, first_quote, uses=None,
                      heading_q=None, source_full_q=None):
        nonlocal seq
        if direction not in (1, -1):
            return
        if not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", str(amount)):
            return
        quotes = [first_quote]
        if current and not any(has_month_word(current, q[3]) for q in quotes):
            if title_q is not None:
                quotes.append(title_q)
        if reference and not any(has_month_word(reference, q[3]) for q in quotes):
            if heading_q is not None:
                quotes.append(heading_q)
            elif source_full_q is not None:
                if not any(q[0] == source_full_q[0] and q[1] == source_full_q[1] and q[2] == source_full_q[2] for q in quotes):
                    quotes.append(source_full_q)
        # Deduplicate context quotes.
        deduped = []
        for q in quotes:
            if not any(q[0] == x[0] and q[1] == x[1] and q[2] == x[2] for x in deduped):
                deduped.append(q)
        cand = {
            "kind": kind,
            "col": col,
            "direction": direction,
            "amount": str(amount),
            "lt": bool(lt),
            "current": current or "",
            "reference": reference or "",
            "quotes": deduped,
            "uses": list(uses or []),
        }
        seq += 1
        candidates.append(((idx, start_abs, seq), cand))

    mode = "general"
    rev_ctx = None

    for idx, item in enumerate(doc):
        if not isinstance(item, dict):
            continue
        text = item.get("text", "")
        if not isinstance(text, str):
            continue
        if idx == title_idx or str(item.get("tag", "")).lower() == "title":
            # A title block does not contain a change candidate.
            continue

        # Revision heading / revision section bookkeeping.
        mrev = RE_REV_HEAD.match(text)
        if mrev:
            mode = "revisions"
            rev_ctx = {
                "month": canon_month(mrev.group("month")),
                "heading_q": full_item_quote(item),
                "idx": idx,
            }
            continue
        if RE_REVISIONS_ONLY.match(text.strip()):
            mode = "revisions"
            rev_ctx = None
            continue
        new_mode, is_heading = classify_section(text.strip())
        if is_heading:
            mode = new_mode or mode
            if mode != "revisions":
                rev_ctx = None
            continue

        if mode in ("averages", "real", "regional", "annual"):
            continue
        if item_excluded(text):
            continue

        spans = sentence_spans(text)
        for sent_start, sent_end in spans:
            sentence = text[sent_start:sent_end]
            if sentence_excluded(sentence):
                continue
            full_q = [item.get("id"), sent_start, sent_end, sentence]

            if mode == "revisions":
                if rev_ctx is None:
                    continue
                for m in RE_R.finditer(sentence):
                    subj = m.group("subj")
                    low_subj = subj.lower()
                    is_import = "import" in low_subj
                    is_service = "service" in low_subj
                    if is_import:
                        col = "J" if is_service else "I"
                    else:
                        col = "G" if is_service else "F"
                    dirn = direction_value(m.group("dir"))
                    amt = m.group("amount")
                    lt = bool(m.groupdict().get("lt"))
                    qstart = sent_start + m.start()
                    qend_local = clause_end(sentence, m.end())
                    qend = sent_start + qend_local
                    first_q = [item.get("id"), qstart, qend, text[qstart:qend]]
                    ref = rev_ctx.get("month") or find_reference(sentence, current_doc)
                    add_candidate(
                        item, idx, qstart, "R", col, dirn, amt, lt,
                        current_doc, ref, first_q,
                        uses=[], heading_q=rev_ctx.get("heading_q"),
                        source_full_q=full_q,
                    )
                continue

            # General monthly section.
            # 1) Reflected total-deficit explanation with two coordinated components.
            if REFLECT_RE.search(sentence):
                mg = find_component(sentence, r"(?i:goods\s+deficit)")
                ms = find_component(sentence, r"(?i:services\s+surplus)")
                if mg or ms:
                    use_list = []
                    if mg and ms:
                        first_m, second_m = (mg, ms) if mg.start() < ms.start() else (ms, mg)
                        between = sentence[first_m.end():second_m.start()]
                        if re.search(r"(?i)\band\b", between):
                            use_list = [full_q]
                    if mg:
                        dirn = direction_value(mg.group("dir"))
                        amt = mg.group("amount")
                        lt = bool(mg.groupdict().get("lt"))
                        qstart = sent_start + mg.start()
                        qend = sent_start + trim_quote_end(sentence, mg.start(), mg.end())
                        first_q = [item.get("id"), qstart, qend, text[qstart:qend]]
                        ref = find_reference(sentence, current_doc)
                        add_candidate(
                            item, idx, qstart, "M", "C", dirn, amt, lt,
                            current_doc, ref, first_q,
                            uses=use_list, source_full_q=full_q,
                        )
                    if ms:
                        dirn = direction_value(ms.group("dir"))
                        amt = ms.group("amount")
                        lt = bool(ms.groupdict().get("lt"))
                        qstart = sent_start + ms.start()
                        qend = sent_start + trim_quote_end(sentence, ms.start(), ms.end())
                        first_q = [item.get("id"), qstart, qend, text[qstart:qend]]
                        ref = find_reference(sentence, current_doc)
                        add_candidate(
                            item, idx, qstart, "M", "D", dirn, amt, lt,
                            current_doc, ref, first_q,
                            uses=use_list, source_full_q=full_q,
                        )

            # 2) Headline goods-and-services deficit (first-paragraph up/down from).
            for m in RE_B1.finditer(sentence):
                dirn = direction_value(m.group("dir"))
                amt = m.group("amount")
                lt = bool(m.groupdict().get("lt"))
                qstart = sent_start + m.start()
                qend = sent_start + trim_quote_end(sentence, m.start(), m.end())
                first_q = [item.get("id"), qstart, qend, text[qstart:qend]]
                ref = ""
                if m.groupdict().get("refmonthA"):
                    ref = canon_month(m.group("refmonthA"))
                elif m.groupdict().get("refmonthB"):
                    ref = canon_month(m.group("refmonthB"))
                else:
                    ref = find_reference(sentence, current_doc)
                add_candidate(
                    item, idx, qstart, "M", "B", dirn, amt, lt,
                    current_doc, ref, first_q, uses=[], source_full_q=full_q,
                )

            for m in RE_B_VERB.finditer(sentence):
                dirn = direction_value(m.group("dir"))
                amt = m.group("amount")
                lt = bool(m.groupdict().get("lt"))
                qstart = sent_start + m.start()
                qend_local = clause_end(sentence, m.end())
                qend = sent_start + qend_local
                first_q = [item.get("id"), qstart, qend, text[qstart:qend]]
                ref = ""
                if m.groupdict().get("refmonthA"):
                    ref = canon_month(m.group("refmonthA"))
                elif m.groupdict().get("refmonthB"):
                    ref = canon_month(m.group("refmonthB"))
                else:
                    ref = find_reference(sentence, current_doc)
                add_candidate(
                    item, idx, qstart, "M", "B", dirn, amt, lt,
                    current_doc, ref, first_q, uses=[], source_full_q=full_q,
                )

            # 3) Total exports/imports with "$n billion more/less than <Month> exports/imports".
            for m in RE_TOTAL_CHANGE.finditer(sentence):
                kind = m.group("kind").lower()
                col = "E" if kind.startswith("export") else "H"
                dirn = direction_value(m.group("dir"))
                amt = m.group("amount")
                lt = bool(m.groupdict().get("amtlt"))
                # Locate current-period subject for a minimal full clause.
                prefix = sentence[:m.start()]
                smatches = list(TOTAL_SUBJECT_PREFIX_RE.finditer(prefix))
                if smatches:
                    qstart_local = smatches[-1].start()
                else:
                    qstart_local = 0
                qend_local = clause_end(sentence, m.end())
                qstart = sent_start + qstart_local
                qend = sent_start + qend_local
                first_q = [item.get("id"), qstart, qend, text[qstart:qend]]
                ref = canon_month(m.group("refmonth"))
                add_candidate(
                    item, idx, qstart, "M", col, dirn, amt, lt,
                    current_doc, ref, first_q, uses=[], source_full_q=full_q,
                )

            # 4) Total exports/imports in increased/decreased/to form.
            for m in RE_TOTAL_VERB.finditer(sentence):
                subj_raw = m.group("subj")
                subj_low = subj_raw.lower().strip()
                if subj_low.startswith("the "):
                    subj_low = subj_low[4:]
                if subj_low in ("exports", "imports"):
                    prefix = sentence[:m.start()]
                    if re.search(r"(?i)(?:goods|services|merchandise)\s*$", prefix):
                        continue
                # Avoid total match beginning after a goods/services subject.
                if m.start() > 0 and sentence[m.start() - 1].isalnum():
                    continue
                col = "H" if "import" in subj_low else "E"
                dirn = direction_value(m.group("dir"))
                amt = m.group("amount")
                lt = bool(m.groupdict().get("lt"))
                qstart = sent_start + m.start()
                qend = sent_start + clause_end(sentence, m.end())
                first_q = [item.get("id"), qstart, qend, text[qstart:qend]]
                ref = find_reference(sentence, current_doc)
                add_candidate(
                    item, idx, qstart, "M", col, dirn, amt, lt,
                    current_doc, ref, first_q, uses=[], source_full_q=full_q,
                )

            # 5) Goods/services exports/imports in increased/decreased/to form.
            for m in RE_GS_VERB.finditer(sentence):
                col = subject_col_gs(m.group("subj"))
                dirn = direction_value(m.group("dir"))
                amt = m.group("amount")
                lt = bool(m.groupdict().get("lt"))
                qstart = sent_start + m.start()
                qend = sent_start + clause_end(sentence, m.end())
                first_q = [item.get("id"), qstart, qend, text[qstart:qend]]
                ref = find_reference(sentence, current_doc)
                add_candidate(
                    item, idx, qstart, "M", col, dirn, amt, lt,
                    current_doc, ref, first_q, uses=[], source_full_q=full_q,
                )

            # 6) Inverted goods/services change phrasings.
            for pat in (RE_GS_INV_A, RE_GS_INV_B, RE_GS_INV_C, RE_GS_INV_D):
                for m in pat.finditer(sentence):
                    col = subject_col_gs(m.group("subj"))
                    dirn = direction_value(m.group("dir"))
                    amt = m.group("amount")
                    lt = bool(m.groupdict().get("lt"))
                    qstart = sent_start + m.start()
                    qend = sent_start + clause_end(sentence, m.end())
                    first_q = [item.get("id"), qstart, qend, text[qstart:qend]]
                    ref = find_reference(sentence, current_doc)
                    add_candidate(
                        item, idx, qstart, "M", col, dirn, amt, lt,
                        current_doc, ref, first_q, uses=[], source_full_q=full_q,
                    )

    # Deduplicate exact candidates and keep source order.
    seen = set()
    ordered = []
    for (idx, start, seqno), cand in sorted(candidates, key=lambda x: (x[0][0], x[0][1], x[0][2])):
        fq = cand["quotes"][0] if cand["quotes"] else None
        key = (
            cand["kind"], cand["col"], cand["direction"], cand["amount"], cand["lt"],
            cand["current"], cand["reference"],
            tuple((q[0], q[1], q[2]) for q in cand["quotes"]),
            tuple((q[0], q[1], q[2]) for q in cand["uses"]),
        )
        if key in seen:
            continue
        seen.add(key)
        ordered.append(cand)
    return ordered


def main(argv):
    if len(argv) != 3:
        return 2
    input_dir, output_path = argv[1], argv[2]
    result = {}
    try:
        entries = sorted(os.listdir(input_dir))
    except OSError:
        entries = []
    for name in entries:
        if not name.lower().endswith(".json"):
            continue
        path = os.path.join(input_dir, name)
        if not os.path.isfile(path):
            continue
        with open(path, "r", encoding="utf-8") as f:
            doc = json.load(f)
        result[os.path.splitext(name)[0]] = propose(doc)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
