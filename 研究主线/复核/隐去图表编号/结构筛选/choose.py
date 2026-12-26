import json
import re
from pathlib import Path
import xml.etree.ElementTree as ET

XML_LANG = "{http://www.w3.org/XML/1998/namespace}lang"
RUN_RE = re.compile(r"[A-Za-z]+")
TITLE_RE = re.compile(r"(?<![A-Za-z])(?:results?|findings?)(?![A-Za-z])", re.IGNORECASE)
PLAIN_CITE_RE = re.compile(r"(?<![A-Za-z])(?:fig(?:ure)?s?|tables?)\.?\s*\d", re.IGNORECASE)
DASH_TEXT_RE = re.compile(r"[\s\-–—−]+")

SKIP_PARA_TAGS = frozenset({
    "fig", "table-wrap", "table", "disp-formula", "inline-formula", "math",
    "xref", "ext-link", "supplementary-material", "supplementary-materials",
    "graphic", "media", "alternatives", "object-id",
})

PARA_EXCLUDE_TAGS = frozenset({
    "fig", "table-wrap", "table", "table-wrap-foot", "app", "app-group",
    "appendix", "ref-list", "ref", "mixed-citation", "citation", "disp-quote",
    "quote", "blockquote", "boxed-text", "box", "notes", "note", "list",
    "list-item", "def-list", "def-item", "supplementary-material",
    "supplementary-materials", "fn-group", "fn", "footnote",
})

PARA_EXCLUDE_SEC_TYPES = frozenset({
    "appendix", "app", "supplementary-material", "supplementary-materials",
    "ref-list", "notes", "note",
})

OBJECT_EXCLUDE_TAGS = frozenset({
    "fig", "table-wrap", "table", "app", "app-group", "appendix",
    "supplementary-material", "supplementary-materials", "supp",
})

OBJECT_EXCLUDE_SEC_TYPES = frozenset({
    "appendix", "app", "supplementary-material", "supplementary-materials",
})

REASON_NOT_RESEARCH = "not_research_article"
REASON_LANGUAGE = "unsupported_language"
REASON_DOI = "doi_missing"
REASON_JOURNAL = "journal_missing"
REASON_PARA_COUNT = "paragraph_count_insufficient"
REASON_RUNS = "english_runs_insufficient"
REASON_OBJ_COUNT = "object_count_out_of_range"
REASON_OBJ_ID_MISSING = "object_id_missing"
REASON_OBJ_ID_DUP = "object_id_duplicate"
REASON_CAPTION = "caption_too_short"
REASON_WINDOW = "window_refs_insufficient"


def local_name(tag):
    if isinstance(tag, str) and "}" in tag:
        return tag.rsplit("}", 1)[1]
    return tag


def de_tag_text(el):
    return "".join(el.itertext())


def visible_text(el):
    parts = []
    if el.text:
        parts.append(el.text)
    for ch in list(el):
        if local_name(ch.tag) not in SKIP_PARA_TAGS:
            parts.append(visible_text(ch))
        if ch.tail:
            parts.append(ch.tail)
    return "".join(parts)


def collect_pieces(el):
    pieces = []
    if el.text:
        pieces.append(("text", el.text))
    for ch in list(el):
        ln = local_name(ch.tag)
        if ln == "xref":
            rt = (ch.get("ref-type") or "").strip().lower()
            if rt in ("fig", "table"):
                pieces.append(("xref", ch))
            else:
                txt = de_tag_text(ch)
                if txt:
                    pieces.append(("text", txt))
        elif ln in SKIP_PARA_TAGS:
            pass
        else:
            pieces.extend(collect_pieces(ch))
        if ch.tail:
            pieces.append(("text", ch.tail))
    return pieces


def first_qualified_index_in_sec(qualified, sec):
    for idx, info in enumerate(qualified):
        for anc in info["ancestors"]:
            if anc is sec:
                return idx
    return None


def analyze_file(path):
    root = ET.parse(path).getroot()
    reasons = []
    warning = set()

    def add_reason(code):
        if code not in reasons:
            reasons.append(code)

    root_ln = (local_name(root.tag) or "").lower()
    article_type = (root.get("article-type") or "").strip().lower()
    if not (root_ln == "research-article" or article_type == "research-article"):
        add_reason(REASON_NOT_RESEARCH)

    lang = root.get(XML_LANG)
    if lang is not None and lang.strip():
        lv = lang.strip().lower()
        if not (lv == "en" or lv.startswith("en-")):
            add_reason(REASON_LANGUAGE)
    else:
        if len(RUN_RE.findall(de_tag_text(root))) < 900:
            add_reason(REASON_LANGUAGE)

    doi_found = False
    for el in root.iter():
        if local_name(el.tag) == "article-id" and (el.get("pub-id-type") or "").strip().lower() == "doi":
            if de_tag_text(el).strip():
                doi_found = True
                break
    if not doi_found:
        add_reason(REASON_DOI)

    journal_found = False
    for el in root.iter():
        if local_name(el.tag) == "journal-title" and de_tag_text(el).strip():
            journal_found = True
            break
    if not journal_found:
        add_reason(REASON_JOURNAL)

    body = None
    for ch in list(root):
        if local_name(ch.tag) == "body":
            body = ch
            break

    qualified = []
    all_secs = []
    candidate_objs = []

    def walk(el, ancestors):
        ln = local_name(el.tag)
        if ln == "sec":
            all_secs.append(el)
        elif ln == "p":
            parent = ancestors[-1] if ancestors else None
            if parent is not None and local_name(parent.tag) in ("sec", "body"):
                excluded = False
                for a in ancestors:
                    at = local_name(a.tag)
                    if at in PARA_EXCLUDE_TAGS:
                        excluded = True
                        break
                    if at == "sec" and (a.get("sec-type") or "").strip().lower() in PARA_EXCLUDE_SEC_TYPES:
                        excluded = True
                        break
                if not excluded:
                    text = visible_text(el)
                    runs = len(RUN_RE.findall(text))
                    if runs >= 8:
                        qualified.append({"el": el, "runs": runs, "ancestors": ancestors.copy()})
        elif ln in ("fig", "table-wrap"):
            excluded = False
            for a in ancestors:
                at = local_name(a.tag)
                if at in OBJECT_EXCLUDE_TAGS:
                    excluded = True
                    break
                if at == "sec" and (a.get("sec-type") or "").strip().lower() in OBJECT_EXCLUDE_SEC_TYPES:
                    excluded = True
                    break
            if not excluded:
                candidate_objs.append(el)
        for ch in list(el):
            walk(ch, ancestors + [el])

    if body is not None:
        walk(body, [])

    total_runs = sum(info["runs"] for info in qualified)
    if len(qualified) < 24:
        add_reason(REASON_PARA_COUNT)
    if total_runs < 900:
        add_reason(REASON_RUNS)

    objects = []
    for el in candidate_objs:
        oid = (el.get("id") or "").strip()
        kind = local_name(el.tag)
        label_num = None
        for ch in list(el):
            if local_name(ch.tag) == "label":
                m = re.search(r"\d+", de_tag_text(ch))
                if m:
                    label_num = int(m.group())
                break
        if label_num is None and oid:
            m = re.search(r"(\d+)$", oid)
            if m:
                label_num = int(m.group(1))
        captions = [ch for ch in list(el) if local_name(ch.tag) == "caption"]
        caption_text = " ".join(de_tag_text(c) for c in captions) if captions else ""
        caption_runs = len(RUN_RE.findall(caption_text))
        caption_norm = re.sub(r"\s+", " ", caption_text).strip().lower()
        objects.append({
            "el": el,
            "id": oid,
            "kind": kind,
            "label_num": label_num,
            "caption_runs": caption_runs,
            "caption_norm": caption_norm,
        })

    id_set = set(o["id"] for o in objects if o["id"])
    id_counts = {}
    for o in objects:
        if o["id"]:
            id_counts[o["id"]] = id_counts.get(o["id"], 0) + 1

    if len(objects) < 4 or len(objects) > 36:
        add_reason(REASON_OBJ_COUNT)
    if any(not o["id"] for o in objects):
        add_reason(REASON_OBJ_ID_MISSING)
        warning.add("missing_id")
    if any(v > 1 for v in id_counts.values()):
        add_reason(REASON_OBJ_ID_DUP)
        warning.add("duplicate_id")
    if any(o["caption_runs"] < 3 for o in objects):
        add_reason(REASON_CAPTION)

    cap_counts = {}
    for o in objects:
        key = o["caption_norm"]
        if key:
            cap_counts[key] = cap_counts.get(key, 0) + 1
    if any(v > 1 for v in cap_counts.values()):
        warning.add("duplicate_caption")

    start_idx = None
    for sec in all_secs:
        title_parts = []
        for ch in list(sec):
            if local_name(ch.tag) == "title":
                title_parts.append(de_tag_text(ch))
        if not title_parts:
            continue
        title_text = " ".join(title_parts)
        if TITLE_RE.search(title_text):
            start_idx = first_qualified_index_in_sec(qualified, sec)
            break

    if start_idx is None:
        n = len(qualified)
        if n > 0:
            mid = n // 2
            start_idx = max(0, mid - 12)
        else:
            start_idx = 0

    n = len(qualified)
    if n == 0:
        window = []
    elif n < 24:
        window = list(qualified)
    else:
        wstart = start_idx
        if wstart + 24 > n:
            wstart = n - 24
        if wstart < 0:
            wstart = 0
        window = qualified[wstart:wstart + 24]

    pairs = set()
    paragraph_refs = set()
    object_refs = set()

    for local_idx, pinfo in enumerate(window):
        p = pinfo["el"]

        vis = visible_text(p)
        if PLAIN_CITE_RE.search(vis):
            warning.add("plain_text_citation")

        raw_pieces = collect_pieces(p)
        proc = []
        valid_ids_all = set()
        for kind, val in raw_pieces:
            if kind == "text":
                if val:
                    proc.append(("text", val))
                continue
            xref = val
            rt = (xref.get("ref-type") or "").strip().lower()
            info = {"rt": rt, "text": de_tag_text(xref), "valid": []}
            rid_attr = xref.get("rid")
            if rid_attr is None or rid_attr.strip() == "":
                warning.add("empty_rid")
            else:
                for tok in re.split(r"\s+", rid_attr.strip()):
                    if not tok:
                        continue
                    if tok in id_set:
                        info["valid"].append(tok)
                        valid_ids_all.add(tok)
                        pairs.add((local_idx, tok))
                        paragraph_refs.add(local_idx)
                        object_refs.add(tok)
                    else:
                        warning.add("unmatched_rid")
                        if re.search(r"[\-–—−]", tok):
                            warning.add("range_not_expanded")
            proc.append(("xref", info))

        for i in range(len(proc)):
            if proc[i][0] != "xref":
                continue
            for j in range(i + 1, len(proc)):
                if proc[j][0] == "xref":
                    between = "".join(
                        proc[k][1] for k in range(i + 1, j) if proc[k][0] == "text"
                    )
                    if between and DASH_TEXT_RE.fullmatch(between):
                        info_a = proc[i][1]
                        info_b = proc[j][1]
                        if info_a["valid"] and info_b["valid"] and info_a["rt"] == info_b["rt"]:
                            ma = re.search(r"\d+", info_a["text"])
                            mb = re.search(r"\d+", info_b["text"])
                            if ma and mb:
                                na = int(ma.group())
                                nb = int(mb.group())
                                if na != nb:
                                    lo, hi = sorted((na, nb))
                                    if hi > lo + 1:
                                        missing = False
                                        for o in objects:
                                            if (
                                                o["kind"] == info_a["rt"]
                                                and o["label_num"] is not None
                                                and lo < o["label_num"] < hi
                                                and o["id"] not in valid_ids_all
                                            ):
                                                missing = True
                                                break
                                        if missing:
                                            warning.add("range_not_expanded")
                    break

    if len(paragraph_refs) < 3 or len(object_refs) < 3:
        add_reason(REASON_WINDOW)

    ok = len(reasons) == 0
    return {
        "code": path.stem,
        "ok": ok,
        "reasons": reasons,
        "warning": sorted(warning),
    }


def main():
    base = Path.cwd()
    files = sorted(base.glob("[hti][0-7].xml"), key=lambda p: p.name)
    results = [analyze_file(path) for path in files]
    with (base / "public.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
        f.write("\n")
    with (base / "qualification.txt").open("w", encoding="utf-8") as f:
        for row in results:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    print("processed", len(results), "XML files")


if __name__ == "__main__":
    main()
