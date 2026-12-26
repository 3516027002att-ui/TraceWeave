# cue.py
import re
import json
import xml.etree.ElementTree as ET
import collections

D_RE = re.compile(r'(?<![\w.\u2212+\-])(?:[+\u2212-])?[0-9]+\.[0-9]{2,}(?!\w|[.][0-9])')
BROAD_RE = re.compile(r'(?<![\w.\u2212+\-])(?:[+\u2212-][ \t\u00a0]*)?(?:[0-9]+)?\.[0-9]{2,}(?!\w|[.][0-9])')
H_RE = re.compile(r'\bH[ \t]*([1-9]\d?[a-f]?)\b')
SUB_RE = re.compile(r'(?:[-\u2010\u2013]\d|\([a-f]\d?\))')
DEC_RE = re.compile(r'(?:not\s+)?(?:accept(?:ed)?|support(?:ed)?|reject(?:ed)?|yes|no|confirmed|valid(?:ated)?)\.?', re.IGNORECASE)

POSITIVE = {
    "supported", "support", "accepted", "accept",
    "confirmed", "valid", "validated", "yes"
}
NEGATIVE = {
    "not supported", "not support", "not accepted", "not accept",
    "not confirmed", "not valid", "not validated",
    "reject", "rejected", "no"
}


def get_bodies(root):
    if root.tag == "body":
        return [root]
    bodies = [child for child in root if child.tag == "body"]
    if bodies:
        return bodies
    return [elem for elem in root.iter("body")]


def decision_sign(text):
    decision = re.sub(r"\s+", " ", text.lower())
    if decision.endswith("."):
        decision = decision[:-1]
    if decision in POSITIVE:
        return 1
    if decision in NEGATIVE:
        return -1
    return None


def process_document(root):
    bodies = get_bodies(root)

    locations = collections.defaultdict(list)
    kept = []
    kept_code = {}
    sign_sets = collections.defaultdict(set)

    w = 0
    for body in bodies:
        for wrap in body.iter("table-wrap"):
            qualifying = []
            for row_idx, tr in enumerate(wrap.iter("tr")):
                h_matches = []
                decision_cells = []
                for col, cell in enumerate(tr):
                    txt = "".join(cell.itertext()).strip()
                    for m in D_RE.finditer(txt):
                        value = m.group(0).replace("\u2212", "-")
                        locations[value].append([w, row_idx, col, m.start(), m.end()])
                    for hm in H_RE.finditer(txt):
                        is_sub = SUB_RE.match(txt[hm.end():]) is not None
                        h_matches.append((col, hm.group(1), is_sub))
                    if DEC_RE.fullmatch(txt):
                        decision_cells.append((col, txt))

                if len(h_matches) == 1 and len(decision_cells) == 1:
                    hcol, code, is_sub = h_matches[0]
                    dcol, dtext = decision_cells[0]
                    if not is_sub and hcol != dcol:
                        sign = decision_sign(dtext)
                        if sign is not None:
                            qualifying.append((row_idx, hcol, dcol, code, sign))

            if len({q[3] for q in qualifying}) >= 2:
                for row_idx, hcol, dcol, code, sign in qualifying:
                    kept.append([w, row_idx, hcol, dcol, code, sign])
                    kept_code[(w, row_idx)] = code
                    sign_sets[code].add(sign)
            w += 1

    final_sign = {}
    for code, signs in sign_sets.items():
        if len(signs) == 1:
            final_sign[code] = next(iter(signs))
        else:
            final_sign[code] = None

    ps = []
    paragraph_index = 0

    for body in bodies:
        for p in body.iter("p"):
            text = "".join(p.itertext()).strip()

            h_codes = set()
            for hm in H_RE.finditer(text):
                if SUB_RE.match(text[hm.end():]) is None:
                    h_codes.add(hm.group(1))

            matches = list(D_RE.finditer(text))
            values = [m.group(0).replace("\u2212", "-") for m in matches]
            counts = collections.Counter(values)
            strict_spans = set()
            strict_list = []

            for m, value in zip(matches, values):
                a = m.start()
                b = m.end()
                strict_spans.add((a, b))

                locs = locations.get(value)
                if not locs:
                    strict_list.append([a, b, value, "no_table", None, None, None])
                elif len(locs) > 1:
                    strict_list.append([a, b, value, "repeat_table", None, None, None])
                elif counts[value] > 1:
                    strict_list.append([a, b, value, "repeat_paragraph", None, None, None])
                else:
                    loc = locs[0]
                    key = (loc[0], loc[1])
                    code = kept_code.get(key)
                    if code is None:
                        strict_list.append([a, b, value, "no_decision", None, None, None])
                    else:
                        fs = final_sign[code]
                        if fs is None:
                            status = "conflict"
                        elif len(h_codes) < 2:
                            status = "few_mentioned"
                        elif code not in h_codes:
                            status = "not_visible"
                        else:
                            status = "eligible"
                        strict_list.append([a, b, value, status, loc, code, fs])

            broad_misses = []
            for bm in BROAD_RE.finditer(text):
                span = (bm.start(), bm.end())
                if span not in strict_spans:
                    broad_misses.append([bm.start(), bm.end(), bm.group(0)])

            if strict_list or broad_misses:
                ps.append([paragraph_index, strict_list, broad_misses])

            paragraph_index += 1

    return {"kept": kept, "ps": ps}


def main():
    result = []
    for i in range(524):
        tree = ET.parse("u%d.xml" % i)
        root = tree.getroot()
        result.append(process_document(root))
        del root, tree

    with open("cues.json", "x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=True, separators=(",", ":"))


if __name__ == "__main__":
    main()
