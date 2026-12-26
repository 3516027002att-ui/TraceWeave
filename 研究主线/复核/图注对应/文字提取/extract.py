import json, re, sys
ART = r"(?:the|a|an)"
MOD = r"(?:open|filled|solid|hollow|closed|empty|unfilled|dark|light|black|white|gr[ae]y|red|blue|green|orange|yellow|purple|brown|pink|large|small|larger|smaller|inverted|upright|upward|downward|bold|thick|thin|shaded|unshaded|colou?red)"
SYM = r"(?:diamonds?|rhomb(?:us|i|uses)|lozenges?|crosses|cross|plus\s+signs?|pluses|plus|asterisks?|stars?|circles?|dots?|squares?|triangles?|hexagons?|pentagons?|ovals?|ellipses?|rings?)"
SYM_RE = re.compile(rf"\b(?:{MOD}\s+){{0,3}}{SYM}\b", re.I)
SYM_FULL = re.compile(rf"^(?:{MOD}\s+){{0,3}}{SYM}$", re.I)
EXT = re.compile(r"\b(?:extreme(?:s)?|extremum|extrema|maxim(?:um|a|al)?|minim(?:um|a|al)?|max|min|peaks?|highest|lowest|largest|smallest|outliers?)\b", re.I)
OTHER_QTY = re.compile(r"\b(?:medians?|means?|averages?|delays?|interquartile|ranges?|errors?|deviations?|standard|percentiles?|quartiles?|durations?|times?|scores?|levels?|concentrations?|densit(?:y|ies)|rates?|frequenc(?:y|ies)|proportions?|percentages?|counts?|numbers?|slopes?|intercepts?|correlations?|coefficients?)\b", re.I)
STOPG = set("indicate indicates indicated show shows showed shown represent represents represented denote denotes denoted mark marks marked correspond corresponds corresponding are is were was be been being have has had and or the a an of for in with by as that which who respectively groups group cohorts cohort these those both two three their its our all extreme extremes maximum minimum maxima minima max min values value".split())
ABBR = re.compile(r"(?:\b(?:fig|figs|ref|refs|eq|eqs|no|nos|al|e\.g|i\.e|vs|cf|etc|dr|prof|mr|mrs|ms|st|jr|sr|approx|ca)\.?)$", re.I)
SENT_END = re.compile(r"[.!?]+[\"'”’)\]]*")
SEP = re.compile(r";|\b(?:while|whereas|but|however)\b|,\s*and\b", re.I)
ATTR = [
    (r"\baccording\s+to\b", re.I),
    (r"\bas\s+(?:reported|described|shown|claimed|suggested|proposed|noted|stated|defined|observed|found|calculated|estimated|inferred|presented|summari[sz]ed)\s+by\b", re.I),
    (r"\b(?:reported|described|claimed|suggested|proposed|noted|stated|attributed|adapted|adopted|taken|redrawn|modified|shown|found|observed)\s+(?:by|in|to)\s+(?:[A-Z][\w'-]+|et\s+al\.?|Refs?\.?\s*\d|ref\.?\s*\d|the\s+authors)", 0),
    (r"\b(?:it|they)\s+(?:has|have|was|were|is|are)\s+(?:been\s+)?(?:sometimes\s+|often\s+|commonly\s+|widely\s+|previously\s+)?(?:reported|claimed|suggested|assumed|believed|stated|proposed|shown|argued|found)\s+that\b", re.I),
    (r"\b(?:it\s+(?:is|was|has\s+been)\s+(?:reported|claimed|suggested|assumed|believed|stated|proposed)|reportedly|allegedly|purportedly)\b", re.I),
    (r"\b[A-Z][a-z]{2,}(?:\s+et\s+al\.?)?(?:\s*\((?:19|20)\d{2}[a-z]?\))?(?:\s+and\s+[A-Z][a-z]+(?:\s*\((?:19|20)\d{2}[a-z]?\))?)?\s+(?:report(?:s|ed)?|observ(?:e|es|ed)|find(?:s)?|found|show(?:s|ed|n)?|claim(?:s|ed)?|suggest(?:s|ed)?|propos(?:e|es|ed)|not(?:e|es|ed)|stat(?:e|es|ed)|argu(?:e|es|ed)|demonstrat(?:e|es|ed)|describ(?:e|es|ed)|conclud(?:e|es|ed)|present(?:s|ed)?|attribut(?:e|es|ed)|assign(?:s|ed)?|label(?:s|led)?)\b", 0),
    (r"\bet\s+al\.", 0),
    (r"\((?:see\s+)?[A-Z][A-Za-z-]+(?:\s+et\s+al\.?)?(?:\s+and\s+[A-Z][A-Za-z-]+)?,?\s*(?:19|20)\d{2}[a-z]?\)", 0),
    (r"\b(?:Refs?\.?|Reference)\s*\d+", 0),
    (r"\b(?:adapted|adopted|taken|redrawn|modified|cited)\s+(?:from|in)\s+(?:Ref\.?|Reference|[A-Z][a-z]+)", 0),
    (r"\b(?:from|after|following)\s+(?:Ref\.?|Reference|[A-Z][a-z]+(?:\s+et\s+al\.?)?)", 0),
    (r"\bas\s+in\s+(?:Ref\.?|[A-Z])", 0),
    (r"\b(?:authors?|investigators?|researchers?)\s+(?:of|in)\b", re.I),
]
NEG = [
    r"\b(?:do|does|did|is|are|was|were|can|cannot|could|will|would|shall|should|may|might|must|has|have|had)\s+not\b[^.;]{0,60}?\b(?:indicat|represent|denot|show|mark|correspond|stand|signif|mean|depict|identif|equal|refer|apply|belong|reli)",
    r"\b(?:is|are|was|were)\s+not\b[^.;]{0,25}?\b(?:extrem|maxim|minim|max|min|group|values?)",
    r"\b(?:fail|fails|failed|failing)\s+to\s+(?:indicat|represent|denot|show|mark|correspond)",
    r"\b(?:cannot|can't|can\s+not)\s+(?:be\s+)?(?:used\s+to\s+)?(?:indicat|represent|denot|show|mark|correspond)",
    r"\bnever\s+(?:indicat|represent|denot|show|mark|correspond)",
    r"\b(?:it\s+is\s+(?:not\s+true|false|incorrect|wrong|untrue)|not\s+the\s+case|not\s+(?:supported|confirmed|corroborated))\b",
    r"\b(?:it\s+is\s+(?:a\s+mistake|incorrect|wrong|false)|mistakenly|erroneously|incorrectly|wrongly)\b[^.;]{0,60}?\b(?:indicat|represent|denot|show|mark|correspond|associat|assign|attribut|link|label|report|claim|regard|consider|assum|think|thought|taken)",
    r"\b(?:contradict|refut|disput)(?:s|es|ed|ing|e)?\b",
    r"\bno\s+longer\s+(?:indicat|represent|denot|show|mark|correspond)",
    r"\b(?:is|are|was|were|remains?)\s+(?:incorrect|wrong|false|untrue|mistaken|erroneous|invalid|misleading)\b",
    r"\b(?:incorrect|wrong|false|untrue|mistaken|erroneous|mislabel(?:l)?ed|misattributed|misidentified)\s+(?:assignment|mapping|correspondence|attribution|identification|label(?:l)?ing|claim)\b",
    r"\b(?:none|no\s+(?:symbols?|evidence|indication))\b[^.;]{0,40}?\b(?:indicat|represent|denot|show|mark|correspond)",
    r"\bneither\b[^.;]{0,50}?\bnor\b[^.;]{0,40}?\b(?:indicat|represent|denot|show|mark|correspond)",
]
HEDGE = re.compile(r"\b(?:may|might|could|possibly|perhaps|presumably|apparently|seem(?:s|ed)?|appear(?:s|ed)?|unclear|uncertain|ambiguous|unknown)\b[^.;]{0,30}?\b(?:indicat|represent|denot|show|mark|correspond|stand|refer|assign|map)|\b(?:is|are|was|were|remains?)\s+(?:unclear|uncertain|ambiguous|unknown|not\s+clear|not\s+known)\b|\bnot\s+(?:necessarily|always)\b|\b(?:unclear|ambiguous|uncertain)\b", re.I)


def split_sentences(line):
    spans, start = [], 0
    for m in SENT_END.finditer(line):
        end = m.end()
        if m.group(0)[0] == "." and (ABBR.search(line[start:m.start() + 1].rstrip()) or
                                    (m.start() > 0 and line[m.start() - 1].isdigit() and end < len(line) and line[end].isdigit())):
            continue
        rest = line[end:]
        if rest.strip() and not re.match(r"\s+[\"'“‘(\[]?[A-Z0-9]", rest):
            continue
        spans.append((start, end)); start = end
        while start < len(line) and line[start].isspace():
            start += 1
    if line[start:].strip():
        spans.append((start, len(line)))
    return spans


def find_symbols(s):
    res, taken = [], []
    for m in re.finditer(rf"\b((?:{MOD}\s*,\s*)*{MOD})\s+(?:and|or)\s+({MOD})\s+({SYM})\b", s, re.I):
        for mod in [x.strip() for x in re.split(r"\s*,\s*|\s+and\s+|\s+or\s+", m.group(1)) if x.strip()] + [m.group(2)]:
            res.append((m.start(), m.end(), mod + " " + m.group(3)))
        taken.append((m.start(), m.end()))
    for m in SYM_RE.finditer(s):
        if not any(a <= m.start() < b for a, b in taken):
            res.append((m.start(), m.end(), m.group(0)))
    res.sort(key=lambda x: x[0])
    out, seen = [], set()
    for st, en, txt in res:
        if txt.casefold() not in seen:
            seen.add(txt.casefold()); out.append((st, en, txt))
    return out


def clean_item(it):
    it = it.strip(" \t\r\n.,;:()[]-")
    it = re.sub(r"['’]s?$", "", it)
    it = re.sub(r"^groups?\s+", "", it, flags=re.I)
    it = re.sub(r"\s+groups?$", "", it, flags=re.I)
    it = re.sub(rf"^(?:{ART}|both|two|three|these|those|their|its|our|all)\s+", "", it, flags=re.I)
    return re.sub(r"['’]s?$", "", it).strip()


def split_coord(seg):
    out = []
    for p in re.split(r"\s*(?:,|\band\b|\bor\b|&|/)\s*", seg.strip(), flags=re.I):
        p = clean_item(p)
        if p and len(p.split()) <= 4 and (p.lower() not in STOPG or re.fullmatch(r"[A-Z]", p)) and not SYM_FULL.match(p) and not EXT.fullmatch(p):
            out.append(p)
    return out


def find_groups(s, extpos=0):
    cands, masked = [], list(s)
    for m in re.finditer(rf"((?:(?:the|both)\s+)?[A-Za-z0-9][\w'’/-]*(?:\s+[A-Za-z0-9][\w'’/-]*)?(?:\s*(?:,|and|or|&)\s+(?:(?:the|both)\s+)?[A-Za-z0-9][\w'’/-]*(?:\s+[A-Za-z0-9][\w'’/-]*)?)*)\s+groups?['’]s?(?![A-Za-z0-9])", s, re.I):
        names = split_coord(m.group(1))
        if names:
            cands.append((names, m.start()))
        for k in range(m.start(), m.end()):
            masked[k] = " "
    s2 = "".join(masked)
    for m in re.finditer(r"\bgroups?\s+((?:(?:the\s+)?[A-Za-z0-9][\w'’/-]*(?:\s*(?:,|and|or|&)\s*(?:groups?\s+)?(?:the\s+)?[A-Za-z0-9][\w'’/-]*)+))", s2, re.I):
        names = split_coord(m.group(1))
        if len(names) >= 2:
            cands.append((names, m.start()))
    for m in re.finditer(r"\bgroups?\s+((?:the\s+)?[A-Za-z0-9][\w'’/-]*)", s2, re.I):
        names = split_coord(m.group(1))
        if names:
            cands.append((names, m.start()))
    for m in re.finditer(r"\bgroups?\b", s2, re.I):
        pre, b = s2[:m.start()], -1
        for bm in re.finditer(r"\b(?:for|of|in|among|between|from|into|within|across|to|by|as)\b|[,;:]", pre, re.I):
            b = bm.end()
        names = split_coord(pre[b:] if b >= 0 else pre)
        if names:
            cands.append((names, m.start()))
    if not cands:
        return []
    best = max(len(c[0]) for c in cands)
    top = sorted([c for c in cands if len(c[0]) == best], key=lambda c: abs(c[1] - extpos))
    return top[0][0]


def strip_contrast(s):
    pat = re.compile(rf"\b(?:unlike|in\s+contrast\s+to|as\s+opposed\s+to|compared\s+(?:with|to)|rather\s+than|instead\s+of)\s+(?:the\s+)?(?:(?:{MOD}\s+)*{SYM}(?:\s*(?:and|or|&)\s*(?:the\s+)?(?:(?:{MOD}\s+)*{SYM}))*)", re.I)
    return pat.sub(lambda m: " " * len(m.group(0)), s)


def clause_spans(s):
    pts = [0] + [m.start() for m in SEP.finditer(s)] + [len(s)]
    return [(pts[i], pts[i + 1]) for i in range(len(pts) - 1) if s[pts[i]:pts[i + 1]].strip()]


def negated_symbol_lists(ev):
    out = []
    for m in re.finditer(r"\b(?:not|rather\s+than|instead\s+of)\s+", ev, re.I):
        rest = ev[m.end():]
        cut = re.search(r"\b(?:but|that|which|who|indicate|indicates|represent|represents|denote|denotes|show|shows|mark|marks|are|is|were|was|correspond|for|of|in|to|by)\b|[,;.]", rest, re.I)
        seg = rest[:cut.start()] if cut else rest
        if re.search(r"\b(?:extreme|maximum|minimum|group|respectively)\b", seg, re.I):
            continue
        syms = find_symbols(seg)
        leftover = seg
        for st, en, _ in reversed(syms):
            leftover = leftover[:st] + " " + leftover[en:]
        leftover = re.sub(r"\b(?:the|a|an|these|those|both|and|or)\b", " ", leftover, flags=re.I).strip(" ,;.")
        if syms and not leftover:
            out.append([x[2] for x in syms])
    return out


def clause_map(s, relevant=False):
    for pat in [r";", r"\b(?:while|whereas|but|however)\b", r",?\s+\band\b\s+", r",\s+"]:
        for c in [m.start() for m in re.finditer(pat, s, re.I)]:
            left, right = s[:c], s[c:]
            if relevant and (not (EXT.search(left) or not OTHER_QTY.search(left)) or not (EXT.search(right) or not OTHER_QTY.search(right))):
                continue
            ls, lg = find_symbols(left), find_groups(left)
            rs, rg = find_symbols(right), find_groups(right)
            if len(ls) == 1 and len(lg) == 1 and len(rs) == 1 and len(rg) == 1:
                return [(ls[0][2], lg[0]), (rs[0][2], rg[0])]
    return None


def extract_pairs(s):
    gg = find_groups(s, EXT.search(s).start() if EXT.search(s) else 0)
    for ns in negated_symbol_lists(s):
        if len(ns) == len(gg) >= 2:
            return list(zip(ns, gg)), True
    s = re.sub(r"\bnot\s+(?!only\b)[^,.;]{0,60}?\bbut\b", lambda m: " " * len(m.group(0)), s, flags=re.I)
    cls = clause_spans(s)
    ext_cls = [c for c in cls if EXT.search(s[c[0]:c[1]])]
    for a, b in ext_cls:
        cl = s[a:b]
        if re.search(r"\brespectively\b", cl, re.I):
            ss, cg = find_symbols(strip_contrast(cl)), find_groups(cl, EXT.search(cl).start())
            if len(ss) >= 2 and len(ss) == len(cg):
                return list(zip([x[2] for x in ss], cg)), False
    for a, b in ext_cls:
        cm = clause_map(s[a:b], relevant=True)
        if cm:
            return cm, False
    cm = clause_map(s, relevant=True)
    return (cm, False) if cm else (None, False)


def is_deny(ev):
    t = re.sub(r"\bnot\s+(?:the\s+)?(?:reverse|vice\s+versa|the\s+other\s+way(?:\s+around)?)\b", " ", ev, flags=re.I)
    t = re.sub(r"\bnot\s+only\b", " ", t, flags=re.I)
    t = re.sub(r"\b(?:contrary\s+to|in\s+contrast\s+to|unlike|in\s+disagreement\s+with)\s+[^,;.]{0,40}", " ", t, flags=re.I)
    for pat in NEG:
        for m in re.finditer(pat, t, re.I):
            if re.search(r"\b(?:may|might|seem\w*|appear\w*|necessarily|always)\b", t[m.start():m.end()], re.I):
                continue
            left = re.split(r"[;.]|\bbut\b|,?\s+(?:while|whereas)\b", t[:m.start()], flags=re.I)[-1]
            right = re.split(r"[;.]|\bbut\b|,?\s+(?:while|whereas)\b", t[m.start():], maxsplit=1, flags=re.I)[0]
            if EXT.search(left + right) or re.search(r"\b(?:group|groups|respectively)\b", left + right, re.I):
                return True
    return False


def is_other(ev):
    t = re.sub(r"\b(?:contrary\s+to|in\s+contrast\s+to|unlike|in\s+disagreement\s+with)\s+[^,;.]{0,40}", " ", ev, flags=re.I)
    for pat, flags in ATTR:
        for m in re.finditer(pat, t, flags):
            seg = t[m.start():m.start() + 60]
            if re.match(r"according\s+to\s+(?:our|this\s+(?:study|paper|work|analysis)|the\s+(?:present|current)\s+(?:study|paper|work|analysis)|us\b)", seg, re.I):
                continue
            if re.match(r"(?:as\s+\w+\s+by|by|in)\s+(?:us|our)\b", seg, re.I):
                continue
            if (pat.startswith(r"\b[A-Z]") or pat.startswith(r"\bet\s+al")) and re.search(r"(?:contrary\s+to|in\s+contrast\s+to|unlike|in\s+disagreement\s+with)\s*$", t[max(0, m.start() - 50):m.start()], re.I):
                continue
            if re.search(r"\bour\b", t[max(0, m.start() - 60):m.start()], re.I):
                continue
            return True
    return False


def analyze(line):
    spans, cands = split_sentences(line), []
    for i, (a, b) in enumerate(spans):
        s = line[a:b]
        if EXT.search(s) and (find_symbols(s) or find_groups(s) or re.search(r"\brespectively\b", s, re.I)):
            cands.append(i)
    if not cands:
        return {"status": "open", "pairs": [], "evidence": ""}

    def info(i):
        s = line[spans[i][0]:spans[i][1]]
        return s, find_symbols(s), find_groups(s, EXT.search(s).start() if EXT.search(s) else 0)

    chosen = None
    for i in cands:
        s, ss, gg = info(i)
        if len(ss) >= 2 and len(ss) == len(gg):
            chosen = [i]; break
    if chosen is None:
        for i in range(len(spans) - 1):
            if i in cands and i + 1 in cands:
                s1, ss1, gg1 = info(i); s2, ss2, gg2 = info(i + 1)
                rel1 = bool(EXT.search(s1) or not OTHER_QTY.search(s1))
                rel2 = bool(EXT.search(s2) or not OTHER_QTY.search(s2))
                if (rel1 and rel2 and len(ss1) == 1 and len(gg1) == 1 and len(ss2) == 1 and len(gg2) == 1
                        and ss1[0][2].casefold() != ss2[0][2].casefold() and gg1[0].casefold() != gg2[0].casefold()):
                    chosen = [i, i + 1]; break
    if chosen is None:
        chosen = [max(cands, key=lambda j: (len(info(j)[1]) + len(info(j)[2]), -j))]
    ev = line[spans[chosen[0]][0]:spans[chosen[-1]][1]].strip()
    if len(chosen) == 2:
        s1, ss1, gg1 = info(chosen[0]); s2, ss2, gg2 = info(chosen[1])
        pairs, forced = [(ss1[0][2], gg1[0]), (ss2[0][2], gg2[0])], False
    else:
        s, ss, gg = info(chosen[0])
        pairs, forced = extract_pairs(s)
    if not pairs or len(pairs) < 2:
        return {"status": "open", "pairs": [], "evidence": ev}
    pairs = sorted(pairs, key=lambda p: (p[0].casefold(), p[0]))
    if forced or is_deny(ev):
        st = "deny"
    elif is_other(ev):
        st = "other"
    elif HEDGE.search(ev):
        return {"status": "open", "pairs": [], "evidence": ev}
    else:
        st = "author"
    return {"status": st, "pairs": [[a, b] for a, b in pairs], "evidence": ev}


def main():
    with open(sys.argv[1], encoding="utf-8-sig") as f:
        lines = [ln.rstrip("\r\n") for ln in f]
    out = [analyze(ln) for ln in lines if ln.strip()]
    with open("result.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
