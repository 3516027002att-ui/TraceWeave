"""在连续普通文字上生成待核片段。所有地址指向换行连接的原文，按字符从零起，右端不含。"""

import re
from fractions import Fraction
from itertools import permutations, product
from bisect import bisect_right

from propose_two_uses import parse, CONTENT, GENERIC

LEX = {
    "group": "group subgroup stratify split segment class subset subsetted stratum pool category population",
    "mean": "average mean averaged averaging means",
    "count": "number count total frequency sum",
    "fraction": "percent percentage proportion share prevalence rate fraction probability risk",
    "quotient": "ratio fold multiple times twice",
    "difference": "difference contrast comparison compare differ versus vs distinct unlike",
    "fit": "estimate fit model regression adjust control predict regress prediction predict coefficient",
    "association": "associate correlation relationship correlate association depend interact interaction joint combine modify",
    "report": "show observe indicate note report see find conclusion evidence explain suggest suggestive",
    "test": "significance significant test confidence interval p-value hypothesis probability-value",
    "change": "change increase reduce decrease drop decline rise raise fall gain lose add subtract",
    "high": "higher larger high large greater big biggest highest largest bigger greater more increase rise raise gain exceed above",
    "low": "lower smaller low small lower lowest smallest fewer less decrease reduce drop decline fall below",
    "equal": "equal same unchanged similar identical",
    "time": "time period day month year week baseline follow-up date before after",
    "table": "table figure fig chart panel plot graph diagram display",
    "recidivism": "recidivism reoffend reoffender crime",
    "black": "black african-american",
    "white": "white caucasian",
}
CANON = {w: k for k, forms in LEX.items() for w in forms.split()}
MEASURE = {
    "mean",
    "count",
    "fraction",
    "quotient",
    "difference",
    "fit",
    "test",
    "association",
}
OPER = MEASURE | {"group", "report", "change", "high", "low", "equal"}
WEAK = set(
    "result example important information approach fact thing case way such following section previous first last".split()
)
DIRECT = set(
    "above below preceding previous former latter same such table figure fig panel graph plot this that these those their it its them they".split()
)
NUM = re.compile(
    r"(?<![\w.])(?P<n>[+-]?\d+(?:\.\d+)?)\s*(?P<unit>%|percent(?:age points?)?\b|times\b|fold\b)?",
    re.I,
)
SPLIT = re.compile(
    r";|\s+[\u2014\u2013]\s+|,\s+(?=(?:but|whereas|while|yet|and\s+(?:the|a|we|they|it|he|she|[A-Z]))\b)",
    re.I,
)
COMMIT = [
    (
        "deny",
        r"\b(?:it (?:is|was) (?:false|not true|incorrect|untrue) that|we (?:do|did) not (?:conclude|find|show)|no evidence (?:that|of)|cannot conclude)\b",
    ),
    ("question", r"\?"),
    ("conditional", r"\b(?:if|unless|assuming|provided that|suppose|supposing)\b"),
    ("possible", r"\b(?:could|may|might|possibly|can|would|perhaps|potentially)\b"),
    ("advice", r"\b(?:should|must|recommend|need to|avoid)\b"),
]
NEG = re.compile(r"\b(?:not|no|never|without|neither|cannot|non)\b|n['’]t\b", re.I)
COMPARE = re.compile(
    r"\b(?:than|versus|vs\.?|relative to|compared (?:with|to)|in comparison (?:with|to)|in contrast (?:with|to))\s+",
    re.I,
)
SETTING = re.compile(
    r"\b(?:among|within|across|between|for|by|in|at|under|given|of|per|each|every|conditional on|from|to|over|holding)\s+",
    re.I,
)
TIME = re.compile(
    r"\b(?:19\d\d|20\d\d|before|after|baseline|following|previous|per (?:day|year|month)|(?:\d+|one|two|three|four|five) (?:year|month|day|week)s?)\b",
    re.I,
)
EVENT = re.compile(
    r"\b(?:(?:not|never) (?:go on to )?(?:commit|reoffend)|(?:subsequently )?commit no (?:further|more) crimes?|(?:then |subsequently )?(?:go on to )?commit (?:more |another )?crimes?|reoffend)\b",
    re.I,
)
GROUP = re.compile(
    r"\b(?:black|white|african[- ]american|caucasian|asian|hispanic|male|female|young|old|control|treated|untreated|treatment|placebo|experimental|reference|comparison|first|second|third|urban|rural|men|women)s?\b",
    re.I,
)
REFERENCE = re.compile(
    r"\b(?:table|fig(?:ure)?|panel|eq(?:uation)?|section|chart)\.?\s*(?:[0-9]+(?:\.\d+)*[a-z]?|[A-Z]\b)|\[\d+(?:,\s*\d+)*\]",
    re.I,
)


def norm(lemma, form):
    return CANON.get(form.lower(), CANON.get(lemma, lemma))


def locate(z, start, end):
    return [z + start, z + end]


def match_spans(rx, txt, z):
    return [locate(z, m.start(), m.end()) for m in rx.finditer(txt)]


def numbers(txt, z):
    result = []
    for m in NUM.finditer(txt):
        a, b = m.span("n")
        unit = (m["unit"] or "").lower()
        aft = txt[m.end() :].lstrip().lower()
        before = txt[:a].rstrip().lower()
        role = "point"
        if unit in {"%", "percent"}:
            unit = "%"
            if re.match(r"(?:more|higher|larger|greater)\b", aft):
                role = "up"
            elif re.match(r"(?:less|lower|smaller|fewer)\b", aft):
                role = "down"
            elif before.endswith(" by"):
                role = "change"
        result.append(
            dict(
                value=m["n"],
                span=locate(z, a, b),
                unit=unit,
                role=role,
                printed=locate(z, m.start(), m.end("unit") if m["unit"] else b),
            )
        )
    return result


def compatible_rates(frames):
    """只筛可由两个百分数的比重现的相对增减，不能从相容断言确有采用。"""
    terms = []
    for i, f in enumerate(frames):
        for n in f["nums"]:
            if n["unit"] != "%":
                continue
            v = Fraction(n["value"])
            d = Fraction(1, 2 * 10 ** len(n["value"].partition(".")[2]))
            terms.append((i, n["span"], n["role"], v, d))
    points = [x for x in terms if x[2] == "point" and 0 <= x[3] <= 100]
    fits = {}
    for i, span, role, t, h in terms:
        if role not in ("up", "down"):
            continue
        target = 1 + (1 if role == "up" else -1) * t / 100
        for (p, a, _, x, u), (q, b, _, y, v) in permutations(points, 2):
            if (
                y <= v
                or max(0, x - u) / min(100, y + v) >= target + h / 100
                or min(100, x + u) / (y - v) <= target - h / 100
            ):
                continue
            fits.setdefault(i, []).append(
                dict(kind="x/y-1", out=span, lhs=[p, a], rhs=[q, b])
            )
    return fits


def denominators():
    return list(map(list, product(("actual", "all", "predicted"), repeat=2)))


def clause_spans(txt, words):
    start, end = words[0][0], words[-1][1]
    cuts = {start, end}
    for m in SPLIT.finditer(txt, start, end):
        cuts.add(m.end())
    # 另取有自己主语的并列谓词。要求有可定位的连词，以免切进上一层的宾语。
    for k, w in enumerate(words):
        if w[5] not in {"conj", "parataxis"} or w[3] not in {"VERB", "ADJ", "AUX"}:
            continue
        subjects = [v for v in words if v[4] == k + 1 and v[5].startswith("nsubj")]
        links = [v for v in words if v[4] == k + 1 and v[5] == "cc" and v[0] < w[0]]
        if subjects and links and links[-1][0] < subjects[0][0]:
            cuts.add(links[-1][0])
    bounds = sorted(cuts)
    for a, b in zip(bounds, bounds[1:]):
        while a < b and txt[a].isspace():
            a += 1
        while b > a and txt[b - 1].isspace():
            b -= 1
        if a < b and re.search(r"\w", txt[a:b]):
            yield a, b


def frame(text, part, offset, a, b, s, section, heading):
    z = offset + a
    t = text[a:b]
    words = part["words"]
    local = {}
    for k, (lo, hi, lemma, pos, head, rel) in enumerate(words, 1):
        if a <= lo and hi <= b:
            raw = text[lo:hi]
            local[k] = (
                norm(lemma, raw),
                pos,
                head,
                rel,
                [offset + lo, offset + hi],
                lemma,
                raw,
            )

    def phrase(k):
        keep = [k]
        for j, w in local.items():
            if w[2] == k and w[3] in {
                "amod",
                "compound",
                "nummod",
                "nmod:poss",
                "flat",
                "fixed",
                "det:predet",
            }:
                keep.append(j)
        return [local[min(keep)][4][0], local[max(keep)][4][1]]

    def noun_after(end):
        fallback = None
        for j, w in local.items():
            if w[4][0] < z + end:
                continue
            if w[1] in {"PUNCT", "CCONJ", "SCONJ", "VERB", "AUX", "ADP"}:
                break
            if w[1] in {"NOUN", "PROPN", "PRON", "NUM"}:
                if w[3] in {"compound", "flat", "amod"} and w[2] in local and w[2] > j:
                    return phrase(w[2])
                return phrase(j)
            if w[1] == "ADJ" and not fallback:
                fallback = phrase(j)
        return fallback

    def select(pred):
        return [w[4] for w in local.values() if pred(w)]

    subj = [phrase(k) for k, w in local.items() if w[3].startswith(("nsubj", "csubj"))]
    comp = [noun_after(m.end()) for m in COMPARE.finditer(t)]
    comp = [x for x in comp if x]
    obj = [
        phrase(k)
        for k, w in local.items()
        if w[3] in {"obj", "iobj", "obl", "attr", "nmod"}
    ]
    scope = [
        locate(z, m.start(), span[1] - z)
        for m in SETTING.finditer(t)
        if (span := noun_after(m.end())) and 0 < span[1] - z - m.start() <= 64
    ]
    groups = match_spans(GROUP, t, z)
    group_names = [
        t[i - z : j - z]
        .lower()
        .replace("african americans", "black")
        .replace("african-american", "black")
        .replace("whites", "white")
        for i, j in groups
    ]
    refs = match_spans(REFERENCE, t, z)
    pointers = select(lambda w: w[5] in DIRECT or w[6].lower() in DIRECT)
    direction = select(
        lambda w: (
            w[0] in {"high", "low", "equal", "change", "difference"}
            or w[5] == "than"
            or w[6].lower() in {"instead", "rather", "twice", "times"}
        )
    )
    action = select(
        lambda w: w[0] in OPER or w[1] == "VERB" or w[3] == "root" and w[1] == "ADJ"
    )
    metric = select(lambda w: w[0] in MEASURE)
    nums = numbers(t, z)
    if any(k["role"] in {"up", "down"} for k in nums):
        direction += [k["printed"] for k in nums if k["role"] in {"up", "down"}]
    metric += [k["printed"] for k in nums if k["unit"]]
    named = [
        phrase(k)
        for k, w in local.items()
        if w[1] in {"PROPN", "NOUN"} and w[5] not in GENERIC
    ]
    core = [
        (k, w)
        for k, w in local.items()
        if w[1] in CONTENT and w[5] not in GENERIC and re.search(r"[a-z0-9]", w[0])
    ]
    heads = [
        dict(span=w[4], phrase=phrase(k), name=w[0], dep=w[3])
        for k, w in core
        if w[1] in {"NOUN", "PROPN"} and w[0] not in WEAK
    ]
    for n in nums:
        heads.append(
            dict(span=n["span"], phrase=n["printed"], name=n["value"], dep="number")
        )
    stance = [
        (c, locate(z, m.start(), m.end()))
        for c, rx in COMMIT
        if (m := re.search(rx, t, re.I))
    ]
    signs = match_spans(NEG, t, z)
    event = EVENT.search(t)
    event_value = None if not event else int(not NEG.search(event[0]))
    event_span = None if not event else locate(z, event.start(), event.end())
    pred = re.search(r"\b(higher|high|lower|low) (?:risk |violent )?score\b", t, re.I)
    predicted = None if not pred else int(pred[1].lower().startswith("high"))
    diagnostic = re.search(r"\b(true|false) (positive|negative) rate\b", t, re.I)
    diag = None
    if diagnostic:
        p = int(diagnostic[2].lower() == "positive")
        diag = [p ^ int(diagnostic[1].lower() == "false"), p]
    # “not commit”属于事件本身，“it is false that”属于整句。其余否定保留地址，拒绝猜辖域。
    unresolved = [
        sig
        for sig in signs
        if not any(
            r and r[0] <= sig[0] and sig[1] <= r[1]
            for r in [event_span] + [v for _, v in stance]
        )
    ]
    prom = stance or (
        [("scope?", unresolved[0])] if unresolved else [("assert", [z, z + len(t)])]
    )
    clash = False
    marker = COMPARE.search(t)
    if marker:
        before = [
            n
            for n, g in zip(group_names, groups, strict=True)
            if g[1] <= z + marker.start()
        ]
        after = [
            n
            for n, g in zip(group_names, groups, strict=True)
            if g[0] >= z + marker.end()
        ]
        if (
            before
            and after
            and before[0] == after[0]
            and any(
                n["role"] in {"up", "down"} and Fraction(n["value"]) != 0 for n in nums
            )
        ):
            clash = True
    fields = {
        "who": subj,
        "other": comp,
        "what": obj or named,
        "scope": scope,
        "metric": metric,
        "direction": direction,
        "operation": action,
        "group": groups,
        "when": match_spans(TIME, t, z),
    }
    return dict(
        span=[z, z + len(t)],
        p=part["p"],
        sentence=s,
        section=section,
        heading=heading,
        fields=fields,
        nums=nums,
        stance=prom,
        negations=signs,
        unresolved=unresolved,
        names=group_names,
        refs=refs,
        pointers=pointers,
        heads=heads,
        words=sorted({w[0] for _, w in core}),
        raw=sorted({w[5] for _, w in core}),
        ops=sorted({w[0] for _, w in core if w[0] in OPER}),
        flag_same_name=clash,
        rate=diag,
        event=dict(
            actual=event_value,
            predicted=predicted,
            at=event_span,
            score=None if not pred else locate(z, pred.start(), pred.end()),
        ),
    )


def make_frames(doc, model):
    texts = doc["text"]
    sections = doc["headings"]
    assert sections == sorted(set(sections))
    parts = parse(texts, model)
    offsets = [0]
    for t in texts[:-1]:
        offsets.append(offsets[-1] + len(t) + 1)
    frames = []
    for s, part in enumerate(parts):
        p = part["p"]
        t = texts[p]
        for a, b in clause_spans(t, part["words"]):
            frames.append(
                frame(
                    t,
                    part,
                    offsets[p],
                    a,
                    b,
                    s,
                    bisect_right(sections, p),
                    p in sections,
                )
            )
    return parts, frames
