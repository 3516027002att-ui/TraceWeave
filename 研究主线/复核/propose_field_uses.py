"""只给一份论文的普通文字，从连续比较和分组找用法。无训练，无表格输入。
python -B -X utf8 propose_field_uses.py pub52.pdf [--save draft.json] [--show]
"""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path
import re
from unicodedata import normalize
import fitz

PLAN = "470ce582a1e72c0996acecdb01b9a9e307e73e853deb7d209a724eaf6e2e7749"
PDF = "b6fcc3d384e9a6854ecc78617f803402a9c03e3a9ef805d9e85a5f8f2c099901"
FLAGS = fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES
WORD = re.compile(r"[A-Za-z]+(?:[-'’][A-Za-z]+)*")
LINK = re.compile(
    r"\b(?:compar\w*|versus|relative to|as opposed to|difference\w*|differ\w*|gap\w*|"
    r"than|rather than|while|whereas|but|respectively|both|between|against|instead|"
    r"as (?:many|much)|contrast\w*|ratio\w*|more|less|greater|lower|higher|increase\w*|decrease\w*|reduce\w*|gain\w*|twice|fold)\b",
    re.I,
)
BACK = re.compile(
    r"\b(?:this|that|these|those|it|such|above|former|latter|thus|hence|so|therefore|"
    r"imply|implies|implying|means|suggest\w*|correspond\w*|equivalent|represent\w*|"
    r"as a result|in other words|in turn|in fact|in particular|consequently|translate\w*)\b",
    re.I,
)
GROUP = re.compile(
    r"\b(?:within|between|among|each|per|every|same|both|only|either|neither|one of|another|other|"
    r"different|given|alone|just|two of|at least|at most|together|separate\w*|conditional on)\b",
    re.I,
)
ACTION = re.compile(
    r"\b(?:compar\w*|divid\w*|split\w*|assign\w*|group\w*|sort\w*|pair\w*|match\w*|count\w*|"
    r"percent\w*|share\w*|fraction\w*|rate\w*|number\w*|ratio\w*|mean\w*|averag\w*|"
    r"total\w*|difference\w*|proportion\w*|probabilit\w*|likel\w*|frequency|increase\w*|"
    r"decreas\w*|estimate\w*|compute\w*|calculate\w*|sample\w*|sent|send\w*|obtain\w*|select\w*)\b",
    re.I,
)
STOP = set(
    (
        "a the an these that there this those as and but it also our their they we he you to of for in by us only its are is were was have had has be would should more less then than at from can may on with if such each another very either same other just per both one two no do not some also while average percent percentage different point points out next what how all any most has who which than could into over prior above any up again first second three four five six table column row figure panel what different under here still among through about after between however"
    ).split()
)
NUM = re.compile(
    r"(?<![A-Za-z0-9])(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)"
    r"(?![0-9])(?:\s*(?P<unit>%|percentage[- ]points?|per\s*cent(?:age)?|times\b|fold\b))?",
    re.I,
)


def paragraph_text(pdf):
    assert sha256(pdf.read_bytes()).hexdigest() == PDF
    paragraphs = []
    with fitz.open(pdf) as d:
        for pg in range(23):
            lines = []
            for block in d[pg].get_text("dict", flags=FLAGS)["blocks"]:
                for ln in block["lines"]:
                    s = "".join(
                        t["text"]
                        for t in ln["spans"]
                        if abs(t["size"] - 10) < 0.5
                        and t["font"] in ("Times-Roman", "Times-Italic")
                    )
                    text = " ".join(normalize("NFKC", s).replace("\u00ad", "-").split())
                    if not text:
                        continue
                    x, y, x2, y2 = ln["bbox"]
                    if y < 42 or y > 682:
                        continue
                    col = 0 if x < 250 < x2 else 1 if x < 250 else 2
                    lines.append((col, round(y, 1), round(x, 1), text))
            prev = None
            for col, y, x, s in sorted(lines):
                indent = (col == 1 and x >= 59) or (col == 2 and x >= 269)
                if (
                    not prev
                    or prev[0] != col
                    or y - prev[1] > 15
                    or (indent and y - prev[1] > 6)
                ):
                    paragraphs.append([pg + 1, col, y, s])
                else:
                    prefix = paragraphs[-1][-1]
                    if prefix.endswith("-") and s[0].islower():
                        paragraphs[-1][-1] = prefix[:-1] + s
                    else:
                        paragraphs[-1][-1] += " " + s
                prev = (col, y)
    return paragraphs


def marks(regex, s):
    return [[m.start(), m.end(), m[0]] for m in regex.finditer(s)]


def phrases(text):
    ws = list(WORD.finditer(text))
    for a, b in zip(ws, ws[1:]):
        if text[a.end() : b.start()] != " ":
            continue
        u, v = a[0].lower(), b[0].lower()
        if min(len(u), len(v)) < 3 or u in STOP or v in STOP or u == v:
            continue
        if len(v) > 4 and v.endswith("s") and not v.endswith("ss"):
            v = v[:-1]
        yield [a.start(), b.end(), text[a.start() : b.end()], u, v]


def pairs(s, frequency):
    groups = defaultdict(list)
    for t in phrases(s):
        if frequency[tuple(t[3:])] >= 2:
            groups[t[-1]].append(t)
    return [
        [a[:3], b[:3]]
        for g in groups.values()
        for a, b in combinations(g, 2)
        if a[3] != b[3] and b[0] - a[1] in range(0, 371)
    ]


def number(s):
    a = []
    for m in NUM.finditer(s):
        unit = (m["unit"] or "").lower()
        kind = (
            "p"
            if unit in {"%", "percent", "per cent", "percentage"}
            else "d"
            if "point" in unit
            else "x"
            if unit
            else "n"
        )
        n = m["num"].replace(",", "")
        val = float(n)
        if kind == "n" and (val == 0 or 1800 <= val <= 2099):
            continue
        if kind == "n" and re.search(
            r"\b(?:table|figure|col(?:umn)?|section|row|page|panel|eq|note)\s*[\(]?$",
            s[: m.start()],
            re.I,
        ):
            continue
        frac = len(n.split(".")[1]) if "." in n else 0
        half = 0.5 * 10 ** (-frac) if kind != "n" or frac else 0.0
        a.append([m.start(), m.end(), m[0], kind, val, half])
    return a


def values(u, v):
    if not (u > 0 and v > 0):
        return {}
    return {
        "pct_chg": 100 * (u / v - 1),
        "drop_pct": 100 * (1 - u / v),
        "diff": u - v,
        "rate_100": 100 * u / v,
        "ratio": u / v,
        "inv_first": 100 / u,
        "inv_second": 100 / v,
    }


def nearest(a, b, ps):
    results = []
    for left, right in ps:
        for x, y in [(left, right), (right, left)]:
            total = abs((x[0] + x[1] - a[0] - a[1]) / 2) + abs(
                (y[0] + y[1] - b[0] - b[1]) / 2
            )
            results.append((total, x, y))
    return min(results) if results else (math.inf, None, None)


def candidates(s, ps):
    ns = number(s)
    for i, j, k in combinations(range(len(ns)), 3):
        num1, num2, target = ns[i], ns[j], ns[k]
        if (
            target[0] - num1[0] > 540
            or num2[0] - num1[0] > 302
            or target[0] - num2[0] > 350
        ):
            continue
        if num1[3] not in ("p", "n") or num2[3] not in ("p", "n"):
            continue
        if num1[4] == num2[4] or not min(num1[4], num2[4]) > 0:
            continue
        lo = max(0, num1[0] - 110)
        mid = num2[1]
        hi = min(len(s), target[1] + 92)
        lk = marks(LINK, s[lo:hi])
        bk = marks(BACK, s[mid:hi])
        if not lk and not bk:
            continue
        near = [
            p for p in ps if min(p[0][0], p[1][0]) >= lo and max(p[0][1], p[1][1]) <= hi
        ]
        distance, left, right = nearest(num1, num2, near)
        for flip in (False, True):
            a, b = (num2, num1) if flip else (num1, num2)
            aa, bb = (right, left) if flip else (left, right)
            calc = values(a[4], b[4])
            for op, pred in calc.items():
                if op.startswith("inv_"):
                    continue
                if pred <= 0 or (op == "diff" and num1[3] != num2[3]):
                    continue
                if op in ("pct_chg", "drop_pct", "rate_100") and target[3] in (
                    "x",
                    "d",
                ):
                    continue
                if op == "ratio" and target[3] not in ("x", "n"):
                    continue
                compatible = False
                span = [
                    values(a[4] + t * a[5], b[4] + z * b[5]).get(op, pred)
                    for t in (-1, 1)
                    for z in (-1, 1)
                ]
                compatible = (
                    min(span) <= target[4] + target[5] + 1e-9
                    and max(span) >= target[4] - target[5] - 1e-9
                )
                if not compatible:
                    continue
                base = (
                    2 * (num1[3] == num2[3] == "p")
                    + 2 * (target[3] != "n")
                    + int(bool(lk))
                    + int(bool(bk))
                )
                score = (
                    base
                    + 3 * (distance < 180)
                    + int(j == i + 1 and k == j + 1)
                    + int(op in ("pct_chg", "drop_pct", "diff"))
                )
                alt = "diff" if op != "diff" else "pct_chg"
                yield dict(
                    score=score,
                    op=op,
                    lhs=a,
                    rhs=b,
                    target=target,
                    roles=[aa, bb],
                    prediction=round(pred, 7),
                    other=[alt, round(calc[alt], 7)],
                    where=[lo, hi],
                    link=lk,
                    back=bk,
                    back_at=mid,
                    baseline=[num1[2], num2[2], round(num1[4] - num2[4], 7)],
                    hint="固定右侧，检查相对变化与直接差额能否同答",
                )


def grouping(s, ps):
    for u in GROUP.finditer(s):
        lo = max(0, u.start() - 138)
        hi = min(len(s), u.end() + 208)
        steps = [t for t in marks(ACTION, s) if lo <= t[0] and t[1] <= hi]
        if not steps:
            continue
        a, b = u.span()
        near = [
            p for p in ps if min(p[0][0], p[1][0]) >= lo and max(p[0][1], p[1][1]) <= hi
        ]
        unit = [
            m[:3]
            for m in marks(WORD, s)
            if b <= m[0] and m[0] < b + 48 and m[2].lower() not in STOP
        ][:2]
        end = unit[-1][1] if unit else b
        data = [p[:3] for p in number(s) if lo <= p[0] and p[1] <= hi]
        ref = marks(LINK, s[lo:hi])
        follows = marks(BACK, s[b:hi])
        compare = sorted(near, key=lambda t: abs((t[0][0] + t[1][0]) / 2 - a))[:1]
        if not compare and not data and not ref:
            continue
        peer = sorted(steps, key=lambda t: abs(t[0] - a))
        score = (
            3 * bool(compare)
            + 2 * bool(ref)
            + min(2, len(data))
            + min(2, len(steps))
            + int(bool(follows))
        )
        score += 2 * (
            u[0].lower()
            in {
                "each",
                "per",
                "same",
                "within",
                "either",
                "neither",
                "only",
                "both",
                "between",
            }
        )
        yield dict(
            score=score,
            group=[a, end, s[a:end]],
            symbol=u[0],
            using=peer[:2],
            words=unit,
            comparison=compare,
            numbers=data,
            where=[lo, hi],
            ref=ref,
            back=follows,
            back_at=b,
            baseline=peer[0],
            hint="保持各侧单列计数不动，换两条记录的所属组，查按组共同出现与按行比较是否同答",
        )


def draft(ps):
    freq = Counter(tuple(p[3:]) for _, _, _, s in ps for p in phrases(s))
    pools = {"number": [], "group": []}
    for i, (pg, c, y, s) in enumerate(ps):
        t = s
        if i + 1 < len(ps) and 0 <= ps[i + 1][0] - pg <= 1:
            t += " " + ps[i + 1][3]
        joint = pairs(t, freq)
        for name, source in [
            ("number", candidates(t, joint)),
            ("group", grouping(t, joint)),
        ]:
            for r in source:
                if (r["target"][0] if name == "number" else r["group"][0]) >= len(
                    s
                ) and r["where"][0] >= len(s):
                    continue
                # 以首先参与的数或分组词作为段落归属，防止邻段原样重复。
                if (
                    min(r["lhs"][0], r["rhs"][0]) if name == "number" else r["group"][0]
                ) >= len(s):
                    continue
                r.update(para=i, page=pg)
                pools[name].append(r)
    chosen = {}
    for name, records in pools.items():

        def order(o):
            a, b = o["where"]
            return (-o["score"], b - a, o["para"], a)

        records.sort(key=order)
        chosen[name] = []
        used = set()
        for m, t in enumerate(records):
            if t["para"] in used:
                continue
            used.add(t["para"])
            chosen[name].append(m)
            if len(used) == 3:
                break
    return {"pools": pools, "chosen": chosen}


def block(ps, i):
    return " ".join(p[3] for p in ps[i : i + 2])


def main():
    if not __debug__:
        raise SystemExit("保留断言")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pdf", type=Path)
    ap.add_argument("--save", type=Path)
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    assert (
        sha256(
            Path(__file__).with_name("招聘比较-读正文前.md").read_bytes()
        ).hexdigest()
        == PLAN
    )
    print("程序", sha256(Path(__file__).read_bytes()).hexdigest())
    ps = paragraph_text(a.pdf)
    result = draft(ps)
    obj = {"parts": ps, **result}
    out = json.dumps(
        obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode()
    print(
        "段、字数、候选和选中数量",
        len(ps),
        sum(len(p[3]) for p in ps),
        [(k, len(v), len(result["chosen"][k])) for k, v in result["pools"].items()],
    )
    print("全部内容", len(out), sha256(out).hexdigest())
    if a.save:
        with a.save.open("xb") as f:
            f.write(out)
    if a.show:
        for k, v in result["chosen"].items():
            for m in v:
                o = result["pools"][k][m]
                t = block(ps, o["para"])
                lo, hi = o["where"]
                print(k, m, json.dumps(o, ensure_ascii=False))
                print(t[lo:hi])


if __name__ == "__main__":
    main()
