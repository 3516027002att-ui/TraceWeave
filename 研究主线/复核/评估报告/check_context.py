"""逐项核三处已知原句、平行表述和不合的读法。只检索给定片段，不自动判气候真值。"""

from pathlib import Path
from itertools import permutations
from collections import Counter
import argparse
import json
import re
import unicodedata
import pymupdf
from check_marks import sha, load, verify_pdf, audit_rows

FILES = {
    "SPM": "3e347d04913c8fcc180c10efec372681554f3d735a7f0b2e6c7d991ddbb29c11",
    "LongerReport": "67becf4e7e3349945cc4422e353e96e44159ea08daf25f5d1b5331e1a1511a37",
    "WGI": "37c9fa760757524c8d69630a89cecab9ebcacb66786970a3439da0619875e446",
}

# 先取原文，再对完全指定的表述和两侧共现作定位。页码均为文件页。
CUES = {
    "SPM.24": [
        "There is medium confidence that the Atlantic Meridional Overturning Circulation will not collapse abruptly before 2100,",
        "but if it were to occur, it would very likely cause abrupt shifts in regional weather patterns, and large impacts on ecosystems and human activities. {3.1.3}",
    ],
    "LongerReport.44": [
        "The Atlantic Meridional Overturning Circulation is very likely to weaken over the 21st century for all considered scenarios (high confidence),",
        "however an abrupt collapse is not expected before 2100 (medium confidence).",
        "If such a low probability event were to occur, it would very likely cause abrupt shifts in regional weather patterns and water cycle,",
    ],
    "WGI.27": [
        "C.3.4 The Atlantic Meridional Overturning Circulation is very likely to weaken over the 21st century for all emissions scenarios.",
        "While there is high confidence in the 21st century decline, there is only low confidence in the magnitude of the trend.",
        "There is medium confidence that there will not be an abrupt collapse before 2100.",
        "If such a collapse were to occur, it would very likely cause abrupt shifts in regional weather patterns and water cycle,",
    ],
    "SPM.19": [
        "further global mean sea level rise (virtually certain), and increased ocean acidification (virtually certain) and deoxygenation (high confidence). {3.1.1, 3.3.1, Figure 3.4}"
    ],
    "LongerReport.35": [
        "Ocean acidification (virtually certain), ocean deoxygenation (high confidence) and global mean sea level (virtually certain) will continue to increase in the 21st century, at rates dependent on future emissions.",
        "WGI SPM B.5.1,",
    ],
    "WGI.21": [
        "ocean acidification (virtually certain) and ocean deoxygenation (high confidence) will continue to increase in the 21st century, at rates dependent on future emissions.",
        "Changes are irreversible on centennial to millennial time scales in global ocean temperature (very high confidence), deep-ocean acidification (very high confidence) and deoxygenation (medium confidence).",
    ],
    "SPM.21": [
        "The projected increase in frequency and intensity of heavy precipitation (high confidence) will increase rain-generated local flooding (medium confidence).",
        "{Figure 3.2, Figure 3.3, 4.3, Figure 4.3}",
    ],
    "LongerReport.65": [
        "The projected increase in frequency and intensity of heavy precipitation (high confidence) will increase rain-generated local flooding (medium confidence).",
        "{WGI Figure SPM.6, WGI SPM B.2.2; WGII TS C.4.5}",
    ],
}


def locate(v):
    out = {}
    for name, digest in FILES.items():
        file = v / (name + ".pdf")
        assert sha(file) == digest
        with pymupdf.open(file) as d:
            for code, items in CUES.items():
                if not code.startswith(name + "."):
                    continue
                page = d[int(code.split(".")[1]) - 1]
                s = " ".join(
                    unicodedata.normalize("NFKC", page.get_text())
                    .replace(chr(7), " ")
                    .split()
                )
                loc = []
                for item in items:
                    assert s.count(item) == 1, (code, item, s.count(item))
                    i = s.index(item)
                    loc.append([i, i + len(item)])
                assert loc == sorted(loc)
                out[code] = loc
    return out


# 用字面问句分开三个已事先指定的段落。证据地址出自原文，事件结构是诊断前给的。
PATTERNS = {
    "B.3.3": [
        (
            "no_collapse",
            r"There is (medium confidence) that the Atlantic Meridional Overturning Circulation will not (collapse abruptly before 2100)",
        ),
        (
            "conditional_weather",
            r"(if it were to occur), it would (very likely) cause (abrupt shifts in regional weather patterns)",
        ),
    ],
    "B.1.3": [
        ("rise", r"(further global mean sea level rise) \((virtually certain)\)"),
        ("acid", r"(increased) (ocean acidification) \((virtually certain)\)"),
        (
            "oxygen",
            r"(increased) ocean acidification \(virtually certain\) and (deoxygenation) \((high confidence)\)",
        ),
    ],
    "B.2.1": [
        (
            "heavy",
            r"The projected (increase in frequency and intensity of heavy precipitation) \((high confidence)\)",
        ),
        (
            "flood",
            r"(increase in frequency and intensity of heavy precipitation) \(high confidence\) will (increase rain-generated local flooding) \((medium confidence)\)",
        ),
    ],
}


def assess(v):
    docs, layout, _ = verify_pdf(v / "SPM.pdf")
    first, lex = audit_rows(docs)
    index = {
        tag: {tuple(s[:3]): s[4:] for s in part}
        for tag, part in [("global", first["all"]["global"]), ("lex", lex)]
    }
    cases = {}
    for key, checks in PATTERNS.items():
        sample = {}
        for name, expr in checks:
            [match] = re.finditer(expr, docs[key])
            iv = [match.span(i + 1) for i in range(len(match.groups()))]
            [grade] = [r for r in iv if (key, *r) in index["lex"]]
            spans = [r for r in iv if r != grade]
            methods = {}
            for tag, left in index.items():
                if (key, *grade) not in left:
                    methods[tag] = dict(status="absent")
                else:
                    a, b = left[(key, *grade)]
                    found = [a <= x and y <= b for x, y in spans]
                    others = [i for k, i, j in left if k == key and a <= i and j <= b]
                    methods[tag] = dict(
                        status="contains"
                        if all(found)
                        else ("part" if any(found) else "none"),
                        inside=found,
                        left=[a, b],
                        others=others,
                    )
            sample[name] = dict(
                grade=grade,
                term=docs[key][slice(*grade)],
                anchors=spans,
                coverage=methods,
            )
        terms = [r["term"] for r in sample.values()]
        variants = sorted(set(permutations(terms)))
        cases[key] = dict(
            records=sample,
            reassigned=[
                dict(
                    terms=x,
                    changed=[
                        k for k, y, z in zip(sample, terms, x, strict=True) if y != z
                    ],
                )
                for x in variants
            ],
        )
    assert [len(cases[k]["reassigned"]) for k in PATTERNS] == [2, 3, 2]
    report = {}
    for method in index:
        vals = [
            item["coverage"][method]
            for case in cases.values()
            for item in case["records"].values()
        ]
        report[method] = dict(
            state=Counter(i["status"] for i in vals),
            has_previous=sum(bool(i.get("others")) for i in vals),
        )
    print(report)
    return dict(positions=locate(v), cases=cases, report=report)


if __name__ == "__main__":
    assert __debug__
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--check", type=Path)
    a = p.parse_args()
    result = json.loads(json.dumps(assess(a.folder)))
    if a.out:
        with a.out.open("x", encoding="utf8", newline="\n") as f:
            json.dump(result, f, ensure_ascii=False, indent=1)
    if a.check:
        assert result == load(a.check)
