"""已知论文上的文字开发诊断。第一次只给 PDF，可另读本轮封存的句法。
python -B -X utf8 propose_caret_roles.py paper.pdf [--model english.udpipe --save 结果.conllu | --cache 已有.conllu]
"""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import re

from propose_caret import PDF, read
from propose_time_use import parse, WORD

STOP = read.STOP | set(
    "was were been have had are does than these those using used under between without based then only may can will must could should would one such same each both any new all over into here again also and not has ours how much many there more less other some its out off about before after they while due first another where see their when relative which given case initial above below this from best that".split()
)
PAIR = re.compile(r"(?=\b([a-zA-Z]{3,}) ([a-zA-Z]{3,})\b)")
SRC = re.compile(
    r"\b(?:using|with|based on|determined by|computed from|from|learned on|derived from|estimated on|fitted on|fit on) (?:the |a |an )?$",
    re.I,
)
DST = re.compile(
    r"\b(?:appl(?:y|ied|ies|ying)|transfer\w*|adapt\w*|extend\w*|deploy\w*) (?:[a-z]+ ){0,4}?(?:to|on) (?:the |a |an )?$",
    re.I,
)
REST = re.compile(r"\b(?:only|except|exclusively|all other|never|not)\b", re.I)
MAY = re.compile(r"\b(?:can|may|might|could)\b", re.I)
DET = re.compile(
    r"\b(?:determin\w*|comput\w*|deriv\w*|fit(?:ted)?|learn\w*|estimat\w*|select\w*|choos\w*)\b",
    re.I,
)


def view(pdf):
    old = read.PAPER
    try:
        read.PAPER = PDF
        return read.view(pdf)
    finally:
        read.PAPER = old


def noun(w):
    return (
        w[:-1]
        if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is"))
        else w
    )


def occurrences(s):
    for m in PAIR.finditer(s):
        x, y = m[1].lower(), noun(m[2].lower())
        if x not in STOP and y not in STOP and x != y:
            yield x, y, m.start(1), m.end(2)


def propose(parts):
    freq = Counter((x, y) for p, s in parts for x, y, _, _ in occurrences(s))
    out = []
    marks = []
    for i, (p, s) in enumerate(parts):
        h = []
        for x, y, a, b in occurrences(s):
            if freq[x, y] < 2:
                continue
            prefix = s[:a]
            src = SRC.search(prefix)
            dst = DST.search(prefix)
            role = "to" if dst else "from" if src else "?"
            h.append((x, y, i, a, b, role))
        for u, v in combinations(h, 2):
            if u[1] == v[1] and u[0] != v[0]:
                out.append(
                    (
                        i,
                        p,
                        u,
                        v,
                        bool(REST.search(s)),
                        bool(DET.search(s)),
                        bool(MAY.search(s)),
                    )
                )
        marks.append(h)
    linked = []
    for i, h in enumerate(marks):
        for x in h:
            if x[-1] == "?":
                continue
            for j in range(max(0, i - 1), min(len(parts), i + 2)):
                for y in marks[j]:
                    if (
                        x[-1] == "from"
                        and y[-1] == "to"
                        and x[1] == y[1]
                        and x[0] != y[0]
                    ):
                        linked.append((x, y))
    return out, linked


def versions(s):
    # 只在已经读到原件后的局部做变化，提议不读这组字符串。
    a, b = s.rstrip(".").split(" and can be ")
    assert b.startswith("applied to ")
    obj, act = a.split(" can be ")
    assert "training set" in a and "test set" in b
    dest = b.split(" to ", 1)[1]

    def swap(v):
        return (
            v.replace("training set", "TEMP")
            .replace("test set", "training set")
            .replace("TEMP", "test set")
        )

    return [
        ("原句", [s]),
        ("换两组", [swap(s)]),
        ("倒装", [f"{obj} can be {b} and can be {act}."]),
        ("分句", [f"{a}.", f"It can be {b}."]),
        ("否定", [s.replace("and can be applied", "but cannot be applied")]),
        ("只检查", [s.replace("to determine values", "to check existing values")]),
        ("少一方", [s.replace(" or future samples", "")]),
        ("一并倒换", [swap(f"{obj} can be {b} and can be {act}.")]),
        (
            "后置来源",
            [
                f"Values for predictor transformations can be determined by {obj.lower()} and applied to {dest} after being estimated on the training set."
            ],
        ),
    ]


def display(parts):
    paired, linked = propose(parts)
    print("正文段、同段成对、来源和接收的定向", len(parts), len(paired), len(linked))
    for n in paired:
        i, p, x, y, rest, det, may = n
        print(i, p, x[0], y[0], x[1], x[-1], y[-1], int(rest), int(det), int(may))
    print("有向", linked)
    for x, y in linked:
        print(x[2], y[2], parts[x[2]], parts[y[2]] if y[2] != x[2] else "")
    return paired, linked


def cases(parts):
    lines = []
    for k, (title, vs) in enumerate(versions(parts[89][1])):
        alt = parts[:89] + [(parts[89][0], t) for t in vs] + parts[90:]
        paired, linked = propose(alt)
        here = [
            (u[0], v[0])
            for u, v in linked
            if 89 <= min(u[2], v[2]) and max(u[2], v[2]) < 89 + len(vs)
        ]
        print(
            title,
            len(paired),
            len(linked),
            here,
            [int(bool(a.search(" ".join(vs)))) for a in [MAY, DET, REST]],
        )
        for j, t in enumerate(vs):
            lines.append(((89, k), j, t.replace("□", "given")))
    print("输入数和词数", len(lines), sum(len(WORD.findall(s)) for a, b, s in lines))
    return lines


def analyse(raw, lines):
    assert len(raw.split("# entry = ")[1:]) == len(lines)
    for record, ((i, k), j, s) in zip(raw.split("# entry = ")[1:], lines, strict=True):
        ll = record.splitlines()
        assert ll[0] == f"{i} {k} {j}"
        assert " ".join(v[9:] for v in ll if v.startswith("# text = ")) == s
        data = [
            t.split("\t")
            for t in ll[1:]
            if t and t[0].isdigit() and t.split("\t")[0].isdigit()
        ]
        nodes = {int(t[0]): (t[1], t[2], int(t[6]), t[7]) for t in data}
        assert len(nodes) == len(data)
        print(k, j, " ".join(f"{a}/{b}:{d}>{c}" for a, (b, _, c, d) in nodes.items()))
    print("解析内容", sha256(raw.encode()).hexdigest())


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("pdf", type=Path)
    ap.add_argument("--model", type=Path)
    ap.add_argument("--save", type=Path)
    ap.add_argument("--cache", type=Path)
    args = ap.parse_args()
    if not __debug__:
        raise SystemExit("保留断言")
    assert (
        sha256(
            Path(__file__).with_name("caret两组-读句法前.md").read_bytes()
        ).hexdigest()
        == "06ec650b0066bd0e953d9392caa06d5ff6f0749c1bfa996e1c520650850e10a0"
    )
    parts = view(args.pdf)
    display(parts)
    lines = cases(parts)
    if args.model:
        assert args.save and not args.cache
        analyse(parse(lines, args.model, args.save), lines)
    elif args.cache:
        analyse(args.cache.read_bytes().decode(), lines)
