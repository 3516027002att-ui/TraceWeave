"""只读核对 caret 期刊示例、PDF 和已交候选。不是通用 R 分析器。
python -B -X utf8 check_caret_sources.py paper.pdf 1824 1825 [--repeat hits.json]
"""

from argparse import ArgumentParser
from difflib import SequenceMatcher
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import re
from unicodedata import normalize

import fitz
import propose_caret as proposal

EXAMPLE = "a6af3f3acda2b8d4127d4e7ee9b81c7631aa37a8dc92111ef72be16ad62b67e7"
ERRATUM = "d4fdeadd7aaaad4205f03a97c21263999d4e889ab40ad8196bf97ecc7bdfc8e3"
SNAPSHOT = "420f7eff77327b1c3ff65f57c6ec2016d32976cbb990a04de89542791c9f2553"
CHECK = "cc74d89ac72edf880c45f5067f6f09dc97a02722e8f63509f14731d2fa0e7870"
SYMBOL = r"[a-zA-Z.][a-zA-Z0-9._]*"
LEX = re.compile(r'"[^"\n]*"|' + SYMBOL + r"|<-|==|[\d]+|\S")


def verify(path, digest):
    assert sha256(path.read_bytes()).hexdigest() == digest, path


def trace(path):
    """本例没有引号内转义、嵌套赋值或局部同名遮蔽。先按词切，再按括号栈还原指令。"""
    verify(path, EXAMPLE)
    out, defs, calls = [], {}, {}
    stack = []
    tok = []
    for no, line in enumerate(path.read_text(encoding="utf8").splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if not tok:
            start = no
        for w in LEX.findall(line):
            if w in ("[", "("):
                stack.append(w)
            if w in ("]", ")"):
                assert stack.pop() == {"]": "[", ")": "("}[w]
            tok.append(w)
        if stack:
            continue
        lhs = tok[0] if tok[1:2] == ["<-"] else None
        body = tok[2:] if lhs else tok[:]
        assert "<-" not in body and (not lhs or re.fullmatch(SYMBOL, lhs))
        refs = [
            defs[w]
            for j, w in enumerate(body)
            if w in defs
            and not (j and body[j - 1] == "$")
            and body[j + 1 : j + 2] not in (["("], ["="])
        ]
        out.append([start, no, lhs, refs])
        if lhs:
            defs[lhs] = start
        calls[start] = tok
        tok = []
    assert not stack and not tok
    return out, calls


def prompts(pdf):
    """只对这份 PDF 还原 R 提示、跨行赋值及续行，不读打印结果。"""
    out = {}
    with fitz.open(pdf) as doc:
        k = 0
        for p in doc:
            lines = [
                " ".join(
                    normalize("NFKC", "".join(s["text"] for s in ln["spans"])).split()
                )
                for b in p.get_text(
                    "dict", flags=fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES
                )["blocks"]
                for ln in b["lines"]
            ]
            for j, ln in enumerate(lines):
                if not ln.startswith("R>"):
                    continue
                text = ln[2:].strip()
                while (
                    text
                    and j + 1 < len(lines)
                    and (
                        lines[j + 1].startswith("<-")
                        or lines[j + 1].startswith("+")
                        or text.endswith("<-")
                        or text.count("(") > text.count(")")
                    )
                ):
                    j += 1
                    text = (text + " " + lines[j].removeprefix("+").strip()).strip()
                if text:
                    out[k] = LEX.findall(text)
                k += 1
    assert k == 50
    return out


def compare(pdf, ex, err, repeat=None, detail=False):
    verify(Path(proposal.__file__), CHECK)
    verify(err, ERRATUM)
    assert "zero-variance" in err.read_text(encoding="utf8")
    snap = proposal.make(pdf)
    assert sha256(proposal.encode(snap)).hexdigest() == SNAPSHOT
    sent = json.loads(Path(__file__).with_name("caret提交-两轨.json").read_bytes())
    for name, r in snap.items():
        assert sent[name] == [
            next(x for x in r["offers"] if x["pos"] == i) for i in r["selected"]
        ]
    rec, calls = trace(ex)
    if repeat:
        independent = json.loads(repeat.read_bytes())
        assert rec == independent, [
            (a, b) for a, b in zip(rec, independent, strict=True) if a != b
        ]
        print("两种索引逐条相同", len(rec))
    printed = prompts(pdf)
    seq = SequenceMatcher(
        None,
        list(map(tuple, printed.values())),
        list(map(tuple, calls.values())),
        autojunk=False,
    )
    mapping = {}
    for op, a, b, c, d in seq.get_opcodes():
        pp = list(printed)[a:b]
        ss = list(calls)[c:d]
        if op == "equal":
            mapping.update(zip(ss, pp, strict=True))
        else:
            print("差异", op, pp, ss)
            if op != "insert":
                print([printed[k] for k in pp], [calls[k] for k in ss])
    print(
        "提示、非空、示例、相同词序",
        len(snap["ops"]["rows"]),
        len(printed),
        len(rec),
        len(mapping),
    )
    if detail:
        for k, end, lhs, rr in rec:
            print(k, mapping.get(k), lhs, rr)
    inputs = {
        mapping[k]: [mapping.get(j) for j in rr]
        for k, end, lhs, rr in rec
        if k in mapping
    }
    writes = {x["pos"] for x in snap["ops"]["rows"] if x["write"]}
    multi = [k for k, _, _, rr in rec if len(set(rr)) >= 2]
    candidates = {x["pos"] for x in snap["ops"]["offers"]}
    print("至少两项", multi)
    print(
        "未识别的赋值提示",
        [
            mapping[k]
            for k, end, lhs, rr in rec
            if k in mapping and lhs and mapping[k] not in writes
        ],
    )
    print("未认名的提示", [x["pos"] for x in snap["ops"]["rows"] if x["op"] == "?"])
    print("全部匿名接收候选", sorted(candidates))
    print("多来源且接收处进候选", [k for k in multi if mapping.get(k) in candidates])
    print(
        "其中各来源可供挑选",
        [
            k
            for k in multi
            if mapping.get(k) in candidates and set(inputs[mapping[k]]) <= writes
        ],
    )
    print(
        "其中接收处获选",
        [k for k in multi if mapping.get(k) in snap["ops"]["selected"]],
    )
    # 已知答案时的上限。只解除来源资格限制，不能把它算作再次成功提议。
    needs = {
        mapping[k]: set(inputs[mapping[k]]) - writes
        for k in multi
        if mapping.get(k) in candidates
    }
    assert None not in set.union(*needs.values())
    print("逐项缺的来源", needs)
    pool = sorted(set.union(*needs.values()))
    best = []
    for cost in range(len(pool) + 1):
        count, choice = max(
            (sum(s.issubset(choice) for s in needs.values()), choice)
            for choice in combinations(pool, cost)
        )
        best.append(count)
        print("若事后放回", choice, "最多可问", count)
    assert best == [0, 3, 5, 6]
    print(
        "纯正文候选含第 37、45、89 段",
        [x["pos"] for x in snap["prose"]["offers"] if x["pos"] in (37, 45, 89)],
    )
    for x in sent["ops"]:
        i = x["pos"]
        q = inputs[i]
        print(
            "提交",
            i,
            "真实直接来源",
            q,
            "按整列同序命中",
            [j for j in ("pair", "lex", "near", "reverse") if x[j] == q],
            "单项重合",
            {j: sorted(set(x[j]) & set(q)) for j in ("pair", "lex", "near", "reverse")},
        )
    return rec, mapping


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__)
    for name in ("pdf", "example", "erratum"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--repeat", type=Path)
    ap.add_argument("--detail", action="store_true")
    args = ap.parse_args()
    if not __debug__:
        raise SystemExit("保留断言")
    compare(args.pdf, args.example, args.erratum, args.repeat, args.detail)
