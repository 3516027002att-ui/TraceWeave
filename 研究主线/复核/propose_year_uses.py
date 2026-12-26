"""只读成稿的连续文字。隐藏等宽代码和小字，先保留所有时间候选，再核对正文及另附材料。
python -B -X utf8 propose_year_uses.py article.pdf [tokenizer.json] [--save 输出.json]
"""

from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from unicodedata import normalize

import fitz

HASH = "c831e42cdd6d2bff8c6a848e04443d2e757fd469c337df450b9bef556df004a8"
YEAR = r"(?<!\d)(?:1[5-9]\d{2}|20\d{2})(?!\d)"
LINK = re.compile(
    r"^\s*(?:(?:-|−|–|—|:)|(?:to|and|through|until|up to|to the end of|till|thru))\s*$",
    re.I,
)
WORDS = re.compile(r"[a-zA-Z]+(?:[-.][a-zA-Z]+)*")
ACTION = re.compile(
    r"\b(?:we|one|they|it|this|these|same|both|instead|also|using|used|use|uses|include\w*|select\w*|apply|applied|estimate\w*|compare\w*|measure\w*|compute\w*|calculate\w*|except|only|before|after|from|between|during|over|for|average\w*|mean|period\w*|year\w*)\b",
    re.I,
)
STOP = set(
    "we a an this that the in on by under of which and to is are was were from be as at through over for it with these all they than first second between can also has have had into therefore where may their each our then or years year during period time using used".split()
)


def prose(path):
    assert sha256(path.read_bytes()).hexdigest() == HASH
    with fitz.open(path) as doc:
        out = {}
        for p in doc:
            parts = []
            for block in p.get_text(
                "dict", flags=fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES
            )["blocks"]:
                keep = []
                for line in block.get("lines", []):
                    ss = line["spans"]
                    regular = [s for s in ss if not s["flags"] & 8 and s["size"] > 10.5]
                    if not regular or not any(WORDS.search(s["text"]) for s in regular):
                        if keep:
                            parts.append(" ".join(keep))
                            keep = []
                        continue
                    item = "".join(" □ " if s["flags"] & 8 else s["text"] for s in ss)
                    keep.append(item)
                if keep:
                    parts.append(" ".join(keep))
            text = normalize("NFKC", "\n".join(parts))
            text = re.sub(r"([a-z])- +([a-z])", r"\1\2", text)
            out[p.number + 1] = re.sub(" +", " ", text)
        return out


def candidates(pages, tk=None):
    items = []
    for page, text in pages.items():
        ranges = list(re.finditer(YEAR, text))
        if not ranges:
            continue
        offs = tk.encode(text, add_special_tokens=False).offsets if tk else []
        for i, r in enumerate(ranges):
            start, end = r.span()
            if i and LINK.fullmatch(text[ranges[i - 1].end() : start]):
                continue
            if i + 1 < len(ranges) and LINK.fullmatch(
                text[end : ranges[i + 1].start()]
            ):
                end = ranges[i + 1].end()
            years = list(map(int, re.findall(YEAR, text[start:end])))
            lo = max(
                text.rfind(mark, 0, start) + 1 for mark in (". ", "? ", "! ", "\n")
            )
            hi = min(
                [len(text)]
                + [
                    text.index(mark, end) + 1
                    for mark in (". ", "? ", "! ", "\n")
                    if mark in text[end:]
                ]
            )
            span = text[lo:hi].strip()
            clues = sorted(
                set(
                    s.lower()
                    for s in WORDS.findall(span)
                    if len(s) > 2 and s.lower() not in STOP
                )
            )
            actions = [s.lower() for s in ACTION.findall(span)]
            where = [j for j, (a, b) in enumerate(offs) if a < end and b > start]
            items.append(
                dict(
                    i=len(items),
                    page=page,
                    chars=[start, end],
                    tokens=[min(where), max(where) + 1] if where else [],
                    years=years,
                    actions=actions,
                    keys=clues,
                    context=span,
                )
            )
    return items


def pair(items):
    by_key = defaultdict(list)
    for a in items:
        if len(a["years"]) == 2 and a["actions"]:
            for key in a["keys"]:
                by_key[key].append(a["i"])
    edges = []
    for a in items:
        if len(a["years"]) != 2 or not a["actions"]:
            continue
        for b in items[: a["i"]]:
            if len(b["years"]) != 2 or not b["actions"]:
                continue
            same = set(a["keys"]) & set(b["keys"])
            changed = a["years"] != b["years"]
            if not same and changed:
                continue
            edges.append(dict(pair=[b["i"], a["i"]], same=sorted(same), change=changed))
    return dict(
        repeated={k: v for k, v in sorted(by_key.items()) if len(set(v)) > 1},
        edges=edges,
    )


def run(pdf, tok=None):
    pages = prose(pdf)
    tk = None
    if tok:
        from tokenizers import Tokenizer

        assert (
            sha256(tok.read_bytes()).hexdigest()
            == "fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927"
        )
        tk = Tokenizer.from_file(str(tok))
    rows = candidates(pages, tk)
    return dict(
        pdf=HASH,
        view=sha256("\f".join(pages.values()).encode()).hexdigest(),
        items=rows,
        **pair(rows),
    )


if __name__ == "__main__":
    args = sys.argv[1:]
    out = None
    if "--save" in args:
        out = Path(args[-1])
        assert args[-2] == "--save"
        args = args[:-2]
    if not __debug__ or len(args) not in (1, 2):
        raise SystemExit(__doc__)
    result = run(*map(Path, args))
    data = (
        json.dumps(result, sort_keys=True, indent=1, ensure_ascii=False) + "\n"
    ).encode()
    if out:
        out.write_bytes(data)
    print("版本、视图、提议", HASH, result["view"], sha256(data).hexdigest())
    for r in result["items"]:
        if len(r["years"]) == 2 or r["actions"]:
            print(r["i"], r["page"], r["years"], r["tokens"], r["context"][:450])
    print(
        "全部、重复词、配对数",
        len(result["items"]),
        result["repeated"],
        len(result["edges"]),
    )
