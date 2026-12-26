"""成稿中先找实参变动，再回查集合的差。开发用，无附件或脚注输入。
python -B -X utf8 propose_missing_member.py article.pdf [tokenizer.json]
"""

from dataclasses import dataclass
from hashlib import sha256
from itertools import permutations
from pathlib import Path
import re
import sys
from unicodedata import normalize

import fitz
import propose_year_uses as old

VEC = re.compile(r"(?<!\w)c\(\s*\d+(?:\s*[:,]\s*\d+)*\s*\)")
BIND = re.compile(
    r"(?<![.\w])([A-Za-z]+(?:\.[a-z]+)+)\s*(?:=|to)\s*(\d+|c\([\d:, ]+\))\s*(?=[,.)]|\band\b)"
)
WORD = r"([A-Z][A-Za-z]*(?: [A-Za-z]+)?)"
# 仅取已明写 “... number i which is the ...” 或 “... is ... number i” 的短短一段
ALIAS = re.compile(
    r"\b[a-z]+ number (\d+) which is the "
    + WORD
    + r"(?=[,. )])|\b"
    + WORD
    + r" is [a-z]+ number (\d+)\b"
)


@dataclass(frozen=True)
class Arg:
    page: int
    where: tuple
    key: str
    value: int | frozenset


def expand(s):
    if s.isdigit():
        return int(s)
    result = []
    for elem in s[2:-1].split(","):
        ends = list(map(int, elem.split(":")))
        if len(ends) == 1:
            result.extend(ends)
        elif len(ends) == 2 and abs(ends[0] - ends[1]) < 1000:
            step = 1 if ends[0] <= ends[1] else -1
            result.extend(range(ends[0], ends[1] + step, step))
        else:
            raise ValueError(s)
    assert len(result) == len(set(result))
    return frozenset(result)


def view(pdf):
    assert sha256(pdf.read_bytes()).hexdigest() == old.HASH
    with fitz.open(pdf) as doc:
        # 扔掉脚注小字。禁止用其文字先断定有排除。
        pages = {}
        for p in doc:
            parts = []
            for block in p.get_text(
                "dict", flags=fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES
            )["blocks"]:
                for line in block.get("lines", []):
                    parts.append(
                        "".join(
                            sp["text"]
                            for sp in line["spans"]
                            if sp["size"] >= 10.5 or sp["flags"] & 8
                        )
                    )
            pages[p.number + 1] = " ".join(normalize("NFKC", " ".join(parts)).split())
    return pages


def proposals(pages):
    calls = []
    aliases = {}
    for page, text in pages.items():
        for m in ALIAS.finditer(text):
            k = int(m[1] or m[4])
            aliases.setdefault(k, set()).add(m[2] or m[3])
        args = [Arg(page, m.span(2), m[1], expand(m[2])) for m in BIND.finditer(text)]
        for a, b in zip(args, args[1:]):
            if a.key.rsplit(".", 1)[1] != b.key.rsplit(".", 1)[1]:
                continue
            if a.key == b.key or type(a.value) is type(b.value):
                continue
            if isinstance(a.value, int):
                calls.append((a, b))
            else:
                calls.append((b, a))
    pairs = []
    for (a, b), (c, d) in permutations(calls, 2):
        if (a.key, b.key) != (c.key, d.key):
            continue
        universe = b.value | {a.value}
        others = d.value | {c.value}
        if not others < universe or a.value in b.value or c.value in d.value:
            continue
        pairs.append((a, b, c, d, universe - others))
    return calls, pairs, aliases


def run(pdf, tok=None):
    visible = view(pdf)
    nums = [(p, m[0]) for p, s in visible.items() for m in VEC.finditer(s)]
    print("数字向量", nums)
    assert len(nums) == 4 and all(
        "is excluded from the pools" not in s for s in visible.values()
    )
    calls, pairs, aliases = proposals(visible)
    print(
        "实参对",
        calls,
        "缺口",
        [(a.page, c.page, sorted(v)) for a, _, c, _, v in pairs],
        "别名",
        aliases,
    )
    assert len(calls) == 2 and len(pairs) == 1
    a, b, c, d, left = pairs[0]
    assert (a.page, c.page, a.value, c.value, left) == (7, 14, 17, 10, {17})
    assert aliases[17] == {"Basque country"} and aliases[10] == {"Catalonia"}
    assert not proposals(old.prose(pdf))[0]
    assert proposals(dict(reversed(list(visible.items()))))[1] == pairs
    flipped = visible.copy()
    left_arg = "treatment.identifier to 10"
    right_arg = "controls.identifier to c(2:9,11:16,18)"
    phrase = f"{left_arg} and the {right_arg}"
    assert phrase in flipped[d.page]
    flipped[d.page] = flipped[d.page].replace(phrase, f"{right_arg} and the {left_arg}")
    assert proposals(flipped)[1][0][-1] == left
    p = visible.copy()
    p[d.page] = p[d.page].replace("c(2:9,11:16,18)", "c(18,11:16,2:9)")
    assert proposals(p)[1][0][-1] == left
    p[d.page] = p[d.page].replace("c(18,11:16,2:9)", "c(18,11:17,2:9)")
    assert len(proposals(p)[0]) == 2 and not proposals(p)[1]
    # 两名单同长时可能互有独占项。当前规则只报严格包含，特意保存未报例。
    p[d.page] = p[d.page].replace("c(18,11:17,2:9)", "c(19,11:16,2:9)")
    assert len(proposals(p)[0]) == 2 and not proposals(p)[1]
    print("调页序、调列序仍保留。补全、不相含或拿掉等宽实参后没有这条提议。")
    if tok:
        from tokenizers import Tokenizer

        assert (
            sha256(tok.read_bytes()).hexdigest()
            == "fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927"
        )
        tk = Tokenizer.from_file(str(tok))
        with fitz.open(pdf) as doc:
            for i in (a, b, c, d):
                full = " ".join(normalize("NFKC", doc[i.page - 1].get_text()).split())
                s = visible[i.page][slice(*i.where)]
                (match,) = [
                    m for m in BIND.finditer(full) if m[1] == i.key and m[2] == s
                ]
                at = match.start(2)
                pos = [
                    j
                    for j, (x, y) in enumerate(
                        tk.encode(full, add_special_tokens=False).offsets
                    )
                    if x < at + len(s) and y > at
                ]
                print(
                    "成稿页、实参、字符和原词",
                    i.page,
                    s,
                    (at, at + len(s)),
                    (min(pos), max(pos) + 1),
                )


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) not in (2, 3):
        raise SystemExit(__doc__)
    run(*map(Path, sys.argv[1:]))
