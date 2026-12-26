"""已见论文的两处指代，按角色保存竞争读法。只用正文与可选的分词器。
python -B -X utf8 check_latter_text.py 文章.pdf [tokenizer.json]
"""

from dataclasses import dataclass
from itertools import product
from pathlib import Path
import re
from sys import argv
from unicodedata import normalize

import fitz
from check_hu import checked
from check_named_effect import token_span, tokens

# 在已有开发稿上为两个并列构造写的窄规则。特意不指定实验编号、机制名字或正向结论。
TWO = re.compile(
    r"\btwo (?:[\w-]+ ){0,2}(?:hypotheses|explanations|accounts|mechanisms)\b", re.I
)
ORD = re.compile(r"\bthe (former|latter)\b", re.I)
INSIDE = re.compile(r"\b([\w-]+),? rather than ([\w-]+)\b", re.I)
HEAD = re.compile(r"the ([\w-]+) (?:hypothesis|account)\b", re.I)
AGREE = re.compile(r"\bconsistent with the ([\w-]+) (?:hypothesis|account)\b", re.I)
DENY = re.compile(
    r"\bThe ([\w-]+) (?:hypothesis|account)\b[^.!?]{1,340}?\b(?:was|were|is|are) not supported\b",
    re.I,
)


def pages(pdf):
    with fitz.open(checked(pdf, 1)) as doc:
        return {
            i: " ".join(
                normalize(
                    "NFKC",
                    " ".join(
                        r for r in p.get_text().splitlines() if not r.strip().isdigit()
                    ),
                ).split()
            )
            for i, p in enumerate(doc, 1)
        }


@dataclass(frozen=True)
class Use:
    text: str
    split: str
    items: tuple
    role: str
    index: int
    nested: tuple
    predicate: str

    def options(self):
        def short(x):
            m = HEAD.match(x)
            return m[1] if m else x

        return (tuple(short(x) for x in self.items),) + self.nested

    def choices(self):
        return tuple(o[self.index] for o in self.options())


def propose(s):
    for pointer in ORD.finditer(s):
        # 用最近一对完整句。缺项时返回空，检测端另外留下所有未解析的命中。
        stop = s.find(".", pointer.end())
        mark = s.rfind(".", 0, pointer.start())
        start = s.rfind(".", 0, mark) + 1
        if mark < 1 or stop < 0:
            continue
        lead = s[start:mark].strip()
        outer, colon, body = lead.partition(": ")
        if not colon or not TWO.search(outer):
            continue
        last = s[mark + 1 : stop + 1].strip()
        for sep in (", while ", " or "):
            items = tuple(body.split(sep))
            if len(items) != 2 or not all(items):
                continue
            pred = s[mark + 1 : pointer.start()].strip()
            if re.fullmatch(
                r"The (?:data|results|findings) (?:do not )?support", pred, re.I
            ):
                role = "否认支持" if "not " in pred else "报告支持"
            elif re.fullmatch("If", pred, re.I):
                role = "假设前件"
            else:
                role = "未决"
            nested = tuple(m.groups() for x in items for m in INSIDE.finditer(x))
            yield Use(
                lead + ". " + last,
                sep,
                items,
                role,
                int(pointer[1].lower() == "latter"),
                nested,
                pred,
            )


def segment(tk, text, phrase):
    assert text.count(phrase) == 1
    at = text.index(phrase)
    return token_span(tk, text, at, at + len(phrase))


def variants(use, tk):
    a, b = use.items
    assert use.index == 1
    base = use.text
    rows = {}
    for p, u in product(range(2), repeat=2):
        t = base.replace(a + use.split + b, b + use.split + a) if p else base
        if u:
            t = t.replace("the latter", "the former")
        (rec,) = propose(t)
        assert rec.choices()[0] == use.options()[0][int(p == u)]
        assert rec.role == use.role
        rows[p, u] = t
    if tk is not None:
        ids = {k: tokens(tk, x) for k, x in rows.items()}
        assert all(len(x) == 76 for x in ids.values())
        for p in range(2):
            assert [
                i
                for i, (x, y) in enumerate(zip(ids[p, 0], ids[p, 1], strict=True))
                if x != y
            ] == [74]
        for u in range(2):
            assert (
                max(
                    i
                    for i, (x, y) in enumerate(zip(ids[0, u], ids[1, u], strict=True))
                    if x != y
                )
                == 66
            )
        print(
            "四版位置",
            [
                [
                    segment(tk, t, key)
                    for key in (
                        "valence hypothesis",
                        "self-binding account",
                        "self-referencing",
                        "other-referencing",
                        "support",
                        "former" if u else "latter",
                    )
                ]
                for (p, u), t in rows.items()
            ],
        )
    # 试一处等义变化，一处真改口。不能把漏检当作无效应。
    for t in (
        base.replace(", while ", ", whereas "),
        base.replace("support the", "do not support the"),
        base.replace("support the latter", "support the latter of these hypotheses"),
    ):
        print("开发改写", [(v.role, v.choices()) for v in propose(t)])
    return rows


def inspect(pdf, token=None):
    from tokenizers import Tokenizer

    tk = Tokenizer.from_file(str(checked(token, 2))) if token else None
    ps = pages(pdf)
    print("全文词面命中", [(i, m[0]) for i, s in ps.items() for m in ORD.finditer(s)])
    print("两项引介", [(i, m[0]) for i, s in ps.items() for m in TWO.finditer(s)])
    hits = [(i, t) for i, s in ps.items() for t in propose(s)]
    for i, rec in hits:
        print(i, rec.role, rec.options(), rec.choices())
    assert [(p, t.role) for p, t in hits] == [(2, "报告支持"), (15, "假设前件")]
    base = hits[0][1]
    assert base.choices() == ("self-binding", "other-referencing")
    rows = variants(base, tk)
    # 复核侧另读具名肯否，propose 和 variants 不接收后面这些匹配。
    for rx in (AGREE, DENY):
        print("异段旁证", [(i, m[1]) for i, s in ps.items() for m in rx.finditer(s)])
    assert [(i, m[1]) for i, s in ps.items() for m in AGREE.finditer(s)] == [
        (25, base.options()[0][1])
    ]
    assert [(i, m[1]) for i, s in ps.items() for m in DENY.finditer(s)] == [
        (25, base.options()[0][0])
    ]
    return rows, tk


if __name__ == "__main__":
    if not __debug__ or len(argv) not in (2, 3):
        raise SystemExit(__doc__)
    inspect(*map(Path, argv[1:]))
