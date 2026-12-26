"""已读附件后的开发规则，只用可见正文，不覆盖第一次提议。
python -B -X utf8 propose_year_groups.py article.pdf
"""

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
import re
import sys

import propose_year_uses as initial

Y = initial.YEAR
SPAN = re.compile(rf"({Y})(?:\s*(?:–|—|-|:|−|to|through|until)\s*)({Y})", re.I)
SERIES = re.compile(
    rf"{Y}(?:(?:\s*[,，]\s*|\s*[,，]?\s*(?:\.{{3}}|…)\s*[,，]?\s*|\s+and\s+){Y}){{2,}}"
)
EXPLICIT = re.compile(
    r"\b(?:(biennial(?:ly)?)|(annual(?:ly)?|yearly)|every\s+(other|\d+)\s+years?)\b",
    re.I,
)
NOISE = initial.STOP | set(
    "not its basis variables variable available example each averages average one defined sample this another given via every data total both period number including excluding".split()
)


@dataclass(frozen=True)
class Record:
    page: int
    chars: tuple
    form: str
    stated: tuple
    ellipsis: bool
    step: tuple
    words: frozenset

    def endpoints(self):
        return (self.stated[0], self.stated[-1])

    def possible_regular_steps(self):
        # 列举严格递增的等步长假设。无此假设时不能排除不规则采样。
        a, b = self.endpoints()
        return tuple(
            d
            for d in range(1, b - a + 1)
            if (b - a) % d == 0
            and all(i == d for i in self.step)
            and (self.form == "range" or self.matches_series(d))
        )

    def matches_series(self, d):
        if self.ellipsis:
            return all((year - self.stated[0]) % d == 0 for year in self.stated)
        return self.stated == tuple(range(self.stated[0], self.stated[-1] + 1, d))


def unit(text, a, b):
    punct = list(re.finditer(r"[!?。;\n]|\.(?=\s|$)", text))
    lo = max([0] + [s.end() for s in punct if s.end() <= a])
    hi = min([len(text)] + [s.start() for s in punct if s.start() >= b])
    return text[lo:hi]


def scans(pages):
    for page, text in pages.items():
        for kind, patt in (("range", SPAN), ("series", SERIES)):
            for m in patt.finditer(text):
                ys = tuple(map(int, re.findall(Y, m[0])))
                if not all(a < b for a, b in zip(ys, ys[1:])):
                    continue
                ctx = unit(text, *m.span()).lower()
                steps = []
                for s in EXPLICIT.finditer(ctx):
                    if s[1] or s[3] == "other":
                        steps.append(2)
                    elif s[2]:
                        steps.append(1)
                    else:
                        steps.append(int(s[3]))
                if kind == "series":
                    for a, b in zip(
                        list(re.finditer(Y, m[0])), list(re.finditer(Y, m[0]))[1:]
                    ):
                        sep = m[0][a.end() : b.start()]
                        if not re.search(r"\.{3}|…", sep):
                            steps.append(int(b[0]) - int(a[0]))
                words = frozenset(
                    s for s in re.findall(r"[a-z]{3,}", ctx) if s not in NOISE
                )
                yield Record(
                    page,
                    m.span(),
                    kind,
                    ys,
                    bool(re.search(r"\.{3}|…", m[0])),
                    tuple(steps),
                    words,
                )


def compare(records):
    for x, y in combinations(records, 2):
        if x.endpoints() != y.endpoints():
            continue
        left = set(x.possible_regular_steps())
        right = set(y.possible_regular_steps())
        if not left or not right:
            flag = "单处冲突或超出等步长"
        elif not left & right:
            flag = "步长冲突"
        elif left == right:
            flag = "同样约束"
        elif left <= right or right <= left:
            flag = "一处收紧"
        else:
            flag = "部分重合"
        yield x, y, flag, sorted(x.words & y.words)


def test_variants(pages, raw):
    # 只测试重排、词面干扰和局部冲突。不把修改版当成原作者写过的内容。
    def run(p):
        rec = list(scans(p))
        edges = list(compare(rec))
        return [((x.page, y.page), kind, ws) for x, y, kind, ws in edges]

    assert len(raw) == 6
    assert run(pages) == [
        ((6, 6), "同样约束", []),
        ((6, 8), "一处收紧", ["production", "sector", "shares"]),
    ]

    def variant(source, repl):
        p = pages.copy()
        assert source in p[8]
        p[8] = p[8].replace(source, repl)
        return p

    def swapped(p):
        return {k: p[k] for k in reversed(p)}

    assert run(swapped(pages))[0] == (
        (8, 6),
        "一处收紧",
        ["production", "sector", "shares"],
    )
    for alt in ["1961, 1963, …, 1969", "1961, 1963, 1965, 1967 and 1969"]:
        assert run(variant("1961,1963,...,1969", alt)) == run(pages)
    neg = variant("only available", "not available")
    assert run(neg) == run(pages)
    other = variant("sector production shares", "other measurements")
    assert run(other)[1] == ((6, 8), "一处收紧", [])
    assert run(variant("biennial", "annual"))[1][1] == "单处冲突或超出等步长"
    words = variant("1961,1963,...,1969", "odd years only")
    assert run(words) == run(pages)[:1]
    print(
        "边界：换序、两种列表可保留。改否定不敏感，换对象仍提议，删去列表后漏，明写冲突可见。"
    )


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 2:
        raise SystemExit(__doc__)
    pages = initial.prose(Path(sys.argv[1]))
    records = list(scans(pages))
    for a in records:
        print(a.page, a.chars, a.stated, a.step, a.possible_regular_steps())
    for x, y, kind, shared in compare(records):
        print("配对", x.page, y.page, x.endpoints(), kind, shared)
    test_variants(pages, records)
