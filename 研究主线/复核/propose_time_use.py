"""时间范围的候选。仅给同版文章，不给对象、页号或动作。开发例。
python -B -X utf8 propose_time_use.py article.pdf [--model english.udpipe] [--save /临时目录/单次.conllu]
"""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import re

from trace_address import read

UNITS = "second minute hour day week month quarter year".split()
RATES = dict(
    zip(
        "secondly minutely hourly daily weekly monthly quarterly yearly".split(),
        UNITS,
        strict=True,
    )
)
# 时间名词及明确的再分配、指回或区别信号。对频率词仅提出候选。
TAG = re.compile(
    r"\b(?:(?P<group>per|every|each|same|that|this|specific|given|any|different|another|other|single|particular)"
    r" (?P<unit>" + "|".join(UNITS) + r")s?|(?P<rate>" + "|".join(RATES) + r"))\b(?!-)",
    re.I,
)
COUNT = re.compile(
    r"\b(?:how (?:many|much|often)|counts?|counted|numbers?|percent(?:age)?s?|"
    r"proportions?|ratios?|totals?|sums?|frequenc(?:y|ies)|times|cases?|occurrences?|rates?)\b",
    re.I,
)
WORD = re.compile(r"[A-Za-z]+")
IGNORE = frozenset(
    (
        "a an the this that these those and or but also any no only one it he she they other "
        "with for from of to by on at in as after before each per every same specific given is are "
        "be has have had i we very much more many how who whom which where what not do does "
        "was were when its than there can so than all their if"
    ).split()
    + list(RATES)
    + UNITS
    + [v + "s" for v in UNITS]
)
SENTENCE = re.compile(r"[^.?!]+(?:[.?!]|$)")
MODELHASH = "784bd0fa85e3d831fd02a55290d0acfd05c953159dc38cc33d52e1b28add9957"


@dataclass(frozen=True, order=True)
class Hit:
    page: int
    start: int
    text: str
    following: str
    tags: tuple
    counts: tuple
    words: frozenset

    @property
    def units(self):
        return [u for u, *_ in self.tags]

    @property
    def repeated(self):
        return any(n >= 2 for n in Counter(self.units).values())

    @property
    def key(self):
        return self.page, self.start


def scan(pages):
    hits = []
    for i, page in enumerate(pages, 1):
        chunks = list(SENTENCE.finditer(page))
        for j, m in enumerate(chunks):
            s = m[0].strip()
            start = m.end() - len(m[0].rstrip()) + len(m[0]) - len(m[0].lstrip())
            assert page[start : start + len(s)] == s
            tags = []
            for t in TAG.finditer(s):
                name = t["unit"].lower() if t["unit"] else RATES[t["rate"].lower()]
                tags.append((name, t.start(), t.end(), t[0]))
            if not tags:
                continue
            counts = tuple(c[0] for c in COUNT.finditer(s))
            words = frozenset(WORD.findall(s.lower())) - IGNORE
            after = chunks[j + 1][0].strip() if j + 1 < len(chunks) else ""
            hits.append(Hit(i, start, s, after, tuple(tags), counts, words))
    return hits


def pair(hits):
    bank = defaultdict(list)
    overlap = Counter()
    for h in hits:
        if not h.counts:
            continue
        for word in sorted(h.words):
            for g in bank[word]:
                if set(g.units) != set(h.units):
                    overlap[g, h] += 1
            bank[word].append(h)
    return sorted(p for p, n in overlap.items() if n >= 2)


def inputs(hits, pairs):
    lines = []
    in_pair = set(h for p in pairs for h in p)
    for h in hits:
        if h in in_pair:
            lines.append((h.key, 0, h.text))
        if h.repeated and h.following:
            lines.append((h.key, 1, h.following))
    return lines


def parse(lines, model, dest):
    from ufal.udpipe import Model, Pipeline, ProcessingError

    assert sha256(model.read_bytes()).hexdigest() == MODELHASH
    if len(lines) > 10 or sum(len(WORD.findall(s)) for _, _, s in lines) > 450:
        raise ValueError("超过原定句法预算，先保留文本结果")
    net = Model.load(str(model))
    if net is None:
        raise ValueError("模型读取失败")
    pipe = Pipeline(net, "tokenize", Pipeline.DEFAULT, Pipeline.DEFAULT, "conllu")
    err = ProcessingError()
    raw = []
    for key, rel, s in lines:
        v = pipe.process(s, err)
        if err.occurred():
            raise ValueError(err.message)
        raw.append(f"# entry = {key[0]} {key[1]} {rel}\n" + v)
    content = "".join(raw)
    if dest is not None:
        with dest.open("xb") as f:
            f.write(content.encode())
    return content


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("article", type=Path)
    ap.add_argument("--model", type=Path)
    ap.add_argument("--save", type=Path)
    args = ap.parse_args()
    pages = read(args.article)
    hits = scan(pages)
    print(
        "全文页数",
        len(pages),
        "时间命中句",
        len(hits),
        "时间标记",
        sum(len(h.tags) for h in hits),
        "带计数候选",
        sum(bool(h.counts) for h in hits),
    )
    for h in hits:
        print(h.key, [z[-1] for z in h.tags], h.counts, "重复" if h.repeated else "")
    pairs = pair(hits)
    for g, h in pairs:
        print(g.key, h.key, sorted(g.words & h.words))
    assert set(pairs) == {
        (a, b)
        for a, b in combinations(hits, 2)
        if a.counts
        and b.counts
        and set(a.units) != set(b.units)
        and len(a.words & b.words) >= 2
    }
    lines = inputs(hits, pairs)
    print(
        "配对数",
        len(pairs),
        "待解析数",
        len(lines),
        "英文词",
        sum(len(WORD.findall(s)) for _, _, s in lines),
    )
    for rec in lines:
        print(*rec)
    if args.model:
        conllu = parse(lines, args.model, args.save)
        print(sha256(conllu.encode()).hexdigest())
        print(conllu)


if __name__ == "__main__":
    main()
