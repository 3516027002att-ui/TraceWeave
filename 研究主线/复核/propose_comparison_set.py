"""从需要比较对象的限定词出发。开发用，读过原文，不能作未见测试。
python -B -X utf8 propose_comparison_set.py fine.pdf [--other hits.json] [--cache saved.conllu]
"""

import argparse
from bisect import bisect_right
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re

from trace_address import read

A = frozenset("only alone sole single another".split())
B = {"how many", "how much", "number of", "count of"}
C = {"every time", "each time", "each occurrence"}
WORDS = re.compile(r"\b[a-z]+\b", re.I | re.ASCII)


def marks(pages, radius=2):
    hits = {k: [] for k in ("A", "B", "C", "pairs")}
    for page, text in enumerate(pages, 1):
        rights = [
            i + 1
            for i, ch in enumerate(text)
            if ch in ".!?" and (i == len(text) - 1 or text[i + 1] not in ".!?")
        ]
        if not rights or rights[-1] < len(text):
            rights.append(len(text))
        seen = defaultdict(dict)
        prev = None
        for word in WORDS.finditer(text):
            part = word.group().lower()
            seg = bisect_right(rights, word.start())
            lo = rights[seg - 1] if seg else 0
            end = rights[seg]
            start = lo
            while text[start].isspace():
                start += 1

            def emit(field, at):
                hits[field].append([page, start, end, at, text[at : word.end()]])
                seen[field][seg] = start

            if part in A:
                emit("A", word.start())
            if prev and text[prev.end() : word.start()] == " ":
                bigram = prev.group().lower() + " " + part
                if bigram in B:
                    emit("B", prev.start())
                if bigram in C or prev.group().lower() == "per":
                    emit("C", prev.start())
            prev = word
        for i, first in seen["A"].items():
            for j in range(i - radius, i + radius + 1):
                if i != j and j in seen["B"]:
                    hits["pairs"].append([page, first, seen["B"][j]])
    return hits


def baseline(pages, h):
    """仅从限制句中有独立条件的情况提议。限制词不自动解释为人数。"""
    for page, a, b in h["pairs"]:
        fields = [
            [r for r in h[k] if r[0] == page and r[1] == x]
            for x, k in ((a, "A"), (b, "B"))
        ]
        s, t = [pages[page - 1][f[0][1] : f[0][2]] for f in fields]
        pred = bool(re.search(r"\b(?:if|unless|when|provided|wherever)\b", s, re.I))
        shared = set()
        for x in WORDS.finditer(s):
            if len(x.group()) < 4:
                continue
            stem = x.group().lower().removesuffix("s")
            if any(
                y.group().lower().removesuffix("s") == stem for y in WORDS.finditer(t)
            ):
                shared.add(stem)
        yield (page, a, b), pred, sorted(shared)


def changes(text):
    """用两句的原位置建立事后核对，不在提议端用这些位置。"""
    first, second = text[260:413], text[414:488]
    assert first.endswith("same day.") and second.endswith("only one.")
    mid = "This point bears repeating. It matters here. "
    yield "原句", text, 414, 260
    yield (
        "条件提前",
        text[:260] + second + " " + first + text[488:],
        260,
        260 + len(second) + 1,
    )
    yield (
        "插一句",
        text[:414] + mid.split(". ")[0] + ". " + text[414:],
        414 + len(mid.split(". ")[0]) + 2,
        260,
    )
    yield "插两句", text[:414] + mid + text[414:], 414 + len(mid), 260
    yield "合句", text[:412] + "; t" + text[415:], 260, 260
    yield (
        "异日",
        text.replace("on the same day", "on a different day"),
        414 + len("a different") - len("the same"),
        260,
    )
    yield "否定消失", text.replace("is not the only one", "is the only one"), 414, 260
    yield (
        "显写另一人",
        text.replace(
            "the parent is not the only one",
            "at least one other parent also comes late that day",
        ),
        414,
        260,
    )
    yield (
        "前置指定日",
        text.replace(
            "The cost that a parent", "On a specific day, the cost that a parent"
        ).replace("late on a specific day", "late"),
        415,
        260,
    )
    yield "当周", text.replace("on the same day", "in the same week"), 415, 260
    yield (
        "省去",
        text.replace(" on the same day.", "."),
        414 - len(" on the same day"),
        260,
    )


def check_changes(pages):
    for name, text, a, b in changes(pages[12]):
        assert "increase" in text[a : a + 180] and "how many" in text[b : b + 180]
        ps = pages[:12] + [text] + pages[13:]
        h = marks(ps)
        local = [
            (idx, cond, stems) for idx, cond, stems in baseline(ps, h) if idx[0] == 13
        ]
        print(
            name,
            "两句合一" if a == b else (a, b),
            "候选",
            local,
            "定位",
            [13, a, b] in h["pairs"],
        )


def parse_entries(raw):
    if (
        sha256(raw).hexdigest()
        != "632c608f578e1b41c21ee5007a6c2e421a3e28cb4351623c2e88d030fc163d47"
    ):
        raise ValueError("请用同版原句解析缓存")
    entries = {}
    for part in raw.decode().split("# entry = ")[1:]:
        text = part.splitlines()
        if part.count("# sent_id") != 1:
            continue
        key = tuple(map(int, text[0].split()))
        rows = [row.split("\t") for row in text[1:] if row and row[0].isdigit()]
        sentence = next(row[9:] for row in text if row.startswith("# text = "))
        offsets = {}
        pos = 0
        for row in rows:
            assert sentence[pos:].lstrip().startswith(row[1])
            left = sentence.index(row[1], pos)
            pos = left + len(row[1])
            offsets[int(row[0])] = (left, pos)
        entries[key] = (
            sentence,
            {int(r[0]): (r[2].lower(), int(r[6]), r[7]) for r in rows},
            offsets,
        )
    return entries


def shared_roles(h, entries, pages):
    """给定有缓存的两句，按共同名词、条件和计量中心连角色。只交局部记录。"""
    lookup = {}
    for (pg, off, rel), (sentence, dep, addresses) in entries.items():
        if rel:
            start = pages[pg - 1].index(sentence, off)
        else:
            start = off
        assert pages[pg - 1].index(sentence, off) == start
        lookup[pg, start] = (
            dep,
            {i: (pg, start + x, start + y) for i, (x, y) in addresses.items()},
        )
    for page, a, b in h["pairs"]:
        if not ((page, a) in lookup and (page, b) in lookup):
            print((page, a, b), "原缓存没有齐全的两句单句解析")
            continue
        cond, x = lookup[page, a]
        count, y = lookup[page, b]

        def child(graph, i):
            return [
                (j, lemma, dep) for j, (lemma, head, dep) in graph.items() if head == i
            ]

        def find(graph, phrase):
            return [i for i, (lemma, _, _) in graph.items() if lemma in phrase]

        for cue in find(cond, A):
            center = cond[cue][1]
            side = child(cond, center)
            if not any(r == "mark" for _, _, r in side):
                continue
            for n in find(count, {"many", "much"}):
                if not any(t == "how" for _, t, _ in child(count, n)):
                    continue
                population = count[n][1]
                if population not in count:
                    continue
                obj, event, role = count[population]
                for sub, lemma, rel in side:
                    if rel != "nsubj" or lemma != obj:
                        continue
                    print(
                        "关联的角色",
                        obj,
                        x[sub],
                        y[population],
                        "数量侧",
                        role,
                        y.get(event),
                        "条件中心",
                        x[center],
                        "附属",
                        [
                            (t, x[i])
                            for i, t, r in side
                            if r in ("mark", "advmod", "amod")
                        ],
                    )
                    root = cond[center][1]
                    subj = [i for i, t, r in child(cond, root) if r == "nsubj"]
                    for i in subj:
                        for j, t, r in child(cond, i):
                            if r != "nmod":
                                continue
                            print(
                                "主句",
                                x[i],
                                x[j],
                                x.get(root),
                                "与数量句同词元",
                                [(t, y[k]) for k in find(count, {t})],
                            )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf", type=Path)
    ap.add_argument("--other", type=Path)
    ap.add_argument("--cache", type=Path)
    args = ap.parse_args()
    pages = read(args.pdf)
    h = marks(pages)
    print({k: len(v) for k, v in h.items()})
    if args.other:
        other = json.loads(args.other.read_text(encoding="utf8"))
        if h != other:
            raise ValueError({k: (v, other[k]) for k, v in h.items() if v != other[k]})
        print("两份索引逐项一致")
    for rec in baseline(pages, h):
        print(rec)
    if args.cache:
        shared_roles(h, parse_entries(args.cache.read_bytes()), pages)
    check_changes(pages)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("请启用断言")
    main()
