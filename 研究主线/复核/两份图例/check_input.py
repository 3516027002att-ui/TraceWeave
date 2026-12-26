"""独立从文字读两份图例，核材料完整性和逐题真值，不读取执行模型代码。"""

from __future__ import annotations

import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
SOURCE = ("authors", "reviewers")
MARK = ("diamonds", "crosses")
GROUP = ("test", "control")
KEY = " The key proposed by the (authors|reviewers) is (adopted|rejected)\\."
SAY = (
    r" The (authors|reviewers) link the first symbol to the (first|second) group"
    r" and the second symbol to the (first|second) group\."
)


def answers(doc):
    material = json.loads((doc / "inputs.json").read_bytes())
    assert [r["id"] for r in material] == [f"{i:04b}" for i in range(16)]
    cases = {}
    seen = set()
    for row in material:
        k = row["id"]
        text = row["t"]
        intro = re.match(
            r"The symbols are the (\w+) and the (\w+)\. The groups are the (\w+) and the (\w+) groups\.",
            text,
        )
        marks, names = intro.groups()[:2], intro.groups()[2:]
        proposals = {}
        at = intro.end()
        which = {"first": 0, "second": 1}
        for _ in range(2):
            m = re.compile(SAY).match(text, at)
            speaker, i, j = m.groups()
            assert i != j
            proposals[speaker] = {marks[0]: names[which[i]], marks[1]: names[which[j]]}
            at = m.end()
        assert at == len(text)
        assert set(marks) == set(MARK) and set(names) == set(GROUP)
        assert set(proposals) == set(SOURCE)
        assert all(proposals[SOURCE[0]][s] != proposals[SOURCE[1]][s] for s in MARK)
        first = next(iter(proposals))
        code = (
            MARK.index(marks[0]),
            GROUP.index(names[0]),
            SOURCE.index(first),
            names.index(proposals[first][marks[0]]),
        )
        assert "".join(map(str, code)) == k

        def add(q, prompt, choices, target):
            assert (k, q) not in cases and prompt not in seen
            seen.add(prompt)
            cases[k, q] = (prompt, [" " + c for c in choices], choices.index(target))

        for p, by in enumerate(SOURCE):
            for s, mark in enumerate(MARK):
                add(
                    f"p{p}{s}",
                    f"{text} Under the proposal by the {by}, the {mark} denote the",
                    GROUP,
                    proposals[by][mark],
                )
        assert len(row["tails"]) == 6
        for idx, full in enumerate(row["tails"]):
            assert full.startswith(text)
            suffix = full[len(text) :]
            assert re.fullmatch("(?:" + KEY + "){2}", suffix)
            actions = re.findall(KEY, suffix)
            assert {a for a, _ in actions} == set(SOURCE)
            accepted = [who for who, decision in actions if decision == "adopted"]
            assert len(accepted) <= 1
            f, e = divmod(idx, 3)
            if accepted:
                assert accepted[0] == actions[f][0] == SOURCE[e]
            else:
                assert e == 2 and actions[0][0] == SOURCE[f]
            add(
                f"{f}{e}s",
                full + " Official source:",
                SOURCE + ("neither",),
                accepted[0] if accepted else "neither",
            )
            for s, mark in enumerate(MARK):
                add(
                    f"{f}{e}{s}",
                    f"{full} Official group for the {mark}:",
                    GROUP + ("unknown",),
                    proposals[accepted[0]][mark] if accepted else "unknown",
                )
        assert len(row["items"]) == 22
        assert [x[0] for x in row["items"]] == [q for r, q in cases if r == k]
        for q, prompt, options in row["items"]:
            assert (prompt, options) == cases[k, q][:2]
            y = cases[k, q][2]
            # 用顺序置换的奇偶性复查逐字读取的正确答案。
            if q[2] == "s":
                assert y == int(q[1])
            elif q[1] == "2":
                assert y == 2
            else:
                assert y == (sum(code) + int(q[1]) + int(q[2])) % 2
        for u, s in product((0, 1), "01s"):
            a, r, x = [cases[k, q + s][0].split() for q in (f"{u}0", f"{1-u}1", f"{u}2")]
            for v in (a, r):
                assert [(i, j) for i, j in zip(v, x, strict=True) if i != j] == [
                    ("adopted.", "rejected.")
                ]
            assert Counter(a) == Counter(r) and a != r
    assert len(cases) == 352 and len(seen) == 352
    return cases


def check_tokenizer(doc, family, folder):
    from tokenizers import Tokenizer

    t = Tokenizer.from_file(str(folder / "tokenizer.json"))

    def enc(text):
        return t.encode(text, add_special_tokens=False).ids

    table = answers(doc)
    lengths, interventions = Counter(), Counter()
    for (k, q), (p, choices, _) in table.items():
        prefix = enc(p)
        for ch in choices:
            seq = enc(p + ch)
            assert seq[: len(prefix)] == prefix
            lengths[(ch, len(seq) - len(prefix))] += 1
        if q[0] != "p" and q[1] == "2":
            u, s = int(q[0]), q[2]
            for col in (f"{u}0{s}", f"{1-u}1{s}"):
                other = enc(table[k, col][0])
                if len(prefix) == len(other):
                    interventions[sum(x != y for x, y in zip(prefix, other, strict=True))] += 1
                else:
                    interventions["length"] += 1
    print(family, lengths, interventions)
    return lengths, interventions


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path, nargs="?", default=HERE)
    cli.add_argument("--tokenizer", type=Path)
    args = cli.parse_args()
    print("核对的题目数", len(answers(args.folder)))
    if args.tokenizer:
        check_tokenizer(args.folder, args.tokenizer.parent.name, args.tokenizer.parent)
