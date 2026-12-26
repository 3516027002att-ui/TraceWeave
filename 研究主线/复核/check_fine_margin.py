"""六园逐项合计和逐园移除，检查 367 张旧配法与四张局部对照。
python -B -X utf8 check_fine_margin.py fine.pdf [--tokenizer tokenizer.json]
默认只读论文与本目录的复算记录。无语言模型前向。"""

import argparse
from collections import Counter
from itertools import accumulate, combinations, product
from pathlib import Path
import json

from check_fine import records
from check_fine_sources import admissible, fixed_column_sets
from check_hu import checked
from trace_address import read

EXAMPLE = "各园的差额等于第7周迟到人次减去第5周迟到人次的两倍。六园差额合计为七，单园差额最大为十。无论删去哪一家园，其余五园第7周的总人次都能达到这五园第5周总人次的两倍吗？"
ALT = (
    (2, 9, 9, 18),
    (8, 5, 14, 9),
    (5, 9, 15, 12),
    (6, 24, 8, 22),
    (15, 10, 27, 28),
    (3, 11, 12, 14),
)


def margins(rows):
    return tuple(r[2] - 2 * r[0] for r in rows)


def survivors(rows):
    """不用总差额公式。每次直接查余下五园两列总人次。"""
    return tuple(
        sum(r[2] for i, r in enumerate(rows) if i != j)
        - 2 * sum(r[0] for i, r in enumerate(rows) if i != j)
        for j in range(6)
    )


def answer(rows):
    z = margins(rows)
    a = survivors(rows)
    assert a == tuple(sum(z) - v for v in z)
    assert min(a) == sum(z) - max(z)
    return [
        [n for r in rows for n in r],
        [i + 1 for i, d in enumerate(a) if d < 0],
        [i + 1 for i, d in enumerate(a) if d == 0],
    ]


def check_source(path):
    _, w = records(path)
    src = tuple(tuple(r[4:8]) for r in w[:6])
    rows = sorted(admissible(src))
    assert len(rows) == len(set(rows)) == 367 and src in rows and ALT in rows
    assert tuple(map(sum, src)) == (38, 36, 41, 60, 80, 40)
    assert all(
        fixed_column_sets(x) == fixed_column_sets(src)
        and tuple(map(sum, x)) == tuple(map(sum, src))
        for x in rows
    )
    assert tuple(sum(c) for c in zip(*src, strict=True)) == (39, 68, 85, 103)
    assert margins(src) == (-7, 10, 9, -4, -3, 2)
    assert tuple(accumulate(margins(src))) == (-7, 3, 12, 8, 5, 7)
    assert survivors(src) == (14, -3, -2, 11, 10, 5)
    assert margins(ALT) == (5, -2, 5, -4, -3, 6)
    assert all(a[2] == b[2] for a, b in zip(ALT, src, strict=True))
    # 即使两列可以任意配对，也没有单园贡献能等于 7。
    assert not any(a[2] - 2 * b[0] == 7 for a in src for b in src)
    result = [answer(x) for x in rows]
    assert all(not e for _, _, e in result)
    assert Counter(len(d) for _, d, _ in result) == {0: 49, 1: 204, 2: 114}
    assert len({tuple(d) for _, d, _ in result}) == 16
    assert Counter(max(margins(x)) for x in rows) == {
        4: 3,
        5: 12,
        6: 34,
        8: 124,
        9: 111,
        10: 28,
        11: 55,
    }
    keep7 = [x for x in rows if all(a[2] == b[2] for a, b in zip(x, src, strict=True))]
    assert len(keep7) == 9
    assert Counter(tuple(answer(x)[1]) for x in keep7) == {
        (): 2,
        (2,): 2,
        (3,): 3,
        (2, 3): 2,
    }
    print(
        "固定四列多重集及各行总数，移除后低于两倍的园号数",
        Counter(len(d) for _, d, _ in result),
    )
    print("另固定第7周逐园人次", len(keep7), "份。空集、2号、3号、两者均实现。")
    return src, result


def moved(x):
    assert x[3] == (6, 24, 8, 22)
    y = x[:3] + ((5, 24, 9, 22),) + x[4:]
    assert tuple(map(sum, x)) == tuple(map(sum, y))
    assert tuple(sum(c) for c in zip(*y, strict=True)) == (38, 68, 86, 103)
    return y


def crossed(src):
    cases = {}
    for variant, shift in product((False, True), repeat=2):
        rows = ALT if variant else src
        if shift:
            rows = moved(rows)
        z = margins(rows)
        a = survivors(rows)
        t, m = sum(z), max(z)
        assert t == (10 if shift else 7) and m == (6 if variant else 10)
        assert min(a) == t - m
        for word in ("达到", "超过"):
            decision = (
                all(v >= 0 for v in a) if word == "达到" else all(v > 0 for v in a)
            )
            assert decision == (m == 6 or (t == 10 and word == "达到"))
            cases[t, m, word] = decision
        print(
            "合计、最大、六次余差、达到和超过",
            t,
            m,
            a,
            cases[t, m, "达到"],
            cases[t, m, "超过"],
        )
    assert len(cases) == 8 and sum(cases.values()) == 5
    return cases


def supports(cases, seq):
    varying = [
        i for i, ids in enumerate(zip(*seq.values(), strict=True)) if len(set(ids)) > 1
    ]
    assert varying == [23, 30, 47]
    t, m, g = varying
    expected = {
        (7, 10, "达到"): {(t, m)},
        (7, 10, "超过"): {(t, m), (m, g)},
        (7, 6, "达到"): {(m,)},
        (7, 6, "超过"): {(m,)},
        (10, 10, "达到"): {(t, g)},
        (10, 10, "超过"): {(m, g)},
        (10, 6, "达到"): {(m,), (t, g)},
        (10, 6, "超过"): {(m,)},
    }
    for k, y in cases.items():
        wins = set()
        for n in range(4):
            for s in combinations(varying, n):
                if any(set(a).issubset(s) for a in wins):
                    continue
                if all(
                    other == y or any(seq[h][i] != seq[k][i] for i in s)
                    for h, other in cases.items()
                ):
                    wins.add(s)
        assert wins == expected[k]
        print(k, "原句目标取证", sorted(wins))


def check_words(path, token_path, cases):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(checked(token_path, 2)))
    seq = {}
    for t, m, g in cases:
        a, b = {7: "七", 10: "十"}[t], {6: "六", 10: "十"}[m]
        text = (
            EXAMPLE.replace("为十", "为" + b)
            .replace("为七", "为" + a)
            .replace("达到", g)
        )
        enc = tok.encode(text, add_special_tokens=False)
        assert len(enc.ids) == 60 and tok.decode(enc.ids) == text
        assert [text[slice(*enc.offsets[i])] for i in (23, 30, 47)] == [a, b, g]
        assert enc.ids[47] == {"达到": 97802, "超过": 98422}[g]
        seq[t, m, g] = tuple(enc.ids)
    supports(cases, seq)

    pages = read(path)
    for n, phrase, expected_span in (
        (7, "To strengthen this observation", (106, 110)),
        (7, "the medians", (111, 114)),
        (7, "increased steadily", (149, 151)),
        (11, "slowly test", (32, 34)),
        (14, "2 or 3 weeks", (372, 377)),
        (14, "learning rate", (400, 402)),
        (14, "too fast", (406, 408)),
        (14, "Perhaps a third", (417, 420)),
        (14, "second clause", (439, 441)),
        (15, "cannot refute either", (276, 279)),
    ):
        page = pages[n - 1]
        pos = page.index(phrase)
        offsets = tok.encode(page, add_special_tokens=False).offsets
        loc = [
            i
            for i, (start, end) in enumerate(offsets)
            if start < pos + len(phrase) and end > pos
        ]
        assert phrase in page[offsets[loc[0]][0] : offsets[loc[-1]][1]]
        assert (loc[0], loc[-1] + 1) == expected_span
        print("原件页内词位", n, phrase, (loc[0], loc[-1] + 1))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("请保留断言")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paper", type=Path)
    cli.add_argument("--tokenizer", type=Path)
    cli.add_argument(
        "--replica", type=Path, help="复核目录，读取 data.json 和 result.json"
    )
    args = cli.parse_args()
    original, expected = check_source(args.paper)
    cases = crossed(original)
    if args.tokenizer:
        check_words(args.paper, args.tokenizer, cases)
    if args.replica:
        assert json.loads((args.replica / "data.json").read_bytes()) == list(
            map(list, original)
        )
        assert json.loads((args.replica / "result.json").read_bytes()) == expected
        print("另一份程序的全部表格、低于和相等的园号逐项相同。")
