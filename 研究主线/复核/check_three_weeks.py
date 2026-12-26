"""核对三周二元表的界，另造保留任意两周完整日程的两组记录。

python -B -X utf8 check_three_weeks.py fine.pdf [--show 5] [--tokenizer tokenizer.json]
只读材料。未复原有折算的第 11 周。0..31 为五天的二进制掩码。
"""

import argparse
from collections import Counter
from itertools import combinations, product
import json
from pathlib import Path

from check_fine_anova import table

HERE = Path(__file__).resolve().parent / "三周身份"
# 研究周次用 1..20。11 只有四天，已经折算。
WEEKS = tuple(w for w in range(1, 21) if w != 11)
TRIPLE = (5, 7, 20)
PAIRS = ((5, 8), (7, 9), (20, 19))
SELECTED = tuple(w for pair in PAIRS for w in pair)
BITS = list(product((0, 1), repeat=3))


def verify_solver(row, item):
    key, n, *totals = row
    i, gap, left, right = item
    assert key == i and len(left) == len(right) == 8
    assert left[3] == 0 and right[3] == gap
    for t in (left, right):
        assert all(type(x) is int and x >= 0 for x in t) and sum(t) == n
        for j, v in enumerate(totals):
            active = sum(m * b[j] for m, b in zip(t, BITS, strict=True))
            assert active <= v <= 5 * active
    for j in range(3):
        # 丢掉一位，保留且仅保留其余两位。
        a, b = Counter(), Counter()
        for lval, rval, bits in zip(left, right, BITS, strict=True):
            label = bits[:j] + bits[j + 1 :]
            a[label] += lval
            b[label] += rval
        assert a == b
    assert [y - x for x, y in zip(left, right, strict=True)] == [
        gap * (-1) ** sum(bits) for bits in BITS
    ]
    assert gap == min(n // 4, *(v // 2 for v in totals))
    return gap


def one_record(n, totals, d, high):
    """每四位组成一组。前两位决定第5、7周，第三位切换最后两周。"""
    rows = [{w: 0 for w in WEEKS} for _ in range(n)]
    for block in range(d):
        for r, (x, y) in enumerate(product((0, 1), repeat=2)):
            z = x ^ y ^ (block >= high)
            for flag, (week, balance) in zip((x, y, z), PAIRS, strict=True):
                rows[4 * block + r][week if flag else balance] = 1
    free = n - 4 * d
    # 额外事件在剩余行中逐行塞入。让第7和20周的重叠落在第5周也迟到的人之中。
    ka, kb, kc = ((totals[w - 1] - 2 * d + 4) // 5 for w in TRIPLE)
    shared = max(0, kb + kc - free)
    assert 0 <= shared <= min(ka, kb, kc)
    for w in WEEKS:
        missing = totals[w - 1] - sum(t[w].bit_count() for t in rows)
        if w not in SELECTED:
            # 额外周在每个整组内四人作完全相同的安排。
            for b in range(d):
                if missing <= 5 * free:
                    break
                for k in range(4):
                    rows[4 * b + k][w] = 1
                missing -= 4
        assert 0 <= missing <= 5 * free
        ids = list(range(free))
        if w == 20:
            ids = ids[:shared] + ids[kb:] + ids[shared:kb]
        for k in ids:
            count = min(5, missing)
            rows[4 * d + k][w] = (1 << count) - 1
            missing -= count
        assert not missing
    return rows


def profile(rows, weeks):
    return Counter(tuple(r[j] for j in weeks) for r in rows)


def count(rows):
    return sum(not r[5] and bool(r[7]) and bool(r[20]) for r in rows)


def verify(n, totals, d, show):
    low, high = (one_record(n, totals, d, h) for h in (0, d))
    for rows in (low, high):
        assert len(rows) == n
        for w in WEEKS:
            assert all(0 <= r[w] < 32 for r in rows)
            assert sum(r[w].bit_count() for r in rows) == totals[w - 1]
    for a, b in zip(low, high, strict=True):
        assert all(a[w] == b[w] for w in WEEKS if w <= 18)
        assert sorted((a[19], a[20])) == sorted((b[19], b[20]))
        for start, end in ((1, 4), (5, 16), (17, 20)):
            assert (
                sum(
                    a[w].bit_count() - b[w].bit_count()
                    for w in WEEKS
                    if start <= w <= end
                )
                == 0
            )
    for pair in combinations(WEEKS, 2):
        assert profile(low, pair) == profile(high, pair)
    # 还可以一次交付 17 周，只要留掉一个整对。
    for pair in PAIRS:
        keep = [w for w in WEEKS if w not in pair]
        assert profile(low, keep) == profile(high, keep)
        for h in range(1, d):
            partial = one_record(n, totals, d, h)
            assert count(partial) == h and profile(low, keep) == profile(partial, keep)
    for t in product(*PAIRS):
        assert profile(low, t) != profile(high, t)
    assert count(low) == 0 and count(high) == d
    assert sum(a != b for a, b in zip(low, high, strict=True)) == 4 * d
    if show:
        for i, (a, b) in enumerate(zip(low, high, strict=True), 1):
            print(i, *(tuple(f"{r[w]:05b}" for w in SELECTED) for r in (a, b)))
    return count(low), count(high)


def tokenize(pages, path):
    from check_hu import checked
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(checked(path, 2)))
    for page, phrase, expected in [
        (5, "each occurrence of a delay is a separate item", (472, 481)),
        (5, "the names of parents", (142, 146)),
        (14, "4 weeks is not sufficient", (353, 358)),
        (14, "2 or 3 weeks had been enough to double", (372, 382)),
        (14, "the learning rate of the parents", (399, 405)),
        (14, "too fast to justify so much in- ertia", (406, 416)),
    ]:
        text = pages[page - 1]
        assert text.count(phrase) == 1
        lo = text.index(phrase)
        hi = lo + len(phrase)
        enc = tok.encode(text, add_special_tokens=False)
        ids = [i for i, (a, b) in enumerate(enc.offsets) if a < hi and lo < b]
        assert (min(ids), max(ids) + 1) == expected
        print(page, (lo, hi), (min(ids), max(ids) + 1), phrase)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("pdf", type=Path)
    cli.add_argument("--show", type=int, choices=range(1, 7))
    cli.add_argument("--tokenizer", type=Path)
    args = cli.parse_args()
    pages, sizes, weekly = table(args.pdf)
    dat = json.loads((HERE / "data.json").read_bytes())
    res = json.loads((HERE / "result.json").read_bytes())
    assert len(dat) == len(res) == 6
    gaps = []
    for i, (data, item) in enumerate(zip(dat, res, strict=True)):
        assert data == [i + 1, sizes[i], *(weekly[i][w - 1] for w in TRIPLE)]
        d = verify_solver(data, item)
        gaps.append(d)
        ans = verify(sizes[i], weekly[i], d, args.show == i + 1)
        print(data, ans)
    assert gaps == [4, 1, 1, 3, 7, 2] and sum(gaps) == 18
    choices = list(product(*(range(d + 1) for d in gaps)))
    assert len(choices) == 1920 and set(map(sum, choices)) == set(range(19))
    print("园内两周交叉", 6 * len(list(combinations(WEEKS, 2))), "差额", sum(gaps))
    if args.tokenizer:
        tokenize(pages, args.tokenizer)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("保留断言")
    main()
