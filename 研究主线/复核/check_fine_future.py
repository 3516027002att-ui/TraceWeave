"""按给定的新增园个数，核对后续回答与足够的原词位置。只用六园旧表与少量解析见证。"""

import argparse
import json
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
from math import ceil
from pathlib import Path

from check_fine_margin import EXAMPLE, margins, check_source
from check_hu import checked

REPLICA = Path(__file__).resolve().parent / "六园移除"
DIGEST = {
    "data.json": "a2e129494e673e71d642391bd735d43a3dc760961f14af3555d33555b3d6daec",
    "result.json": "5bf436bda29240369289679a0f4c3709bcc37cff07da03974f10a9b018c33246",
    "run.json": "bd0977f11246fac3f6955edfa78759373f735a909e990a6bd11d02f320ff0ba5",
    "task.txt": "bf3296fdd5ff67bfaf01a9dde7d3b4170246e089e8f4c50815a8c7ea6fad75c0",
    "verify.py": "902324de1d5afdd4ab103a441dda02573884ed4f675a5ccb0f64b5fa59186c49",
}
WORDS = ("达到", "超过")
NUM = {4: "四", 5: "五", 6: "六", 8: "八", 9: "九", 10: "十", 11: "十一"}


def direct(rows, strict, more):
    # 不借用最大差额公式，逐园移除后求和。
    seq = tuple(margins(rows)) + tuple(more)
    return all(
        sum(v for j, v in enumerate(seq) if j != i) >= int(strict)
        for i in range(len(seq))
    )


def key(t, m, k):
    """t=总差额减严格比较标志，m 为最大单项差额与 0 的较大者，k 为允许新增的上限。"""
    if k == 0:
        return t >= m
    if k == 1:
        return None if t < 0 else m - t
    return t, max(m, 0, ceil(F(-t, k - 1)))


def certificate(t, a, b, k):
    """同一 t 且 0<=a<b。若可分就给出 k 个整数，最后一个承担余量。"""
    assert k >= 1 and 0 <= a < b
    if t + (k - 1) * (b - 1) < 0:
        return None
    return (b - 1,) * (k - 1) + (b - 1 - t - (k - 1) * (b - 1),)


def verify(printed, result):
    for name, h in DIGEST.items():
        assert sha256((REPLICA / name).read_bytes()).hexdigest() == h
    assert json.loads((REPLICA / "data.json").read_bytes()) == list(map(list, printed))
    assert json.loads((REPLICA / "result.json").read_bytes()) == result
    pos = {}
    for raw, _, _ in result:
        rows = tuple(tuple(raw[n : n + 4]) for n in range(0, 24, 4))
        assert sum(margins(rows)) == 7
        pos.setdefault(max(margins(rows)), rows)
    assert set(pos) == set(NUM)
    pair9 = ((2, 9, 9, 18), (8, 5, 14, 9), (3, 11, 15, 12)) + printed[3:]
    assert [v for x in pair9 for v in x] in [x[0] for x in result]
    assert max(margins(pair9)) == 9
    assert direct(printed, False, (10, -7)) and not direct(pair9, True, (10, -7))
    assert key(7, 10, 1) == key(6, 9, 1) == 3
    # 原来试的 (10,-7) 只分出 13 类。保留此失败，并核到完整上界。
    tests = [(), *((y,) for y in range(-3, 6)), (11, -7)]
    probes = {}
    for m, strict in product(NUM, (0, 1)):
        t = 7 - strict
        checks = tuple(direct(pos[m], strict, y) for y in tests)
        assert checks == tuple(t + sum(y) >= max(m, *y, 0) for y in tests)
        probes[m, strict] = [checks[:1], checks[:-1], checks]
    first = {}
    for (m, strict), outputs in probes.items():
        signature = outputs[1] + (direct(pos[m], strict, (10, -7)),)
        first.setdefault(signature, []).append((m, strict))
    assert len(first) == 13
    assert [v for v in first.values() if len(v) > 1] == [[(10, 1), (11, 0)]]
    print("第一次只加 (10,-7) 还混同了最大为十且超过、最大为十一且达到。")
    for k in (0, 1, 2):
        classes = {v[k] for v in probes.values()}
        assert len(classes) == [2, 9, 14][k]
        for x, z in product(probes, repeat=2):
            same = probes[x][k] == probes[z][k]
            assert same == (key(7 - x[1], x[0], k) == key(7 - z[1], z[0], k))
        for m, strict in probes:
            assert (probes[m, strict][k] != probes[m, 1 - strict][k]) == (k > 0)
            assert any(probes[q, strict][k] != probes[m, strict][k] for q in NUM)
        print("最多新增", k, "家，已分开", len(classes), "类")
    # 迁移一人次，保住第 4 园的四周总数，改变总差额与严格标志。
    alt = printed[:3] + ((6, 24, 7, 23),) + printed[4:]
    assert list(map(sum, alt)) == list(map(sum, printed))
    assert (sum(margins(alt)), max(margins(alt))) == (6, 10)
    assert (sum(margins(printed)) - 1, max(margins(printed))) == (6, 10)
    assert all(direct(alt, False, y) == direct(printed, True, y) for y in tests)
    rep = printed[:3] + ((6, 24, 11, 19),) + printed[4:]
    assert sum(margins(rep)) == max(margins(rep)) == 10
    assert direct(rep, False, ()) and not direct(rep, True, ())
    return pos


def corner():
    # 两张有负总和的短表。上限从 1 到 4 时都分不开，到 5 时才分开。
    for k in range(1, 7):
        a, b, t = 1, 3, -7
        y = certificate(t, a, b, k)
        assert (y is not None) == (k >= 5) == (key(t, a, k) != key(t, b, k))
        if y is not None:
            assert max(0, a, *y) <= t + sum(y) < max(b, *y)
    # 不同 t 时，两项追加可以完全比较。原表至少有两家。
    for t, s, a, b in ((5, 6, 10, 9), (-4, -2, 3, 11), (-7, 0, 0, 0)):
        big = max(a, b, 0, -s)
        y = (big, -s)
        assert t + sum(y) < max(a, *y) and s + sum(y) >= max(b, *y)
    print("已查负总差额的边界例，含连续四次分不开的情形。")


def tokens(token_path):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(checked(token_path, 2)))
    labels = {}
    for m, word in product(NUM, WORDS):
        s = EXAMPLE.replace("最大为十", "最大为" + NUM[m]).replace("达到", word)
        enc = tok.encode(s, add_special_tokens=False)
        assert tok.decode(enc.ids) == s
        labels[m, word] = tuple(enc.ids)
        print(m, word, len(enc.ids), enc.ids[30], enc.ids[47])
    assert len(set(map(len, labels.values()))) == 1
    assert len(set(labels.values())) == 14
    assert [
        j
        for j, ids in enumerate(zip(*labels.values(), strict=True))
        if len(set(ids)) > 1
    ] == [30, 47]
    assert len({s[30] for s in labels.values()}) == 7
    assert len({s[47] for s in labels.values()}) == 2
    altered = EXAMPLE.replace("合计为七", "合计为六")
    ids = tok.encode(altered, add_special_tokens=False).ids
    diff = [
        j
        for j, (a, b) in enumerate(zip(ids, labels[10, "超过"], strict=True))
        if a != b
    ]
    assert diff == [23, 47]


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("保留断言")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paper", type=Path)
    cli.add_argument("--tokenizer", type=Path)
    args = cli.parse_args()
    verify(*check_source(args.paper))
    corner()
    if args.tokenizer:
        tokens(args.tokenizer)
