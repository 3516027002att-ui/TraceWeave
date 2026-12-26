"""表 3 的两种补全规则和反例。只读论文集版 PDF。没有改动文件或运行模型。
python -B -X utf8 check_default_paths.py proceedings.pdf [tokenizer.json]
"""

from collections import defaultdict
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path
from sys import argv
from unicodedata import normalize
import fitz
from check_table3 import extract, recover, INPUTS


def read(path):
    rows = extract(path)
    centers, gold = recover(rows)
    groups, raw = [], []
    for g, _, cells in rows:
        groups.append(g)
        fields = {min(centers, key=lambda k: abs(x - centers[k])): s for x, s in cells}
        raw.append({k: fields[k] for k in INPUTS if k in fields})
    assert len(raw) == 18 and set(raw[0]) == set(INPUTS)
    assert all(v != raw[0][k] for row in raw[1:] for k, v in row.items())
    return raw, groups, [p[2] for p in gold], [p[4] for p in gold]


def fill(raw, groups, mode, extra=()):
    """三种替代规定都只当读者对照。previous 逐行递推，key 只用上一行印出的格。"""
    assert mode in ("base", "previous", "group", "key")
    text = [x.copy() for x in raw]
    for i, k in extra:
        assert k not in text[i]
        text[i][k] = raw[0][k]
    cells = [text[0]]

    def first(row):
        key = next(k for k in INPUTS if k in row)
        return key, row[key]

    for i, row in enumerate(text[1:], 1):
        same = groups[i] == groups[i - 1]
        ref = raw[0]
        if mode == "previous" or mode == "group" and same:
            ref = cells[-1]
        if mode == "key" and same and first(row) == first(text[i - 1]):
            ref = ref | text[i - 1]
        cells.append(ref | row)
    return cells


def changed(x, y):
    return {
        (i, k)
        for i, (a, b) in enumerate(zip(x, y, strict=True))
        for k in INPUTS
        if a[k] != b[k]
    }


def intervals(raw, gold, other):
    last = {}
    blocks = defaultdict(list)
    for i, row in enumerate(raw):
        for k in INPUTS:
            if k in row:
                last[k] = i
            elif gold[i][k] != other[i][k]:
                blocks[last[k], k].append(i)
    assert sum(map(len, blocks.values())) == 53 and len(blocks) == 9
    assert all(r == list(range(r[0], r[-1] + 1)) for r in blocks.values())
    print("最近的印出值与其后的分歧区间", dict(blocks))
    ends = []
    for r in sorted(blocks.values(), key=lambda v: v[-1]):
        if not ends or ends[-1] < r[0]:
            ends.append(r[-1])
    assert ends == [9, 17]
    choices = [
        s
        for s in combinations(range(1, 18), 2)
        if all(set(s).intersection(v) for v in blocks.values())
    ]
    assert choices == list(product((7, 8, 9), (16, 17)))
    # 附加一次任意行变更，就能绕过上面的两个检查点。
    flip = [row.copy() for row in gold]
    flip[5]["h"] = other[5]["h"]
    assert changed(gold, flip) == {(5, "h")} and all(gold[i] == flip[i] for i in ends)
    print("区间规则下两行最小核查", choices)


def double(raw, groups, gold):
    assert fill(raw, groups, "key") == gold
    keys = [
        (g, next(iter(d)), next(iter(d.values())))
        for g, d in zip(groups[1:], raw[1:], strict=True)
    ]
    assert len(keys) == len(set(keys))
    # 每个非基线行最左显式列都不同于同列的基线值。只补一格，
    # 若改变最左列，该值必为基线，无法同相邻原行的最左值配为同一列同一数。
    blanks = [(i, k) for i, row in enumerate(raw) for k in INPUTS if k not in row]
    assert len(blanks) == 124
    assert all(fill(raw, groups, "key", (cell,)) == gold for cell in blanks)
    assert fill(raw, groups, "key", blanks) == gold
    # 只查同时改变两个相邻行首、且可能把一个非基线值带入后行的候选。
    possible = []
    for i in range(1, len(raw) - 1):
        j = i + 1
        if groups[i] != groups[j] or not set(raw[i]) - set(raw[j]):
            continue
        for k in INPUTS:
            if k in raw[i] or k in raw[j]:
                break
            add = ((i, k), (j, k))
            bad = changed(fill(raw, groups, "key", add), gold)
            assert bad == {(j, t) for t in set(raw[i]) - set(raw[j])}
            possible.append((i, j, k, sorted(bad)))
    assert len(possible) == 7
    assert possible[0] == (11, 12, "N", [(12, "dk"), (12, "dmodel"), (12, "dv")])
    assert [k for i, j, k, _ in possible if i == 15 and j == 16] == INPUTS[:6]
    print("相邻两行补写相同的基线数", possible)


def minimal(rows):
    return {s for s in rows if not any(q < s for q in rows)}


def joint(raw, groups, gold):
    """只检验相邻两个 B 行的四个原始空格。反例和证据均相对未补写原版。"""
    slots = ((5, "h"), (6, "h"), (5, "dv"), (6, "dv"))
    masks = [frozenset(c) for n in range(5) for c in combinations(slots, n)]

    def width(row):
        return int(row["h"]) * int(row["dv"])

    grid = {}
    for mask in masks:
        assert fill(raw, groups, "base", mask) == gold
        a, b = fill(raw, groups, "previous", mask)[5:7]
        grid[mask] = (width(b), width(a) == width(b))
    assert sum(w != 512 for w, _ in grid.values()) == 6
    assert sum(w != 512 for s, (w, _) in grid.items() if all(i == 6 for i, k in s)) == 2
    print("第 6 行两处可补写时宽度有差 2/4，允许第 5、6 行一起变时 6/16")
    # 单个反例与成组反例的极小原文证据，和每一位可能参加何种共同证据。
    rule = "表注"
    obs = [s | {rule} if r else s for s in masks for r in (0, 1)]
    for index, want in ((0, set(slots)), (1, {slots[1], slots[3]})):
        bad = [
            m | {rule} for m, v in grid.items() if v[index] != grid[frozenset()][index]
        ]
        suf = [s for s in obs if all(s & e for e in bad)]
        evidence = minimal(suf)
        assert evidence == {frozenset([rule]), frozenset(want)}
        assert minimal(bad) == {frozenset([rule, j]) for j in want}
        # 对任意想同时留下的 J，寻找一块可自由变化的范围 U。
        # 释放 U 一律不变，逐一解封 J 中任一位，都能给出一份相反结果。
        good = set(s for s in obs if not any(e <= s for e in bad))
        for keep in obs:
            found = any(
                not keep & u and all(u | {j} not in good for j in keep) for u in good
            )
            assert found == any(keep <= e for e in evidence)


def contrasts(raw, groups, gold, scores):
    def widths(d):
        return int(d["h"]) * int(d["dv"])

    def trial(rule, h, v):
        extra = [(6, k) for k, b in [("h", h), ("dv", v)] if b]
        a = fill(raw, groups, "previous" if rule else "base", extra)
        if not rule:
            assert a == gold
        return a[6]

    grid = {p: trial(*p) for p in product((0, 1), repeat=3)}
    values = {p: widths(g) for p, g in grid.items()}
    assert [values[1, h, v] for h, v in ((0, 0), (1, 0), (0, 1), (1, 1))] == [
        512,
        128,
        2048,
        512,
    ]
    assert set(values[0, h, v] for h, v in product((0, 1), repeat=2)) == {512}
    print("第 6 行，规则、补头数、补值维 -> 拼接宽度", values)
    # 每次最初的观测是原表，固定其余材料。三位均指编辑位，不是三个原生 token。
    assert scores[6] == ("5.01", "25.4")
    dif = {p: frozenset(k for k, b in zip("rhv", p, strict=True) if b) for p in grid}
    for name, measure, expect in [
        ("完整设置", grid, {"r"}),
        ("宽度", values, {"r", "hv"}),
        ("印出的开发集成绩", {p: scores[6] for p in grid}, {""}),
    ]:
        bad = {dif[p] for p, g in measure.items() if g != measure[0, 0, 0]}
        suf = {s for s in dif.values() if all(s & e for e in bad)}
        assert minimal(suf) == {frozenset(s) for s in expect}
        print(
            name,
            "极小改动",
            sorted("".join(sorted(s)) for s in minimal(bad)),
            "极小证据",
            sorted("".join(sorted(s)) for s in minimal(suf)),
        )
    # 在原点取规则与各自补写的有限混合差。
    assert values[1, 1, 0] - values[1, 0, 0] - values[0, 1, 0] + values[0, 0, 0] == -384
    assert values[1, 0, 1] - values[1, 0, 0] - values[0, 0, 1] + values[0, 0, 0] == 1536
    assert all(gold[6][z] == grid[0, 0, 0][z] for z in INPUTS)


def tokens(path, tk_path):
    from tokenizers import Tokenizer

    if (
        sha256(tk_path.read_bytes()).hexdigest()
        != "fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927"
    ):
        raise ValueError("分词器版本不符")
    tk = Tokenizer.from_file(str(tk_path))
    with fitz.open(path) as pdf:
        p, q = [" ".join(normalize("NFKC", pdf[i].get_text()).split()) for i in (7, 8)]

    def enc(s):
        return tk.encode(s, add_special_tokens=False)

    def span(s, phrase):
        assert s.count(phrase) == 1
        a = s.index(phrase)
        b = a + len(phrase)
        indices = [k for k, (u, v) in enumerate(enc(s).offsets) if v > a and u < b]
        return indices[0], indices[-1] + 1

    note = "Unlisted values are identical to those of the base model."
    assert span(q, note) == (11, 23)
    assert span(p, "but no checkpoint averaging") == (884, 888)
    assert span(q, "This suggests") == (534, 536) and span(q, "may be beneficial") == (
        552,
        555,
    )
    orig = enc(q).ids
    mod = enc(q.replace(note, note.replace("base", "previous"))).ids
    at = [j for j, (a, b) in enumerate(zip(orig, mod, strict=True)) if a != b]
    assert at == [20] and (orig[20], mod[20]) == (2255, 3555)
    print("第 9 页，原表注与换词版", len(orig), at, orig[20], mod[20])


if __name__ == "__main__":
    if not __debug__ or len(argv) not in (2, 3):
        raise SystemExit(__doc__)
    path = Path(argv[1])
    raw, groups, gold, scores = read(path)
    assert fill(raw, groups, "base") == gold
    wrong = fill(raw, groups, "previous")
    assert (
        len(changed(wrong, gold)) == 53
        and len(changed(fill(raw, groups, "group"), gold)) == 12
    )
    intervals(raw, gold, wrong)
    double(raw, groups, gold)
    contrasts(raw, groups, gold, scores)
    joint(raw, groups, gold)
    if len(argv) == 3:
        tokens(path, Path(argv[2]))
    print("OK")
