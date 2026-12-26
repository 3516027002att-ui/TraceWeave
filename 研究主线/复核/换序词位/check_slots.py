"""独立复核。按已知相等关系合并位置，计算自由分量。禁止大规模逐字改写。"""
import json
from argparse import ArgumentParser
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
REF = (2, 1, 1, 2, 1, 1)
COLS = "AxBCyD"
TARGETS = ["x", "values", "address", "joint"]


def read(f):
    return json.loads(f.read_bytes())


def bits(n, num):
    return [i for i in range(num) if n & (1 << i)]


def binding(right, same):
    at = tuple(i + ((right >> j) & 1) for j, i in enumerate([0, 1, 3, 4]))
    group = list(range(6))
    if same:
        for j, k in [(0, 3), (1, 2)]:
            a, b = group[at[j]], group[at[k]]
            group = [a if v == b else v for v in group]
    return at, group


def check(same, keep):
    possibilities = {}
    for right in range(16):
        at, g = binding(right, same)
        given = {(g[i], REF[i]) for i in bits(keep, 6)}
        fixed = dict(given)
        if len(fixed) != len(given):
            continue
        free = set(g) - set(fixed)
        n = 3 ** len(free)
        xs = {fixed[g[1]]} if g[1] in fixed else {0, 1, 2}
        active = sorted({g[i] for i in at} & free)
        values = set()
        for tup in product(range(3), repeat=len(active)):
            tab = fixed | dict(zip(active, tup, strict=True))
            values.add(tuple(tab[g[i]] for i in at))
        assert len(values) == 3 ** len(active)
        possibilities[right] = (n, xs, values)
    for mask in range(16):
        valid = [v for b, v in possibilities.items() if b & mask == mask]
        yield mask, [
            sum(n for n, x, v in valid),
            len(set.union(*(x for n, x, v in valid))),
            len(set.union(*(v for n, x, v in valid))),
            len(valid),
            sum(len(v) for n, x, v in valid),
        ]


def audit():
    source = read(HERE / "有限枚举" / "answers.json")
    expected = sorted(
        [s, m, k] + row
        for s, k in product(range(2), range(64))
        for m, row in check(s, k)
    )
    assert len(source) == 2048 and source == expected
    out = {}
    for same, mask in product(range(2), range(16)):
        counts = [z[3:] for z in expected if z[:2] == [same, mask]]
        assert len(counts) == 64
        minimal = {}
        for j, goal in enumerate(TARGETS, 1):
            ok = {i for i, row in enumerate(counts) if row[j] == 1}
            assert all((i | t) in ok for i in ok for t in range(64))
            minimal[goal] = [
                "".join(COLS[v] for v in bits(m, 6))
                for m in sorted(ok)
                if all((m ^ (1 << i)) not in ok for i in bits(m, 6))
            ]
        assert all((d[2] == d[3] == 1) == (d[4] == 1) for d in counts)
        item = {
            "right": bits(mask, 4),
            "all_words": counts[63],
            "outer_only": counts[63 - 2 - 16],
            "minimal": minimal,
        }
        out[f"{same}.{mask}"] = item
        if mask in (0, 1, 2, 8, 10, 15):
            print(same, mask, item)
    return out


if __name__ == "__main__":
    assert __debug__
    ap = ArgumentParser()
    ap.add_argument("--out", type=Path)
    ap.add_argument("--check", type=Path)
    a = ap.parse_args()
    o = audit()
    if a.out:
        with a.out.open("x", encoding="utf8", newline="\n") as f:
            json.dump(o, f, indent=1)
    if a.check:
        assert read(a.check) == o
