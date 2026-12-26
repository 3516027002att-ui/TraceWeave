"""保留自然换邻居的原件地址，独立比较能否共用标记、是否固定方向。"""

from itertools import product
from collections import Counter
from pathlib import Path
import json, argparse

HERE = Path(__file__).resolve().parent


def load(path):
    return json.loads((HERE / path).read_bytes())


def branches(rows, terms, compatible, exclusive):
    found = []
    for choice in product((0, 1), repeat=len(rows) * 2):
        if compatible and any(
            a != b for a, b in zip(choice[::2], choice[1::2], strict=True)
        ):
            continue
        taken = [p[d] for p, d in zip(rows, choice[::2], strict=True)]
        other = [p[d + 2] for p, d in zip(rows, choice[1::2], strict=True)]
        if exclusive and any(v > 1 for v in Counter(taken + other).values()):
            continue
        if any(terms[a] != terms[b] for a, b in zip(taken, other, strict=True)):
            continue
        found.append(dict(target=taken, source=other, values=[terms[x] for x in taken]))
    return found


def count(profiles):
    n = len(profiles)
    if not n:
        return dict(n=0)
    m = len(profiles[0]["target"])
    return dict(
        n=n,
        **{
            key: [sorted({r[key][i] for r in profiles}) for i in range(m)]
            for key in ["target", "source", "values"]
        },
    )


def reverse_pairs(rows):
    for a in rows:
        for b in rows:
            if a[1] == b[0] and b[3] == a[2]:
                yield a, b


def verify():
    gaps = load("换位核对.json")
    data = load("核对.json")
    terms = {k: v[3] for k, v in data["sources"].items()}
    terms.update({k: v["term"] for k, v in data["res"]["a"]["LR"]["rows"].items()})
    rows = [
        (z["t"]["prev"], z["t"]["next"], z["s"]["prev"], z["s"]["next"])
        for z in gaps["reuse"]["a"]["pairs"]
    ]
    [focus] = list(reverse_pairs(rows))
    assert focus == (("t214", "t118", "a562", "a140"), ("t118", "t40", "a344", "a562"))
    c = {}
    for fixed, exclusive in product((False, True), repeat=2):
        a = branches(focus, terms, fixed, exclusive)
        c[f"fixed_{fixed}_exclusive_{exclusive}"] = dict(stats=count(a), witness=a)
        assert len(a) == (4 if not (fixed or exclusive) else 1)
    relaxed = {}
    for both in [False, True]:
        # 标签掩掉。每件事两版用同一等级，但任何一枚都可能是高或中。
        use = list(dict.fromkeys(y for x in focus for y in x))
        alt = {}
        for v in product(("high confidence", "medium confidence"), repeat=len(use)):
            lab = dict(zip(use, v))
            f = branches(focus, lab, False, both)
            if f:
                alt[v] = f
        cuts = {}
        for name in use:
            known = [
                z
                for z in alt
                if all(
                    y == name or altv == terms[y]
                    for y, altv in zip(use, z, strict=True)
                )
            ]
            cuts[name] = sorted({z[use.index(name)] for z in known})
        relaxed[str(both)] = dict(viable_labelings=len(alt), each_hidden=cuts)
    print(focus, [x["stats"]["n"] for x in c.values()], relaxed)
    return dict(
        items=focus, labels={n: terms[n] for n in use}, assignments=c, masked=relaxed
    )


if __name__ == "__main__":
    assert __debug__
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path)
    p.add_argument("--check", type=Path)
    a = p.parse_args()
    obj = json.loads(json.dumps(verify()))
    if a.out:
        with a.out.open("x", encoding="utf8", newline="\n") as f:
            json.dump(obj, f, indent=1)
    if a.check:
        assert load(a.check) == obj
