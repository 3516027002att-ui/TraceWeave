"""两处中间的等级能否一起恢复。重用原核验，不触碰原提议结果。"""

from itertools import product
from pathlib import Path
import argparse, json
from check_binding import branches, load

HERE = Path(__file__).resolve().parent


def verify():
    d = load("共同复核.json")
    focus = d["items"]
    hidden = [focus[0][1], focus[0][2]]
    assert hidden == [focus[1][0], focus[1][3]]
    result = {}
    for fixed, exclusive in product((False, True), repeat=2):
        out = {}
        for pair in product(["medium confidence", "high confidence"], repeat=2):
            terms = d["labels"] | dict(zip(hidden, pair, strict=True))
            choices = branches(focus, terms, fixed, exclusive)
            out[" | ".join(pair)] = dict(
                count=len(choices),
                values=sorted({tuple(r["values"]) for r in choices}),
                assignments=choices,
            )
        result[f"fixed_{fixed}_exclusive_{exclusive}"] = out
        print(
            fixed, exclusive, [(key, z["count"], z["values"]) for key, z in out.items()]
        )
        assert [z["count"] > 0 for z in out.values()] == [True, False, False, True]
    return json.loads(json.dumps(dict(hidden=hidden, conditions=result)))


if __name__ == "__main__":
    assert __debug__
    p = argparse.ArgumentParser()
    p.add_argument("--check", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    result = verify()
    if args.out:
        with args.out.open("x", encoding="utf8", newline="\n") as f:
            json.dump(result, f, indent=1)
    if args.check:
        assert result == load(args.check)
