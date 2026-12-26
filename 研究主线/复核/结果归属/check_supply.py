"""独立按原文的区间还原注入，不调用执行者的 fix.py。"""

import argparse
import json
from collections import Counter
from check_stages import join, intermediate
from check_owners import targets, cases, outputs, score, ROOT, read, validate


def run():
    intermediate()
    answers = read(ROOT / "来源对.json")
    with (ROOT / "补来源/fixed.jsonl").open(encoding="utf8") as f:
        z = list(map(json.loads, f))
    original = outputs(ROOT / "执行/edges.jsonl")
    raw = join.origins
    counts = [Counter() for _ in range(3)]
    failures = []
    assert len(z) == 28
    for (k, *modes), (name, text, form, edges) in zip(z, cases(), strict=True):
        assert name == k and modes[0] == original[k] and len(modes) == 3
        t = targets(text, form, edges)
        assert answers[k] == [[e["producer"], e["source"]] for e in t]
        parts = read(ROOT / "旧法/out" / (k + ".json.gz"))["entry"]["parts"]
        for mode, out in enumerate(modes):
            validate(text, out)

            def modify(w):
                old = raw(w)
                heads = {(s["a"], s["b"]): j for j, s in enumerate(w)}
                add = []
                for e in t:
                    v = heads.get(tuple(e["producer"]))
                    if v is None:
                        continue
                    j = next(i for i, x in enumerate(w) if x["a"] == e["source"][0])
                    assert (
                        w[j + 1]["b"] == e["source"][1] and w[j + 1]["t"] == "weights"
                    )
                    add.append((v, j, j + 2))
                if not add or mode == 0:
                    return old
                assert len(add) == 2
                if mode == 2:
                    old = [x for x in old if x[0] not in {y[0] for y in add}]
                return sorted(set(old + add), key=lambda x: (x[1], x[0], x[2]))

            join.origins = modify
            try:
                assert out == join.extract(text.split("\n"), parts)
            finally:
                join.origins = raw
            report = score(t, out[:3])["stats"]
            counts[mode].update(report)
            if report["full"] != 2:
                failures.append([mode, k, form, report["full"]])
    for mode, r in enumerate(counts):
        print(mode, dict(r))
    return dict(counts=counts, miss=failures)


if __name__ == "__main__":
    assert __debug__
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=type(ROOT))
    p.add_argument("--check", type=type(ROOT))
    args = p.parse_args()
    obj = run()
    if args.out:
        with args.out.open("x", encoding="utf8") as f:
            json.dump(obj, f, indent=1)
    if args.check:
        assert obj == read(args.check)
