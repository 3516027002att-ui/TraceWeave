"""重建 42 项封存输入、59 项检查材料并查漏项是在产出、接收还是名额。"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
import sys
from check_owners import targets, cases, outputs, score, ROOT, N, read, covers

sys.path.insert(0, str(ROOT / "产物"))
import join


def intermediate():
    old = read(ROOT / "运行前.json")
    stamp = read(ROOT / "原始输出登记.json")
    assert len(old["input"]) == 42 and len(old["check"]) == 59
    for f, x in stamp["files"].items():
        assert hashlib.sha256((ROOT / f).read_bytes()).hexdigest() == x
    for name, digest in old["check"].items():
        raw = (ROOT / name).read_bytes() if name != "运行前.json" else b""
        assert hashlib.sha256(raw).hexdigest() == digest, name

    def src(key):
        if key in {"text.json", "local.json.gz"}:
            return (N / "首轮" / key).read_bytes()
        if key == "cases.json":
            return (ROOT / "造版" / key).read_bytes()
        if key.startswith("out/"):
            return (ROOT / "旧法" / key).read_bytes()
        if key == "origin.py":
            return (ROOT / "产物" / key).read_bytes()
        if key[:2] in ("a/", "b/", "c/", "d/"):
            folder = ROOT.parent / "未见方法" / key[0]
            if key.endswith("/text.json"):
                return (folder / "text.json").read_bytes()
            assert key.endswith("/parts.json")
            return json.dumps(
                read(folder / "local.json.gz")["parts"], ensure_ascii=False
            ).encode()
        return (ROOT / key).read_bytes()

    for f, x in old["input"].items():
        assert hashlib.sha256(src(f)).hexdigest() == x, f
    print("已核 42 个输入、59 个运行前条目和后存 4 个摘要")
    return old


def inspect():
    intermediate()
    frozen = outputs(ROOT / "执行/edges.jsonl")
    raw = join.origins
    addresses = []

    def capture(w):
        rows = raw(w)
        for p, i, j in rows:
            addresses.append(([w[p]["a"], w[p]["b"]], [w[i]["a"], w[j - 1]["b"]]))
        return rows

    join.origins = capture
    result = {}
    totals = Counter()
    for k, text, form, refs in cases():
        addresses.clear()
        parse = read(ROOT / "旧法/out" / (k + ".json.gz"))["entry"]["parts"]
        calc = join.extract(text.split("\n"), parse)
        assert calc == frozen[k]
        t = targets(text, form, refs)
        scored = score(t, calc[:3])["by_target"]
        for j, r in enumerate(t):
            src = r["source"]
            pair = r["producer"], src
            word = [src[1] - 7, src[1]]
            exact = pair in addresses
            hit = any(p == pair[0] and covers(x, word) for p, x in addresses)
            downstream = [row for row in calc if row["receiver"] == r["receiver"]]
            ok, wrong, partial, _ = scored[j]
            label = (
                "correct"
                if ok and not wrong
                else "wrong"
                if wrong
                else "part"
                if partial
                else "missing"
            )
            result[k + str(j)] = dict(
                form=form,
                case=k,
                index=j,
                expected=r,
                label=label,
                origin=exact,
                head=hit,
                local=[[p, x, text[slice(*x)]] for p, x in addresses if p == pair[0]],
                proposed=downstream,
            )
            totals[label] += 1
            totals["origin"] += int(exact)
            totals["head"] += int(hit)
            totals["receiver"] += int(bool(downstream))
            totals["whole_any"] += int(
                any(
                    all(row[name] == val for name, val in r.items())
                    for row in downstream
                )
            )
            if label != "correct":
                totals["need_origin" if not exact else "have_origin"] += 1
                print(
                    k[:5],
                    form,
                    j,
                    text[slice(*src)],
                    text[slice(*r["receiver"])],
                    label,
                    exact,
                    hit,
                    [text[slice(*row["source"])] for row in downstream],
                    [x[-1] for x in result[k + str(j)]["local"]],
                )
    for name in ["base", *"abcd"]:
        base = N / "首轮" if name == "base" else ROOT.parent / "未见方法" / name
        assert (
            join.extract(
                read(base / "text.json")["text"], read(base / "local.json.gz")["parts"]
            )
            == frozen[name]
        )
    print(dict(totals))
    return dict(totals=totals, targets=result)


if __name__ == "__main__":
    assert __debug__
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path)
    p.add_argument("--check", type=Path)
    args = p.parse_args()
    obj = inspect()
    if args.out:
        with args.out.open("x", encoding="utf8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=1)
    if args.check:
        assert read(args.check) == obj
