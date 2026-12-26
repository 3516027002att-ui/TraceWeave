"""核对改写、可入围上界与同篇共现。仅读已存结果，无前向和句法运行。"""

from collections import Counter, defaultdict
from pathlib import Path
from hashlib import sha256
from itertools import product
import gzip
import json
import argparse

ROOT = Path(__file__).resolve().parent
N = ROOT.parent / "接收结果"


def read(f):
    return json.loads(
        gzip.decompress(f.read_bytes()) if f.suffix == ".gz" else f.read_bytes()
    )


def cases():
    origin = "\n".join(read(N / "首轮/text.json")["text"])
    old = origin[
        origin.index("weights are estimated for each") : origin.index(
            " (Robins et al. 2000"
        )
    ]
    left, right = origin.split(old)
    cases = read(ROOT / "造版/cases.json")
    answers = read(ROOT / "造版/key.json")
    assert len(cases) == 28 and list(cases) == sorted(answers)
    grid = set()
    for h, doc in cases.items():
        txt = "\n".join(doc["text"])
        assert sha256(txt.encode()).hexdigest() == h
        assert txt.startswith(left) and txt.endswith(right)
        middle = txt[len(left) : -len(right)]
        f, edges = answers[h]["form"], answers[h]["edges"]
        assert {e["kind"] for e in edges} == {"ordinary", "stabilized"}
        assert {e["use"] for e in edges} == {"fit", "assess"}
        assert [e["status"] for e in edges] == [
            {5: "deny", 6: "possible"}.get(f, "assert"),
            "assert",
        ]
        for e in edges:
            for field in ["source", "receiver"]:
                i, j = e[field]
                assert len(left) <= i < j <= len(txt) - len(right)
                assert middle.count(txt[i:j]) == 1
            assert txt[slice(*e["source"])] == e["kind"] + " weights"
            assert (
                txt[slice(*e["receiver"])]
                == {
                    "fit": "fit a marginal structural model (MSM) for the outcome as a function of the treatment history",
                    "assess": "assess balance at each time point",
                }[e["use"]]
            )
        first, second = edges
        assert first["source"] < second["source"]
        assert (first["receiver"] > second["receiver"]) == (f == 3)
        assert ("not used" in middle) == (f == 5)
        assert ("might be" in middle) == (f == 6)
        if f in (3, 4):
            assert (middle.index("latter") < middle.index("former")) == (f == 3)
        grid.add((f, first["kind"], first["use"]))
        yield h, txt, f, edges
    assert grid == set(product(range(7), ["ordinary", "stabilized"], ["fit", "assess"]))


def every_output(entry):
    groups = entry["groups"]
    lookup = {(g["late"], g["early"]): i for i, g in enumerate(groups)}
    assert len(lookup) == len(groups)
    fixed, opts = [], {}
    for row in entry["rows"]:
        k, pool = row["row"], row["pool"]
        if not pool:
            continue
        fixed.append(lookup[k, pool[0]])
        if row["swap"]:
            opts[k] = [lookup[k, j] for j in row["readable"]]
        elif len(pool) > 1:
            fixed.append(lookup[k, pool[1]])
    # 先以每行最弱的对手独立求可行编号，再穷举可能影响前三的各行。
    weakest = {i: max(r) for i, r in opts.items()}
    cut = sorted(fixed + list(weakest.values()))[2]
    rows = [i for i, r in opts.items() if min(r) <= cut]
    assert rows == entry["active"]
    constant = fixed + [z for i, z in weakest.items() if i not in rows]
    options = [sorted({min(k, cut + 1) for k in opts[i]}) for i in rows]
    lists = {tuple(sorted(constant + list(k))[:3]) for k in product(*options)}
    assert sorted({v for line in lists for v in line}) == entry["possible"]
    assert tuple(entry["methods"]["text"]["first3"]) in lists
    return lists


def matches(entry, edges, directed):
    def fields(a):
        return [
            s["c"]
            for key in (
                "subject",
                "object",
                "output",
                "pointer",
                "scope",
                "group",
                "metric",
                "link",
                "when",
                "direction",
                "neg",
            )
            for s in a["role"][key]
            if isinstance(s, dict) and "c" in s
        ]

    act = entry["actions"]
    sets = []
    for edge in edges:
        s = (edge["source"][1] - 7, edge["source"][1])
        v = edge["receiver"][0]
        r = [v, v + len(edge["use"])]
        src = {
            a["id"] for a in act if any(i <= s[0] and j >= s[1] for i, j in fields(a))
        }
        dst = {a["id"] for a in act if a["predicate"]["c"] == r}
        found = set()
        for n, g in enumerate(entry["groups"]):
            pairs = (
                [(g["source"], g["use"])]
                if directed
                else [(g["early"], g["late"]), (g["late"], g["early"])]
            )
            if any(i in src and j in dst for i, j in pairs):
                found.add(n)
        sets.append(found)
    return sets


def gather():
    values = defaultdict(Counter)
    old = ROOT / "旧法"
    summary = read(old / "summary.json")
    assert (
        summary["completed"] == 28
        and not summary["failed"]
        and not summary["unprocessed"]
    )
    by = {s["key"]: s for s in summary["cases"]}
    records = {}
    for h, txt, form, edges in cases():
        cache = read(old / "out" / (h + ".json.gz"))
        a = cache["entry"]
        assert (
            not a["overflow"]
            and by[h]["pairs"] == len(a["groups"])
            and by[h]["actions"] == len(a["actions"])
        )
        assert len(cache["request"]["ids"]) <= 1536
        assert len(a["active"]) == by[h]["rows"]
        outputs = every_output(a)
        record = {"form": form, "n_lists": len(outputs), "old": {}}
        for direct in [False, True]:
            one, two = matches(a, edges, direct)
            prefix = "方向" if direct else "地址"
            record[prefix] = [sorted(one), sorted(two)]
            for method, options in {
                "整池": [range(len(a["groups"]))],
                "可调": outputs,
                **{k: [v["first3"]] for k, v in a["methods"].items()},
            }.items():
                name = prefix + method
                cover = [
                    {
                        (i, j)
                        for i in one.intersection(opt)
                        for j in two.intersection(opt)
                        if i != j
                    }
                    for opt in options
                ]
                n = sum(any(k.intersection(opt) for opt in options) for k in [one, two])
                both = int(any(cover))
                record["old"][name] = [n, both]
                values[name].update(
                    {
                        "可各自命中": n,
                        "可同时交齐": both,
                        "同篇最多命中": 2 if both else int(n != 0),
                    }
                )
        records[h] = record
    assert set(records) == set(by)
    return dict(summary=dict(values), cases=records)


if __name__ == "__main__":
    assert __debug__
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path)
    cli.add_argument("--check", type=Path)
    args = cli.parse_args()
    obj = gather()
    for key, v in obj["summary"].items():
        print(key, dict(v))
    if args.out:
        with args.out.open("x", encoding="utf8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=1)
    if args.check:
        assert obj == read(args.check)
