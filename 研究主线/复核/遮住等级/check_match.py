"""用前缀索引核验所有并列最高分。独立恢复分母，保留未决、错配与同段交换。"""

from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import argparse
import json

from prepare import assemble, HERE, load, sha

METHODS = ["L", "R", "LR"]
KNOWN = {"B.1.3", "B.2.1", "B.3.3"}


def pairwise(ids, side):
    maps = [defaultdict(set), defaultdict(set)]
    for name, (left, right) in side.items():
        for index, words in enumerate((left[::-1], right)):
            for j in range(1, len(words) + 1):
                maps[index][tuple(words[:j])].add(name)
    out = {}
    for name, (left, right) in ids.items():
        val = [Counter(), Counter()]
        for index, words in enumerate((left[::-1], right)):
            for j in range(1, len(words) + 1):
                val[index].update(maps[index].get(tuple(words[:j]), ()))
        out[name] = {}
        for label, vals in zip(METHODS, [*val, val[0] + val[1]], strict=True):
            best = max(vals.values(), default=0)
            tops = sorted(k for k, v in vals.items() if v == best and best >= 5)
            out[name][label] = [best, tops]
    return out


def details(choices, keys):
    out = {}
    for addr, (score, other) in choices.items():
        sect, i, j, real = keys[addr]
        candidates = sorted({keys[s][3] for s in other})
        pred = candidates[0] if len(candidates) == 1 else None
        out[addr] = dict(
            section=sect,
            at=i,
            term=real,
            score=score,
            sources=other,
            options=candidates,
            pred=pred,
        )
    return out


def evaluate(vals):
    stats = Counter()
    pages = set()
    pairs = []
    same = Counter()
    by_name = lambda w: "certainty" if w.endswith("confidence") else "probability"
    for r in vals.values():
        pred = r["pred"]
        stats["total"] += 1
        stats["hit_5"] += int(r["score"] >= 5)
        stats["single_origin"] += int(len(r["sources"]) == 1)
        stats["single_grade"] += int(pred is not None)
        stats["correct"] += int(pred == r["term"])
        stats["high_blind"] += int(r["term"] == "high confidence")
        stats["wrong"] += int(pred is not None and pred != r["term"])
        stats["majority_detected"] += int(
            pred is not None and r["term"] == "high confidence"
        )
        stats["correct_rare"] += int(pred == r["term"] and pred != "high confidence")
        if r["score"] >= 5:
            bucket = "8+" if r["score"] >= 8 else "5-7"
            stats[bucket + "_total"] += 1
            stats[bucket + "_answered"] += int(pred is not None)
            stats[bucket + "_correct"] += int(pred == r["term"])
            pages.add(r["section"])
    stats["hit_paragraphs"] = len(pages)
    stats["wrong_paragraphs"] = len(
        {r["section"] for r in vals.values() if r["pred"] and r["term"] != r["pred"]}
    )
    stats["correct_paragraphs"] = len(
        {r["section"] for r in vals.values() if r["term"] == r["pred"]}
    )
    for (a, u), (b, v) in combinations(vals.items(), 2):
        if u["section"] != v["section"] or by_name(u["term"]) != by_name(v["term"]):
            continue
        if u["term"] == v["term"]:
            same["same"] += 1
            same["same_both_correct"] += int(u["pred"] == v["pred"] == u["term"])
            continue
        one, two = u["pred"], v["pred"]
        given = one is not None and two is not None
        apart = given and one != two
        obs = int(one == u["term"]) + int(two == v["term"])
        swapped = int(one == v["term"]) + int(two == u["term"])
        pairs.append(
            dict(
                section=u["section"],
                first=a,
                second=b,
                both=given,
                different=apart,
                good=obs == 2,
                reverse=swapped == 2,
                delta=obs - swapped,
                overlap=bool(set(u["sources"]) & set(v["sources"])),
            )
        )
    stats.update(same)
    stats["pairs"] = len(pairs)
    stats["pair_paragraphs"] = len({r["section"] for r in pairs})
    for k in ("both", "different", "good", "reverse", "overlap"):
        stats["pairs_" + k] = sum(r[k] for r in pairs)
        stats["paragraphs_" + k] = len({r["section"] for r in pairs if r[k]})
    stats["delta_all"] = sum(r["delta"] for r in pairs)
    stats["delta_both"] = sum(r["delta"] for r in pairs if r["both"])
    assert stats["single_grade"] == stats["correct"] + stats["wrong"]
    return dict(stats=stats, pairs=pairs)


def main(folder):
    for f, h in load(HERE / "配对前.json")["files"].items():
        assert sha(HERE / f) == h
    package, keys, meta = assemble(folder)
    assert meta == load(HERE / "配对输入.json")
    for f, h in load(HERE / "匹配封存.json")["files"].items():
        assert sha(HERE / f) == h
    saved = load(HERE / "执行" / "matched.json")
    assert set(saved) == {"a", "b"}
    answers = {}
    for src in sorted(saved):
        other = pairwise(package["t"], package[src])
        assert other == saved[src]
        answers[src] = {}
        for method in METHODS:
            item = details({k: v[method] for k, v in other.items()}, keys)
            stats = {}
            for group in ["all", "read", "remaining"]:
                these = {
                    k: r
                    for k, r in item.items()
                    if group == "all" or (r["section"] in KNOWN) == (group == "read")
                }
                result = evaluate(these)
                stats[group] = result["stats"]
                if group == "all":
                    pairs = result["pairs"]
            both = Counter()
            for k, v in item.items():
                if not v["sources"]:
                    continue
                for name in ("L", "R"):
                    if other[k][name][0] < 5:
                        both[name + "_short"] += 1
                if max(other[k]["L"][0], other[k]["R"][0]) < 5:
                    both["neither"] += 1
                    both["neither_right"] += int(v["term"] == v["pred"])
            answers[src][method] = dict(
                summary=stats, relative=both, rows=item, pairs=pairs
            )
            x = stats["all"]
            print(
                src,
                method,
                *[
                    x[l]
                    for l in [
                        "hit_5",
                        "single_grade",
                        "correct",
                        "majority_detected",
                        "wrong",
                        "pairs",
                        "pairs_both",
                        "pairs_good",
                        "pairs_reverse",
                        "delta_all",
                        "delta_both",
                    ]
                ],
            )
    return dict(sources={k: r for k, r in keys.items() if k[0] != "t"}, res=answers)


if __name__ == "__main__":
    assert __debug__
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--check", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    obj = main(a.folder)
    if a.out:
        with a.out.open("x", encoding="utf8", newline="\n") as f:
            json.dump(obj, f, ensure_ascii=False, separators=(",", ":"))
    if a.check:
        assert obj == load(a.check)
