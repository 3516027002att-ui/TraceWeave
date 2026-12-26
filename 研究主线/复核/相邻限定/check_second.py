"""独立索引全部八词段。核对每一处被选及未选位置，从另一目录读回封存后揭开标签。"""

from pathlib import Path
from collections import defaultdict, Counter
from fractions import Fraction
import argparse, json
from prepare_second import HERE, build, sha
from check_match import details, evaluate, pairwise
from check_binding import branches, count, reverse_pairs


def read(p):
    return json.loads(p.read_bytes())


def glist(L):
    return {
        name: {tuple(seq[i - 7 : i + 1]) for i in range(7, len(seq))}
        for name, (end, seq) in L.items()
    }


def invert(sets):
    index = defaultdict(list)
    for name, gs in sets.items():
        for block in gs:
            index[block].append(name)
    return index


def top(c, threshold):
    m = max(c.values(), default=0)
    return m, sorted(n for n, v in c.items() if v == m and m >= threshold)


def compare(target, source):
    q, s = glist(target), glist(source)
    inv = invert(s)
    direct = defaultdict(list)
    for key, (_, seq) in source.items():
        direct[tuple(seq)].append(key)
    rev = defaultdict(dict)
    out = {}
    for name, grams in q.items():
        overlaps = Counter(k for block in grams for k in inv.get(block, []))
        scores = {
            key: Fraction(2 * v, len(grams) + len(s[key]))
            for key, v in overlaps.items()
        }
        for key, d in scores.items():
            rev[key][name] = d
        n, countnames = top(overlaps, 1)
        d, selected = top(scores, Fraction(1, 2))
        out[name] = dict(
            equal=sorted(direct.get(tuple(target[name][1]), [])),
            count=[n, countnames],
            dice=[d.numerator, d.denominator, selected],
            mutual=[],
        )
    for label, row in out.items():
        keys = row["dice"][-1]
        if len(keys) == 1 and top(rev[keys[0]], Fraction(1, 2))[1] == [label]:
            row["mutual"] = keys
    return out


def gap_report(rows, terms, truth):
    stats = Counter()
    c = Counter()
    addresses = []
    for u, v, x, y in rows:
        vals = [terms[k] for k in [u, v, x, y]]
        a, b, w, z = vals
        stats[str(int(a == w)) + str(int(b == z))] += 1
        c[str(len({a, b} & {w, z}))] += 1
        addresses.append([u, v, x, y, truth[u][0], truth[x][0]])
    reversed_adj = []
    for seq in reverse_pairs(rows):
        variants = {}
        for same, distinct in [
            (False, False),
            (False, True),
            (True, False),
            (True, True),
        ]:
            variants[f"fixed_{same}_exclusive_{distinct}"] = count(
                branches(seq, terms, same, distinct)
            )
        reversed_adj.append(dict(sequence=seq, branches=variants))
    return dict(
        frequency=stats,
        common=c,
        n=len(rows),
        targets=len({x[0] for x in rows}),
        pages=len({truth[x[0]][0] for x in rows}),
        addresses=addresses,
        reverse=reversed_adj,
    )


def audit(src):
    for file in ("运行前.json", "首次封存.json"):
        for name, h in read(HERE / file)["files"].items():
            assert sha(HERE / name) == h
    public, truth, summary, raw = build(src)
    assert summary == read(HERE / "输入摘要.json")
    sealed = read(HERE / "执行" / "links.json")
    assert set(sealed) == {"a", "t", "z"}
    terms = {k: v[3] for k, v in truth.items()}
    report = {}
    for tag in ("z", "a", "t"):
        p = public["q"]
        src_data = public[tag]
        loc = pairwise(p["loc"], src_data["loc"])
        gap = compare(p["gap"], src_data["gap"])
        assert sealed[tag] == dict(loc=loc, gap=gap)
        table = {}
        for rule in ("L", "R", "LR"):
            items = details({k: r[rule] for k, r in loc.items()}, truth)
            ev = evaluate(items)
            stats = ev["stats"]
            print(
                tag,
                rule,
                *[
                    stats[x]
                    for x in [
                        "total",
                        "single_grade",
                        "correct",
                        "high_blind",
                        "majority_detected",
                        "pairs",
                        "pairs_both",
                        "pairs_good",
                        "pairs_reverse",
                        "paragraphs_good",
                    ]
                ],
            )
            table[rule] = dict(
                summary=stats,
                errors=[
                    name
                    for name, r in items.items()
                    if r["pred"] is not None and r["pred"] != r["term"]
                ],
                paired=[
                    [r["first"], r["second"], r["good"], r["reverse"]]
                    for r in ev["pairs"]
                    if r["both"]
                ],
            )
        gaps = {}
        for method in ("equal", "count", "dice", "mutual"):
            rows = []
            for u, z in gap.items():
                found = z[method] if method in ("equal", "mutual") else z[method][-1]
                for x in found:
                    v = p["gap"][u][0]
                    y = src_data["gap"][x][0]
                    rows.append((u, v, x, y))
            g = gap_report(rows, terms, truth)
            print(tag, method, g["n"], g["targets"], g["frequency"], len(g["reverse"]))
            gaps[method] = g
        report[tag] = dict(loc=table, gap=gaps)
    return dict(registry=truth, report=report)


if __name__ == "__main__":
    assert __debug__
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--check", type=Path)
    args = p.parse_args()
    result = json.loads(json.dumps(audit(args.folder)))
    if args.out:
        with args.out.open("x", encoding="utf8", newline="\n") as f:
            json.dump(result, f, ensure_ascii=False, separators=(",", ":"))
    if args.check:
        assert result == read(args.check)
