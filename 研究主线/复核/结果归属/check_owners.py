"""按配对复核口径检查给定端点的对照及冻结的新输出。只需 Python 标准库。"""

import re
import json
import argparse
from collections import Counter, defaultdict
from itertools import permutations
from pathlib import Path
from check_pairs import ROOT, N, cases, read


def targets(text, form, edges):
    a = text.index("weighting is the usual remedy:") + len(
        "weighting is the usual remedy:"
    )
    b = text.index(" (Robins et al. 2000", a)
    parts = [
        [a + m.start(), a + m.end()] for m in re.finditer(r"\bestimated?\b", text[a:b])
    ]
    assert len(parts) == (1 if form in [3, 4] else 2)
    t = []
    for i, e in enumerate(edges):
        u = e["receiver"][0]
        p = parts[min(i, len(parts) - 1)]
        assert (p[0] < e["source"][0]) == (form in (1, 3, 4))
        assert (p[0] > u) == (form == 2)
        t.append(
            dict(
                source=e["source"],
                producer=p,
                status=e["status"],
                receiver=[u, u + len(e["use"])],
            )
        )
    return t


def controls(t):
    source = sorted([(z["source"], z["producer"]) for z in t])
    uses = sorted([(z["receiver"], z["status"]) for z in t])

    def distance(i, j):
        return abs(sum(uses[i][0]) - sum(source[j][0]))

    def pair(indices):
        return [
            dict(
                source=source[j][0],
                producer=source[j][1],
                receiver=uses[i][0],
                status=uses[i][1],
            )
            for i, j in enumerate(indices)
        ]

    yield "order", pair([0, 1])
    yield (
        "nearest",
        pair([min(range(2), key=lambda j: distance(i, j)) for i in range(2)]),
    )
    yield (
        "assignment",
        pair(
            min(
                permutations(range(2)),
                key=lambda perm: sum(distance(i, j) for i, j in enumerate(perm)),
            )
        ),
    )
    yield "all_assert", [dict(e, status="assert") for e in t]


def covers(span, other):
    return span[0] <= other[0] and span[1] >= other[1]


def score(t, items):
    assert len(items) <= 3
    stats = Counter()
    matched, per_target = set(), []
    for gold in t:
        nominal = gold["source"]
        head = [nominal[1] - len("weights"), nominal[1]]
        verb = gold["receiver"]
        rows = [j for j, x in enumerate(items) if x["receiver"] == verb]
        any_source = any(covers(x["source"], head) for x in items)
        exact = any(x["source"] == nominal for x in items)
        flag = dict(
            head=int(any_source),
            source=int(exact),
            receiver=int(bool(rows)),
            words=int(any_source and bool(rows)),
            missing=int(not rows),
        )
        correct, incomplete, wrong, binds = [], [], [], []
        for j in rows:
            x = items[j]
            assert j not in matched
            matched.add(j)
            ok = x["source"] == nominal and x["producer"] == gold["producer"]
            if ok:
                binds.append(j)
            if (
                not covers(x["source"], head)
                or x["producer"] != gold["producer"]
                or x["status"] not in [gold["status"], "unknown"]
            ):
                wrong.append(j)
            elif ok and x["status"] == gold["status"]:
                correct.append(j)
            else:
                incomplete.append(j)
        flag.update(
            bind=int(bool(binds)),
            hit=int(bool(correct)),
            wrong=int(bool(wrong)),
            wrong_rows=len(wrong),
            partial_rows=len(incomplete),
            full=int(bool(correct) and not wrong),
        )
        stats.update(flag)
        per_target.append([correct, wrong, incomplete, binds])
    stats.update(
        both=int(stats["full"] == 2),
        rows=len(items),
        empty=3 - len(items),
        other=len(items) - len(matched),
        abstain=int(not items),
    )
    assert stats["rows"] == (
        stats["other"]
        + stats["wrong_rows"]
        + stats["partial_rows"]
        + sum(len(z[0]) for z in per_target)
    )
    return dict(stats=stats, by_target=per_target)


def validate(text, items):
    seen = set()
    for r in items:
        k = (
            tuple(r["source"]),
            tuple(r["producer"]),
            tuple(r["receiver"]),
            r["status"],
        )
        assert k not in seen and r["status"] in (
            "assert",
            "deny",
            "possible",
            "unknown",
        )
        seen.add(k)
        for span in [
            r["source"],
            r["producer"],
            r["receiver"],
            r["marker"],
            r["object"],
            *r["scope"],
        ]:
            if span is None:
                continue
            i, j = span
            assert (
                0 <= i < j <= len(text)
                and "\n" not in text[i:j]
                and text[:i].count("\n") == r["p"]
            )


def outputs(path):
    with path.open(encoding="utf8") as f:
        rows = list(map(json.loads, f))
    assert len(rows) == len(dict(rows)) == 33
    assert [k for k, v in rows] == ["base", *read(ROOT / "造版/cases.json"), *"abcd"]
    return dict(rows)


def report(raw):
    results, wording, dual, paired = {}, defaultdict(dict), defaultdict(dict), {}
    counts = defaultdict(Counter)
    breakdown = defaultdict(lambda: defaultdict(Counter))
    for h, txt, form, edges in cases():
        truth = targets(txt, form, edges)
        group = (edges[0]["kind"], edges[0]["use"])
        wording[group][form] = h
        if form in (3, 4):
            signature = re.sub(r"\b(former|latter)\b", "######", txt)
            dual[signature][form] = h
        methods = dict(controls(truth))
        if raw is not None:
            validate(txt, raw[h])
            methods["new"] = raw[h][:3]
        obs = {}
        for m, rows in methods.items():
            result = score(truth, rows)
            counts[m].update(result["stats"])
            breakdown[m][form].update(result["stats"])
            obs[m] = result
        results[h] = dict(form=form, truth=truth, methods=obs)
    assert len(dual) == 4 and len(wording) == 4
    for idx, v in enumerate(dual.values()):
        a, b = [results[v[f]]["truth"] for f in (3, 4)]
        assert all(a[j]["receiver"] == b[1 - j]["receiver"] for j in (0, 1))
        assert dict(controls(a))["order"] == dict(controls(b))["order"]
        paired[idx] = [v[3], v[4]]
    for m, c in counts.items():

        def passed(h):
            return results[h]["methods"][m]["stats"]["both"]

        c.update(
            ordinal_pairs=sum(all(map(passed, p)) for p in paired.values()),
            all_positive=sum(
                all(passed(v[i]) for i in range(5)) for v in wording.values()
            ),
            all_seven=sum(
                all(passed(v[i]) for i in range(7)) for v in wording.values()
            ),
        )
        print(m, dict(c))
        if m == "new":
            for i, x in sorted(breakdown[m].items()):
                print(i, dict(x))
    assert counts["order"]["both"] == counts["assignment"]["both"] == 24
    assert counts["all_assert"]["both"] == 20
    prose = {}
    if raw is not None:
        for k in ("base", *"abcd"):
            root = N / "首轮" if k == "base" else ROOT.parent / "未见方法" / k
            txt = "\n".join(read(root / "text.json")["text"])
            validate(txt, raw[k])
            lines = []
            for r in raw[k]:

                def show(pair):
                    return txt[slice(*pair)] if pair is not None else None

                lines.append(
                    [
                        r["p"],
                        *[
                            show(r[z])
                            for z in (
                                "producer",
                                "source",
                                "marker",
                                "receiver",
                                "object",
                            )
                        ],
                        r["status"],
                        r["rule"],
                        [show(s) for s in r["scope"]],
                    ]
                )
            print(k, len(lines), lines[:3])
            prose[k] = lines
    return json.loads(
        json.dumps(
            dict(
                total=counts,
                by_form=breakdown,
                ordinal=paired,
                groups=list(wording.values()),
                docs=results,
                prose=prose,
            )
        )
    )


if __name__ == "__main__":
    assert __debug__
    p = argparse.ArgumentParser()
    p.add_argument("--raw", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--check", type=Path)
    args = p.parse_args()
    x = report(outputs(args.raw) if args.raw else None)
    if args.out:
        with args.out.open("x", encoding="utf8") as f:
            json.dump(x, f, ensure_ascii=False, indent=1)
    if args.check:
        assert x == read(args.check)
