"""Audit proposal coverage, oriented textual roles and interval arithmetic without subjective ratings."""

from prepare import HERE, FREE, read, verify
from check_proposals import verify_free, verify_text
from check_frames import F
from collections import Counter
from pathlib import Path
import calendar
import re
import json
import argparse


def positions(q):
    return {(j, c) for _, _, j, s, t in q for a, b in t for c in range(a, b)}


def overlap(need, known):
    return "all" if need <= known else "part" if need & known else "none"


def words(s):
    return set(re.findall("[a-z]+", s.lower()))


def main():
    for f in ["自由封存.json", "提议封存.json", "两种分解封存.json"]:
        verify(f)
    raw = read(HERE / "文字输出.json")
    saved = read(HERE / "提议核对.json")
    records = verify_free()
    assert saved["free"] == records
    sub = verify_text({k: raw[k] for k in FREE}, FREE, records)
    counts = Counter()
    links = Counter()
    out = {}
    for i, m in enumerate(FREE):
        assert sub[m] == saved["text"][m]
        items = read(HERE / f"提议{i}/result.json")
        doc = read(HERE / f"提议{i}/article.json")
        free = records[m]
        d = out[m] = {"edges": [], "coverage": []}
        per = {r["n"]: [p for p in free["quotes"] if p[0] == r["n"]] for r in items}
        all_quotes = positions(free["quotes"])
        month = calendar.month_name[int(m[5:])]
        prev = calendar.month_name[(int(m[5:]) - 2) % 12 + 1]
        for a, row in zip(sub[m]["records"], raw[m], strict=True):
            entry = {"label": a["label"]}
            for key, (hit, n) in zip(["primary", "full"], a["coverage"]):
                tag = "all" if hit == n else "part" if hit else "none"
                entry[key] = tag
                counts[key + "_" + tag] += 1
            j, begin, end, text = row["quotes"][0]
            figures = [
                r
                for r in re.finditer(r"\$[0-9,.]+", text)
                if r[0] == "$" + row["amount"]
            ]
            assert len(figures) == 1
            [fig] = figures
            number = {(j, t + begin) for t in range(*fig.span())}
            if row["lt"]:
                [lt] = list(re.finditer(r"less than (?=\$)", text))
                number.update(
                    (j, t + begin) for t in range(*lt.span()) if text[t].isalpha()
                )
            evidence = [n for n, q in per.items() if number <= positions(q)]
            entry["amount_covered"] = evidence
            counts["amount_" + overlap(number, all_quotes)] += 1
            if row["kind"] == "R":
                # Only count an explicit reference to the comparison month. Section heading may be elsewhere.
                hdr = [
                    (k, b, e)
                    for k, b, e, t in row["quotes"]
                    if "Revisions to " + prev in t
                ]
                assert len(hdr) == 1
                [(k, b, e)] = hdr
                both = [
                    n
                    for n in evidence
                    if {(k, z) for z in range(b, e) if doc[k]["text"][z].isalnum()}
                    <= positions(per[n])
                ]
                counts["revision_pair_" + str(bool(both))] += 1
                entry["same_claim_includes_revision_header"] = both
            if row["uses"]:
                for hit, n in a["uses"]:
                    tag = "all" if hit == n else "part" if hit else "none"
                    counts["used_" + tag] += 1
            d["coverage"].append(entry)
        main = doc[1]["text"]
        addition = doc[4]["text"]
        assert ("in " + prev + ", revised") in main and main.endswith("revised.")
        mdef = re.search(r" in " + month + r", (up|down) (\$\S+) billion from", main)
        expl = re.fullmatch(
            r"The "
            + month
            + r" (increase|decrease) in the goods and services deficit reflected (.+) and (.+)\.",
            addition,
        )
        assert mdef and expl and (mdef[1] == "up") == (expl[1] == "increase")
        # A marker relates the earlier change (explanandum) to components, not to the alternative export/import arithmetic.
        first = {(1, j) for j in range(*mdef.span(1))} | {
            (1, j) for j in range(*mdef.span(2))
        }

        def components(group):
            return {(4, c) for c in range(*expl.span(group)) if addition[c].isalnum()}

        cd = components(2) | components(3)
        right = sorted(n for n, q in per.items() if cd <= positions(q))
        left = sorted(n for n, q in per.items() if first <= positions(q))
        marker = addition.index("reflected")
        letter = {(4, c) for c in range(marker, marker + len("reflected"))}
        d["change_claims"] = left
        d["component_claims"] = right
        d["including_connector"] = [n for n in right if letter <= positions(per[n])]
        d["connector_quoted"] = letter <= all_quotes
        d["same_claim"] = [n for n in left if n in right]

        def address_pass(record):
            origin, destination, paragraph, excerpt, locations = record
            assert origin != destination and origin in per and destination in per
            assert doc[paragraph]["id"] == paragraph and excerpt
            full = doc[paragraph]["text"]
            starts = [i for i in range(len(full)) if full.startswith(excerpt, i)]
            return len(starts) == 1 and locations == [
                [starts[0], starts[0] + len(excerpt)]
            ]

        for n, n2, j, s, t in free["uses"]:
            pos = positions([[n, n2, j, s, t]])
            assert all(doc[p]["text"][c] for p, c in pos)
            tags = [overlap(pos, positions(per[v])) for v in (n, n2)]
            original = [n, n2, j, s, t]
            reversed_edge = [n2, n, j, s, t]
            links["address_pass"] += address_pass(original)
            links["after_reverse_address"] += address_pass(reversed_edge)
            assert not address_pass([n2, n, j, s, [[t[0][0] + 1, t[0][1]]]])
            links["source_" + tags[0]] += 1
            links["target_" + tags[1]] += 1

            def role(a, b):
                return (
                    a in left
                    and b in right
                    and j == 4
                    and (4, expl.start(1)) in pos
                    and "goods and services deficit" in s
                )

            note = dict(
                source=n,
                target=n2,
                location=[j, *t[0]],
                wording=s,
                coverage=tags,
                reflected_subject=role(n, n2),
                reverse=role(n2, n),
                revised=(j == 1 and "revised" in s),
                inheritance=(
                    "Census Basis" in s or "quarter" in s or "revised for" in s
                ),
            )
            if note["reflected_subject"]:
                links["reflected_subject"] += 1
            if note["reverse"]:
                links["reverse_subject"] += 1
            if note["revised"]:
                links["revised"] += 1
            if note["inheritance"]:
                links["scope_cue"] += 1
            d["edges"].append(note)
        print(
            m,
            "states",
            left,
            right,
            d["including_connector"],
            d["same_claim"],
            [(u["source"], u["target"]) for u in d["edges"] if u["reflected_subject"]],
        )
    # Evaluate an identified unit-conversion dispute as a concrete counterexample.
    text = read(HERE / "正文/2025-04.json")[5]["text"]
    raw4 = [F(q) for q in re.findall(r"\$([\d.]+) billion", text)]
    assert len(raw4) == 3
    diff = raw4[2] - raw4[1] - raw4[0]
    item = read(HERE / "提议3/result.json")[-1]
    msg = item["qualifier"]
    printed = [F(q) for q in re.findall(r"(\d+(?:\.\d+)?)亿美元", msg)]
    assert "0.1亿美元" in msg and printed[-1] != diff * 10
    # Inclusive print intervals can account for the discrepancy.
    assert abs(diff) <= F(3, 20)
    test = dict(
        phrase=msg,
        printed=[str(v) for v in raw4],
        in_billion=str(diff),
        in_hundred_million=str(diff * 10),
        claimed=str(printed[-1]),
    )
    print(dict(counts), dict(links), test)
    return dict(months=out, coverage=dict(counts), uses=dict(links), scale=test)


if __name__ == "__main__":
    assert __debug__
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group()
    g.add_argument("--check", type=Path)
    g.add_argument("--out", type=Path)
    args = p.parse_args()
    output = main()
    if args.out:
        with args.out.open("x", encoding="utf8") as f:
            json.dump(output, f, ensure_ascii=False, allow_nan=False, indent=1)
    if args.check:
        assert read(args.check) == output
