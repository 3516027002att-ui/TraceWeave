import csv
import json
import sys
from collections import Counter, defaultdict

INPUT = "cells.csv"
OUTPUT = "cells.json"

REQUIRED = [
    "sex", "race", "city", "h", "l", "kind",
    "call", "ad_id", "occup_broad",
]
ALLOWED = {
    "sex": {"f", "m"},
    "race": {"w", "b"},
    "city": {"c", "b"},
    "h": {"0", "1"},
    "l": {"0", "1"},
    "kind": {"a", "s"},
    "call": {"0", "1"},
    "occup_broad": {"1", "2", "3", "4", "5", "6"},
}

issues = []
rows = []

with open(INPUT, newline="", encoding="utf-8-sig") as fh:
    reader = csv.DictReader(fh)
    header = reader.fieldnames or []
    missing = [c for c in REQUIRED if c not in header]
    if missing:
        raise SystemExit(f"missing columns: {missing}")
    for line_no, raw in enumerate(reader, start=2):
        if None in raw:
            issues.append((line_no, "extra fields", len(raw[None])))
            continue
        bad = []
        for col in REQUIRED:
            val = raw.get(col)
            if val is None:
                bad.append((col, None, "missing"))
                continue
            val = val.strip()
            if col == "ad_id":
                if val == "":
                    bad.append((col, raw.get(col), "empty"))
            elif val not in ALLOWED[col]:
                bad.append((col, raw.get(col), "not allowed"))
        if bad:
            issues.append((line_no, "invalid values", bad))
            continue
        rows.append({
            "sex": raw["sex"].strip(),
            "race": raw["race"].strip(),
            "city": raw["city"].strip(),
            "h": int(raw["h"]),
            "l": int(raw["l"]),
            "kind": raw["kind"].strip(),
            "call": int(raw["call"]),
            "ad_id": raw["ad_id"].strip(),
            "occup_broad": int(raw["occup_broad"]),
        })

if issues:
    for item in issues[:20]:
        print("UNPARSED:", item, file=sys.stderr)
    print(f"UNPARSED TOTAL: {len(issues)}", file=sys.stderr)


def pair_counts(pred):
    w_call = w_rows = b_call = b_rows = 0
    for r in rows:
        if pred(r):
            if r["race"] == "w":
                w_call += r["call"]
                w_rows += 1
            else:
                b_call += r["call"]
                b_rows += 1
    return [w_call, w_rows, b_call, b_rows]


rates = {
    "all": pair_counts(lambda r: True),
    "c": pair_counts(lambda r: r["city"] == "c"),
    "b": pair_counts(lambda r: r["city"] == "b"),
    "f": pair_counts(lambda r: r["sex"] == "f"),
    "m": pair_counts(lambda r: r["sex"] == "m"),
    "fa": pair_counts(lambda r: r["sex"] == "f" and r["kind"] == "a"),
    "fs": pair_counts(lambda r: r["sex"] == "f" and r["kind"] == "s"),
    "ma": pair_counts(lambda r: r["sex"] == "m" and r["kind"] == "a"),
    "ms": pair_counts(lambda r: r["sex"] == "m" and r["kind"] == "s"),
    "h": pair_counts(lambda r: r["h"] == 1),
    "l": pair_counts(lambda r: r["l"] == 1),
    "mo": pair_counts(lambda r: r["sex"] == "m" and r["occup_broad"] in (3, 4)),
    "fo": pair_counts(lambda r: r["sex"] == "f" and r["occup_broad"] in (3, 4)),
}

ad_call = defaultdict(lambda: [0, 0])
ad_size = defaultdict(lambda: [0, 0])
for r in rows:
    side = 0 if r["race"] == "w" else 1
    ad_call[r["ad_id"]][side] += r["call"]
    ad_size[r["ad_id"]][side] += 1


def distribution(data):
    counts = Counter((v[0], v[1]) for v in data.values())
    return {f"{x},{y}": counts[(x, y)] for x, y in sorted(counts)}


ads = distribution(ad_call)
sizes = distribution(ad_size)

check = [
    len(rows),
    len({r["ad_id"] for r in rows}),
    sum(1 for r in rows if r["h"] + r["l"] != 1),
    sum(1 for r in rows if (r["kind"] == "s") != (r["occup_broad"] in (3, 4))),
]

result = {"rates": rates, "ads": ads, "sizes": sizes, "check": check}

with open(OUTPUT, "w", encoding="utf-8", newline="\n") as fh:
    json.dump(result, fh, ensure_ascii=False, indent=2)
    fh.write("\n")

print(f"rows parsed: {len(rows)}; unparsed: {len(issues)}")
print(f"distinct ad_id: {check[1]}; ads pairs: {len(ads)}; sizes pairs: {len(sizes)}")
print(f"check: {check}")
