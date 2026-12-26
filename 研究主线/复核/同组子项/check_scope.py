"""Verify name ambiguity against both source sheets. Keep classification and provenance separate."""

from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations
import re

from check_class import HERE, read, TR, verify, records, pdf, norm
from verify_passes import cli


def tokens(label):
    name = re.sub(r"\([0-9]+\)\s*$", "", label.lower())
    return re.findall(r"[a-z0-9]+", name)


def bag(label):
    return tuple(sorted(tokens(label)))


def match_amount(d, a):
    if type(d) is not int:
        return None
    value = Fraction(a["amount"]) * 1000 * a["sign"]
    return value * d >= 0 and abs(value - d) <= Fraction(101, 2)


def overlap(a, b):
    # Positive magnitudes. Intersect the two permissible ranges before finding integers.
    if type(a) is not int or type(b) is not int or a * b <= 0:
        return []
    lo, hi = sorted([abs(a), abs(b)])
    left = max(1, (hi * 2 - 101 + 199) // 200)
    right = (lo * 2 + 101) // 200
    return sorted(v if a > 0 else -v for v in range(left, right + 1))


def minimum(records_found, desired, fields):
    # Identifying the intended record (or class) is relative to a stated candidate set.
    sets = []
    for i in range(len(fields) + 1):
        for subset in combinations(fields, i):
            if any(set(s) <= set(subset) for s in sets):
                continue
            viable = [r for r in records_found if all(r[x] is True for x in subset)]
            if viable and {x["target"] for x in viable} == {desired}:
                sets.append("".join(subset))
    return sets


def main():
    for name in ("改序封存.json", "改序前.json", "分类检验封存.json", "表内对照封存.json",
                 "表内对照前.json", "../贸易月报/检验附件封存.json", "执行前.json"):
        verify(HERE / name)
    source = read(HERE / "分类检验/hold.json")
    metadata = read(HERE / "groups.json")["months"]
    all_rows, missing, children = [], {}, []
    examples = []
    y = read(HERE / "分类核对.json")["months"]
    counts = Counter()
    by_key = defaultdict(Counter)
    for book in sorted(source):
        m = book[:7]
        path = TR / "检验附件" / book
        with pdf.open(path.with_suffix(".pdf")) as complete:
            pages = {n: norm(t.get_text()) for n, t in enumerate(complete, 1)}
        idx = defaultdict(lambda: {7: [], 8: []})
        for tab in (7, 8):
            rows = records(path, tab, source[book], pages)
            headers = {r["row"] for r in rows if r["parent"]}
            for rec in rows:
                if rec["parent"]:
                    continue
                rec["owner"] = max(v for v in headers if v < rec["row"])
                idx[bag(rec["name"])][tab].append(rec)
        pairs = []
        for labels, cells in idx.items():
            if len(cells[7]) != 1 or len(cells[8]) != 1:
                continue
            a, b = cells[7][0], cells[8][0]
            one = tokens(a["name"]) == tokens(b["name"])
            k = overlap(a["D"], b["D"])
            pairs.append([m, a["row"], b["row"], a["owner"], b["owner"], one, a["D"], b["D"], k])
            counts["all.pairs"] += 1
            if a["group"] != b["group"]:
                counts["all.group_diff"] += 1
            if type(a["D"]) is not int or type(b["D"]) is not int:
                counts["all.non_integer"] += 1
            if k:
                counts["all.same_amount"] += 1
                counts["all.same_order_amount"] += int(one)
                counts["all.same_order_unequal"] += int(one and a["D"] != b["D"])
                counts["all.same_order_group_diff"] += int(one and a["group"] != b["group"])
                counts["all.same_order_visible_pair"] += int(one and len(a["page"]) == len(b["page"]) == 1)
                assert len(k) == 1
                examples.append(dict(month=m, exp=a, imp=b, k=k, same_order=one))
        missing[m] = len(idx) - len(pairs)
        all_rows.extend(sorted(pairs, key=lambda r: r[1]))
        for z in metadata[m]["groups"]:
            num = 7 if z["scope"] == "exports" else 8
            cutoff = y[m]["annual_start"]
            annual = cutoff is not None and z["parent"]["id"] >= cutoff
            for x in z["children"]:
                candidates, detailed = [], []
                for tab in (7, 8):
                    for r in idx[bag(x["name"])][tab]:
                        d = r["G" if annual else "D"]
                        same = tokens(x["name"]) == tokens(r["name"])
                        valid = match_amount(d, x)
                        candidates.append([tab, r["row"], r["owner"], same, tab == num, valid])
                        detailed.append(dict(tab=tab, rec=r, target=tab, T=tab == num, M=valid, O=same))
                        if not same:
                            assert len(r["page"]) == 1
                children.append([m, x["id"], annual, candidates])
                assert sum(t["T"] for t in detailed) == 1
                answer = next(t["rec"]["group"] for t in detailed if t["T"])
                counts["web.n"] += 1
                counts["web.same_parent"] += int(len({r["rec"]["group"] for r in detailed}) == 1)
                for key, goal in (("row", num), ("class", answer)):
                    items = [dict(t, target=t["rec"]["group"]) if key == "class" else t
                             for t in detailed]
                    result = minimum(items, goal, "TM")
                    by_key[key]["|".join(result) if result != [""] else "empty"] += 1
                for f in ("", "T", "M", "O", "OT", "OM", "TM"):
                    rem = [u for u in detailed if all(u[z] is True for z in f)]
                    counts["web." + (f or "bag") + "." + str(len(rem))] += 1
                    if len(rem) == 1:
                        counts["web." + (f or "bag") + ".wrong"] += int(not rem[0]["T"])
    returned = read(HERE / "表内对照/result.json")
    assert children == read(HERE / "改序/result.json")
    assert all_rows == returned["pairs"]
    assert missing == returned["missing"], (missing, returned["missing"])
    print(dict(counts), dict(by_key))
    print([(z["month"], z["exp"]["name"], z["exp"]["D"], z["imp"]["D"], z["k"])
           for z in examples if z["same_order"]][:8])
    return dict(counts=dict(counts), minimum=dict(by_key), examples=examples)


if __name__ == "__main__":
    cli(main)
