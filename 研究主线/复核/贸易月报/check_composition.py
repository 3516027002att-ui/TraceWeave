"""Separate textually attributed decomposition from alternative numerical fits."""

from prepare import HERE, HELD, read, verify
from check_frames import constraints, check, assay
from check_sheets import table, pdf, norm
from fractions import Fraction as F
from collections import Counter
from pathlib import Path
import json
import argparse
import re
import calendar


def box(row):
    s, bound, op, h, en = constraints(row)
    assert h is not None
    return (bound, op, h, en) if s == 1 else (-h, en, -bound, op)


def neg(p):
    return (-p[2], p[3], -p[0], p[1])


def plus(p, q):
    return (p[0] + q[0], p[1] or q[1], p[2] + q[2], p[3] or q[3])


def meets(*ranges):
    a, op = max((v[0], v[1]) for v in ranges)
    b, cl = max((-v[2], v[3]) for v in ranges)
    return a < -b or (a == -b and not op and not cl)


def two(s):
    t = [s["B"]]
    ans = {}
    for left, right in [("C", "D"), ("H", "E")]:
        a, b = s[left], s[right]
        p = plus(a, neg(b))
        ans[left + right] = [meets(t[0], q) for q in [p, plus(a, b), neg(p)]]
        t.append(p)
    return ans, meets(*t)


def years(ref):
    book = HERE / "检验附件/2024-12.xlsx"
    _, data, _ = table(book, 1)
    with pdf.open(book.with_suffix(".pdf")) as doc:
        pages = {j: norm(p.get_text()) for j, p in enumerate(doc, 1)}
    vals = {}
    locs = {}
    for y in ("2023", "2024"):
        [r] = [
            i
            for i in range(1, 65)
            if str(data.get("A" + str(i - 1))) == y
            and re.fullmatch("Jan[.]?- *Dec[.]?", str(data.get("A" + str(i))).strip())
        ]
        row = [data[z + str(r)] for z in "BCDEFGHIJ"]
        assert ref[y] == [r] + row
        needle = " ".join(f"{a:,}" for a in row)
        found = [i for i, p in pages.items() if needle in p and "Exhibit 1." in p]
        assert len(found) == 1, (needle, found)
        locs[y] = [r, found[0]]
        vals[y] = {z: (-1 if z in "BC" else 1) * u for z, u in zip("BCDEFGHIJ", row)}
    return vals, locs


def scope(old, doc):
    start = [
        q["id"]
        for q in doc
        if re.fullmatch("Annual Summary for [0-9]{4}", q["text"], re.I)
    ]
    month = []
    year = []
    for row in old:
        j = row["quotes"][0][0]
        if (start and j >= start[0]) or re.match("For [0-9]{4},", doc[j]["text"]):
            year.append(row)
        else:
            month.append(row)
    return month, year


def repeated(doc, vals):
    r = {}
    for key, subject in [("E", "Exports"), ("H", "Imports")]:
        first = re.search(
            subject + r" increased \$(\S+) billion or (\S+) percent\.", doc[5]["text"]
        )
        later = re.search(
            subject
            + r" were \$([\d,.]+) billion, up \$(\S+) billion from ([0-9]{4})\.",
            doc[71]["text"],
        )
        assert doc[5]["text"].startswith("For 2024,") and doc[71]["text"].startswith(
            "For 2024,"
        )
        assert later[2] == first[1] and later[3] == "2023"
        assert abs(F(later[1].replace(",", "")) * 1000 - vals["2024"][key]) <= F(101, 2)
        assert (
            abs(
                F(first[2]) * vals["2023"][key]
                - 100 * (vals["2024"][key] - vals["2023"][key])
            )
            <= F(1, 20) * vals["2023"][key]
        )
        r[key] = dict(
            early=[5, *first.span(), first.group()],
            late=[71, *later.span(), later.group()],
            level=later[1],
            ratio=first[2],
        )
    return r


def main():
    for f in (
        "两种分解封存.json",
        "两种分解前.json",
        "检验附件封存.json",
        "正文封存.json",
        "提议封存.json",
    ):
        verify(f)
    ref = read(HERE / "两种分解/output.json")
    vals, lines = years(ref["years"])
    words = read(HERE / "文字输出.json")
    num = read(HERE / "检验单元格.json")
    result = {}
    keep = {}
    n = Counter()
    extra = {}
    for m in HELD:
        doc = read(HERE / "正文" / (m + ".json"))
        keep[m], annual = scope(words[m], doc)
        assert len(annual) == 8 if m == "2024-12" else not annual
        if annual:
            repeats = repeated(doc, vals)
            for a in annual:
                col = a["col"]
                old = vals["2023"][col]
                now = vals["2024"][col]
                assert check([old, old, now], [("M", a)])
                assert col not in extra
                extra[col] = dict(
                    para=a["quotes"][0][0],
                    amount=a["amount"],
                    change=now - old,
                    levels=[old, now],
                )
        monthly = {u["col"]: u for u in keep[m] if u["kind"] == "M"}
        assert len(keep[m]) == 13 and set(monthly) == set("BCDEFGHIJ")
        cells = {z: monthly[z]["quotes"][0][0] for z in "BCDEH"}
        assert cells == dict(B=1, C=4, D=4, E=3, H=3)
        explicit = [
            [r["id"], r["text"]]
            for r in doc
            if re.search(r"\breflected\b", r["text"], re.I)
        ]
        title = calendar.month_name[int(m[-2:])]
        x = re.fullmatch(
            r"The "
            + title
            + r" (increase|decrease) in the goods and services deficit reflected (.+) and (.+)\.",
            doc[4]["text"],
        )
        assert (
            x
            and x[2].rstrip(".") == monthly["C"]["quotes"][0][3].rstrip(".")
            and x[3].rstrip(".") == monthly["D"]["quotes"][0][3].rstrip(".")
        )
        assert (x[1] == "increase") == (monthly["B"]["direction"] == 1)
        assert all(
            q["uses"] == [[4, 0, len(doc[4]["text"]), doc[4]["text"]]]
            for q in (monthly["C"], monthly["D"])
        )
        assert "deficit" not in doc[3]["text"].lower()
        r = {z: box(u) for z, u in monthly.items()}
        test, joined = two(r)
        assert test == ref["months"][m], (m, test, ref["months"][m])
        j = {
            z: num[m]["current"]["values"][i] - num[m]["revised"]["values"][i]
            for i, z in enumerate("BCDEFGHIJ")
        }
        for z in "BC":
            j[z] *= -1
        tight = {z: (v - 1, False, v + 1, False) for z, v in j.items()}
        check_table, join_table = two(tight)
        for k, v in zip(["text", "table"], [test, check_table]):
            for key, h in v.items():
                n[k + key + str(h)] += 1
        n["text_joint"] += int(joined)
        n["table_joint"] += int(join_table)
        diff = {s: j[s[0]] - j[s[1]] - j["B"] for s in ["CD", "HE"]}
        result[m] = dict(
            text=test,
            table=check_table,
            both_text=joined,
            both_table=join_table,
            residuals=diff,
            reflected=explicit,
            quote_positions=cells,
            same_direction=monthly["C"]["direction"] == monthly["D"]["direction"],
        )
    assert len(extra) == 8
    frames = assay(keep, HELD, num)
    print("year", lines, [(k, v["change"]) for k, v in extra.items()])
    print(dict(n), "same_direction", sum(v["same_direction"] for v in result.values()))
    print(frames["summary"])
    return dict(
        months=result,
        summary=dict(n),
        source=lines,
        annual=extra,
        repetition=repeats,
        corrected=frames,
    )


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
