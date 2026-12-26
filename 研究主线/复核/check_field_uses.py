"""核不含表格的原始提交、原表、衍生数据和回电标记改写，不运行提议程序。
python -B -X utf8 check_field_uses.py <原件文件夹> [--tok tokenizer.json]
不传原件路径时只核封存提交、独立计数与解析界。
"""

from collections import Counter, defaultdict
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
from pathlib import Path
import argparse
import csv
import json
import math
import re

HERE = Path(__file__).parent
HASH = {
    "招聘比较-读正文前.md": "470ce582a1e72c0996acecdb01b9a9e307e73e853deb7d209a724eaf6e2e7749",
    "招聘比较-打开正文前.md": "e1303ff591918eb75c1dd6733e4269a644a9c0224d5f37be0638af3e758fee5b",
    "propose_field_uses.py": "7eace5d4fc184116a18cfd70b4fe4f0fb16d45301c8c58c773acd43e96bdcee7",
    "招聘比较-首次六项.json": "41d161b7ba612e200f6ddfbb5c19cad9dab3e62a294975eaf57b814ed7cfe56f",
    "招聘比较-独立计数.json": "c7393e70587af89e8a133345bbee4535b3fac75ed326a0c2258042daa76e5821",
    "repeat.json": "2e9867b445650d1f533d55154847d43b03dd529184df79c9708515a1b052e35c",
    "pub52.pdf": "b6fcc3d384e9a6854ecc78617f803402a9c03e3a9ef805d9e85a5f8f2c099901",
    "booth.pdf": "b2a9d484329c62a7ec3cc10ff3233a0381e429f5dd6540e694e4a951a5cb1a09",
    "official.csv": "b51dced68b34d942c2d62b1616f7953607d8eb63904e735c5e706b312a3f1e15",
    "labor.csv": "f473f38854f400cfefc467c9dfbb8089450856edd2092f46edc4c5ce8d0061f9",
    "description.R": "4f3778e79918a602fbdda71501d437cfd5010bcf6a6e12507789d12097a06785",
}
# 以下行号从第一条数据记录起，表头不计。仅交换 call，原文件完全不变。
CHANGES = [
    [[1970, 76]],
    [[260, 2819], [270, 4202], [1970, 76], [4475, 92], [4704, 3989], [4706, 3990]],
    [
        [260, 2819],
        [270, 4202],
        [1970, 76],
        [4706, 348],
        [86, 2559],
        [96, 4469],
        [1741, 82],
        [1888, 4471],
        [3371, 1641],
        [3439, 2250],
        [3716, 2629],
        [3773, 2418],
    ],
]
NAMES = ("all", "c", "b", "f", "fa", "fs", "m")
DISPLAY = (
    ("9.65", "6.45", "1.50", "3.20"),
    ("8.06", "5.40", "1.49", "2.66"),
    ("11.63", "7.76", "1.50", "4.05"),
    ("9.89", "6.63", "1.49", "3.26"),
    ("10.46", "6.55", "1.60", "3.91"),
    ("8.37", "6.83", "1.22", "1.54"),
    ("8.87", "5.83", "1.52", "3.04"),
)


def checked(p):
    b = p.read_bytes()
    assert sha256(b).hexdigest() == HASH[p.name], p
    return b


def audit_draft(root, chosen, tokenizer):
    d = json.loads(checked(root / "repeat.json"))
    p = [item[-1] for item in d["parts"]]
    assert len(p) == 272 and sum(map(len, p)) == 63436
    for name, items in chosen.items():
        assert items == [d["pools"][name][i] for i in d["chosen"][name]]
        for obj in items:
            i = obj["para"]
            s = p[i] + " " + p[i + 1]

            def find_all(t, offset=0):
                if not t:
                    return
                if isinstance(t[0], int):
                    u, v, quote = t[:3]
                    assert s[offset + u : offset + v] == quote
                else:
                    for child in t:
                        find_all(child, offset)

            for key in (
                "roles",
                "lhs",
                "rhs",
                "target",
                "comparison",
                "using",
                "group",
                "numbers",
                "words",
                "back",
                "link",
                "ref",
            ):
                off = (
                    obj["back_at"]
                    if key == "back"
                    else obj["where"][0]
                    if key in ("link", "ref")
                    else 0
                )
                find_all(obj.get(key), off)
    assert len(d["pools"]["number"]) == 32 and len(d["pools"]["group"]) == 132
    assert p[71].endswith("White") and p[72].startswith("names have")
    assert p[78].startswith("openings. exclusively for sales")
    assert "less of an increase" in p[90] and p[91].startswith("rate")
    assert (
        "estimated coefficients on the resume characteristics to rank the remaining"
        in p[92]
    )
    assert all(t["para"] not in (92, 93) for v in d["pools"].values() for t in v)
    assert [i for i, s in enumerate(p) if re.search(r"\beight\b", s, re.I)] == [
        10,
        48,
        74,
        95,
    ]
    for t in d["pools"]["number"]:
        assert all("eight" not in t[k][2].lower() for k in ("lhs", "rhs", "target"))
    assert (
        "0.4 percentage point" in p[74]
        and "0.4 percentage point" in p[96]
        and "0.7 percentage point" in p[97]
    )
    assert "average number of years" in p[95] and "eight years" in p[95]
    assert "eight additional years" in p[74] and "additional eight years" in p[10]
    print("候选总数、正文段数与首次选择核准。原文关于八的四处", 10, 48, 74, 95)
    if tokenizer:
        from tokenizers import Tokenizer

        assert (
            sha256(tokenizer.read_bytes()).hexdigest()
            == "fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927"
        )
        tok = Tokenizer.from_file(str(tokenizer))
        changes = [
            (10, "eight", "nine", 48),
            (74, "0.4", "0.7", 131),
            (74, "eight", "nine", 151),
            (78, "larger", "smaller", 45),
            (78, "in sales occupations", "in retail occupations", 39),
            (95, "eight", "nine", 23),
            (96, "0.4", "0.7", 16),
        ]
        for i, before, after, k in changes:

            def enc(s):
                return tok.encode(s, add_special_tokens=False)

            assert p[i].count(before) == 1
            x = enc(p[i])
            y = enc(p[i].replace(before, after))
            diff = [
                i for i, (u, v) in enumerate(zip(x.ids, y.ids, strict=True)) if u != v
            ]
            assert diff == [k]
            print(i, len(x.ids), before, after, diff)
        e = tok.encode(p[78], add_special_tokens=False)
        assert [
            [i for i, (u, v) in enumerate(e.offsets) if v > m.start() and u < m.end()]
            for m in re.finditer(r"\b52\b", p[78])
        ] == [[22, 23], [51, 52]]


def audit_pdf(root):
    import fitz

    for name in ("booth.pdf", "pub52.pdf"):
        checked(root / name)
        with fitz.open(root / name) as doc:

            def norm(pg):
                return " ".join(doc[pg - 1].get_text().split())

            assert "11.63 7.76 1.50 4.05" in norm(7)
            assert "52 percent" in norm(8)
            assert "0.062" in norm(12) and "0.037" in norm(12)
            if name == "pub52.pdf":
                assert len(doc) == 74
                continue
            assert len(doc) == 23

            def box(i, rect):
                return " ".join(doc[i - 1].get_textbox(fitz.Rect(rect)).split())

            col = box(7, (47, 106, 457, 247))
            for i, values in enumerate(DISPLAY):
                assert " ".join(values) in col
            assert "[575] [549]" in col and "[502] [527]" in col
            assert "Only about 6 percent of all male resumes" in norm(8)
            assert "row 7 displays the average results for all male names" in norm(8)
            assert "Comparing males to fe- males in sales occupations" in norm(8)
            tags = box(9, (48, 86, 458, 186))
            assert re.findall(r"\[([\d,]+)\]", tags) == [
                "1,166",
                "1,103",
                "46",
                "17",
                "111",
                "74",
                "19",
                "18",
                "46",
                "33",
                "6",
                "7",
            ]
            for t in (
                "8.50 10.79",
                "6.19 6.70",
                "2.29 (0.0557)",
                "0.51 (0.6084)",
                "7.18 13.60",
                "5.37 8.60",
            ):
                assert t in box(11, (46, 85, 458, 224))
            assert "0.047 0.062 0.037" in norm(12)
    print("两份作者版与期刊第 997 至 1002 页指定表格、正文、注释已核")


def grouped(records, flip):
    tables = defaultdict(Counter)
    ads = defaultdict(Counter)
    profile = Counter()
    for i, row in enumerate(records, 1):
        race, sex, city, kind, h, ad, occ = (
            row[k] for k in ("race", "sex", "city", "kind", "h", "ad_id", "occup_broad")
        )
        val = int(row["call"]) ^ (i in flip)
        tags = ["all", city, sex, sex + kind, "h" if h == "1" else "l"]
        if occ in ("3", "4"):
            tags.append(sex + "o")
        for key in tags:
            tables[key][race] += val
            tables[key][race + "n"] += 1
        ads[ad][race] += val
        ads[ad][race + "n"] += 1
        if val:
            profile[(city, sex, race, h, row["first_name"], occ)] += 1

    def hist(_key):
        return dict(Counter(f"{r['w' + _key]},{r['b' + _key]}" for r in ads.values()))

    bysize = Counter(tuple(r[k] for k in ("wn", "bn", "w", "b")) for r in ads.values())
    rates = {k: [v[s] for s in ("w", "wn", "b", "bn")] for k, v in tables.items()}
    return dict(rates=rates, ads=hist(""), sizes=hist("n")), bysize, profile


def load_csv(root):
    from io import StringIO

    checked(root / "description.R")
    rows = list(csv.DictReader(StringIO(checked(root / "official.csv").decode())))
    other = csv.DictReader(StringIO(checked(root / "labor.csv").decode()))
    keys = (
        "sex race city h l kind call ad_id occup_broad sales_rep retail_sales".split()
    )
    for a, b in zip(rows, other, strict=True):
        assert all(a[k] == b[k] for k in keys)
    assert sum(int(r["years_exp"]) for r in rows) == 38195
    cat = defaultdict(set)
    for r in rows:
        cat[r["ad_id"]].add(r["kind"])
    assert all(len(v) == 1 for v in cat.values())
    ck = [
        len(rows),
        len(cat),
        sum(int(a["h"]) + int(a["l"]) != 1 for a in rows),
        sum((a["kind"] == "s") != (a["occup_broad"] in {"3", "4"}) for a in rows),
    ]
    assert ck == [4870, 1323, 0, 1160]
    return rows, ck


def gap(v):
    w, n, b, m = v
    return 100 * (F(w * m, n * b) - 1)


def analytic(r):
    for name, fields in zip(NAMES, DISPLAY, strict=True):
        a, b, c, d = map(F, fields)
        w, n, x, m = r[name]
        assert w == round(a * n / 100) and x == round(b * m / 100)
        assert round(F(w * 100, n), 2) == a and round(F(x * 100, m), 2) == b
        # 两种比例与差额均核，印刷值不保证来自未舍入百分数。
        print(
            name,
            "相对差 %.6f%%" % float(gap(r[name])),
            "百分点（数据、表内相减、末栏）",
            *(round(float(t), 6) for t in (100 * (F(w, n) - F(x, m)), a - b, d)),
            "比率（数据、印刷）",
            round(w * m / (n * x), 6),
            float(c),
        )
        assert (a - b == d) == (name != "b")
    assert r["m"] == [51, 575, 32, 549] and r["ms"] == [49, 537, 28, 512]
    assert r["fs"] == [42, 502, 36, 527] and r["ma"] == [2, 38, 4, 37]
    print(
        "按男性/女性姓名销售，和另一职业变量",
        [(k, float(gap(r[k]))) for k in ("ms", "fs", "mo", "fo")],
    )
    for x, y in [(0, 1), (2, 3)]:
        u, m, v, n = r["h"][x], r["h"][y], r["l"][x], r["l"][y]
        a, b = F(u, m), F(v, n)
        assert (u + v, m + n) == tuple(r["all"][x : y + 1])
        for t1, t2 in [(a, b), (round(a, 4), round(b, 4))]:
            p = (m * t1 + n * t2) / (m + n)
            sig = math.erfc(
                float(abs(t1 - t2)) / math.sqrt(2 * p * (1 - p) * (F(1, m) + F(1, n)))
            )
            print(
                x,
                "质量差（百分点）、相对变化（%）、合并比例双侧近似",
                float(100 * (t1 - t2)),
                float(100 * (t1 / t2 - 1)),
                sig,
            )
            if t1 != a:
                assert round(sig, 4) == (0.0557 if x == 0 else 0.6084)
    assert F("3.20") / F("0.4") == 8
    assert F("3.20") / F("0.7") != 8
    feasible = [(w, b) for w, b in product(range(13, 52), range(1, 33))]

    def changes(z):
        return 2 * (abs(z[0] - 49) + abs(z[1] - 28))

    def val(z):
        return gap((z[0], 537, z[1], 512))

    f = gap(r["fs"])
    for target, count, pair in (
        (lambda a: a != gap(r["ms"]), 2, None),
        (lambda a: F(103, 2) <= a < F(105, 2), 12, (51, 32)),
        (lambda a: a < f, 24, (41, 32)),
    ):
        best = min(changes(z) for z in feasible if target(val(z)))
        assert count == best
        zs = [z for z in feasible if target(val(z)) and changes(z) == best]
        if pair:
            assert zs == [pair]
        print("至少改动", count, "最小边际计数", zs)
    assert all(
        (F(103, 2) <= val(z) < F(105, 2)) == (z in ((51, 32), (43, 27), (35, 22)))
        for z in feasible
    )
    assert gap((41, 537, 32, 512)) < f < gap((42, 537, 32, 512))


def interventions(rows, check, dsh):
    before, ads, pr = grouped(rows, set())
    assert dict(**before, check=check) == dsh
    for k, op in enumerate(CHANGES):
        flip = {i for pair in op for i in pair}
        assert len(flip) == 2 * len(op)
        for i, j in op:
            a, b = rows[i - 1], rows[j - 1]
            assert a["call"] == "1" and b["call"] == "0"
            assert a["kind"] != b["kind"] and a["sex"] == b["sex"] == "m"
            assert all(a[t] == b[t] for t in ("race", "city", "h"))
            if k <= 1:
                assert a["first_name"] == b["first_name"]
        after, second, prof = grouped(rows, flip)
        assert (
            ads == second
            and before["ads"] == after["ads"]
            and before["sizes"] == after["sizes"]
        )
        for key in (*NAMES, "h", "l"):
            assert before["rates"][key] == after["rates"][key]
        assert all(
            before["rates"][t][1::2] == after["rates"][t][1::2] for t in after["rates"]
        )
        if k == 0:
            assert pr == prof
        stats = after["rates"]["ms"]
        assert (stats[0], stats[2]) == ((49, 29), (51, 32), (41, 32))[k]
        print(len(flip), stats, float(gap(stats)), float(gap(after["rates"]["fs"])))
    # 两行见证还保持了同一个姓名和同一个宽职业类别。
    i, j = 1970, 76
    assert all(
        rows[i - 1][a] == rows[j - 1][a]
        for a in ("first_name", "sex", "race", "h", "city", "occup_broad")
    )
    # 反方向的检验，仅改表二的共同回电。
    i, j = 4412, 3383
    after, _, profile = grouped(rows, {i, j})
    assert before["rates"] == after["rates"] and pr == profile
    assert before["sizes"] == after["sizes"]
    delta = {
        k: after["ads"][k] - n for k, n in before["ads"].items() if after["ads"][k] != n
    }
    assert delta == {"0,0": 1, "1,1": 1, "0,1": -1, "1,0": -1}
    print("只保住简历计数，按广告改变", delta)


def main():
    if not __debug__:
        raise SystemExit("保留断言")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path, nargs="?")
    ap.add_argument("--tok", type=Path)
    a = ap.parse_args()
    for file in list(HASH)[:5]:
        checked(HERE / file)
    chosen = json.loads(checked(HERE / "招聘比较-首次六项.json"))
    dsh = json.loads(checked(HERE / "招聘比较-独立计数.json"))
    assert [t["para"] for t in chosen["number"]] == [90, 72, 91]
    assert [t["para"] for t in chosen["group"]] == [75, 99, 78]
    assert all(
        t["op"] == "diff" and t["prediction"] == t["baseline"][-1]
        for t in chosen["number"]
    )
    assert [t["roles"] for t in chosen["number"][1:]] == [[None, None]] * 2
    h = dsh["ads"]
    assert [
        h[k] for k in ("0,0", "1,1", "2,2", "1,0", "2,0", "2,1", "0,1", "0,2", "1,2")
    ] == [1103, 46, 17, 74, 19, 18, 33, 6, 7]
    assert [sum(int(k.split(",")[j]) * v for k, v in h.items()) for j in (0, 1)] == [
        235,
        157,
    ]
    analytic(dsh["rates"])
    if a.folder:
        rows, check = load_csv(a.folder)
        interventions(rows, check, dsh)
        audit_pdf(a.folder)
        audit_draft(a.folder, chosen, a.tok)
    else:
        print("仅核存档与边际界。逐行交换、PDF 和字位未执行。")


if __name__ == "__main__":
    main()
