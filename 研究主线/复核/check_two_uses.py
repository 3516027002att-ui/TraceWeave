"""只读首轮、匿名汇总与公开源码。外来 notebook 和辅助文件均作为文本。
python -B -X utf8 check_two_uses.py
  [--notebook "Compas Analysis.ipynb" --rules truth_tables.py]
  [--sealed sealed.json] [--tok tokenizer.json]
也接受交接所述 nb-min.json。命令行不接收未核版本的新结果。
"""

import argparse
import gzip
import json
import re
from decimal import Decimal as D, localcontext
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE / "两处后用"
DOC = "09415be2a12b05ff4e293db1dc7e78044d0b1f9b3404b4c7f7650bf94a67a060"
NB = "8914950fe580ce3fcaef9f43504e2e3c7783d1ebc67dd7fdb72721e5167299df"
RULES = "e7487b059e2092e58348a324f97ff31450f6ddd00c135864c429d30d3b62c5f8"
POOL = "8ce8ac6d50404c7189e57daae3bcc6c322b9c2e1027a82fa1dc99d52f3c385c0"
TOK = "fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927"
SEALS = {
    "../两处后用-看正文前.md": "51d009760335943e32be93223263afb851e0e0ec0697681f8da04edbde768e15",
    "../propose_two_uses.py": "8366528e948dbee1ec9f05ef0a49a88c2e20b90b1e2a17721d281057d2022a56",
    "首次提交.md": "361407248726b1ff601fb5bed6fadf9c9e951bbc4acff6b6ae74b59d9384c6b4",
    "request.txt": "12d7281765e42b348030fa7f9e8357d549d6f2c425c468e855100f036efb8f00",
    "deepseek.json": "efe58b76eb05da29c2bab53f144fa5b0e3963925fed725280acb1a7b33d143c1",
    "local.json": "b96b214eec4720917f4fd7420f6c36a5f8946be3b920f8b4cea8ee2f87049112",
}
PAIRS = [(75, 77), (84, 83), (89, 90)]
DIV = (79, 82, 92, 94)
MATCHES = {
    (8, 11): 497,
    (6, 10): 669,
    (24, 25): 142,
    (24, 28): 203,
    (25, 29): 17,
    (21, 22): None,
    (22, 23): None,
    (15, 19): 373,
    (14, 18): 22,
}


def compact(data):
    return json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode()


def checked(p, h):
    b = p.read_bytes()
    assert sha256(b).hexdigest() == h, p
    return b


def load_notebook(path, rules):
    book = json.loads(path.read_bytes())
    cells = []
    for cell in book["cells"]:
        outputs = []
        for out in cell.get("outputs", []):
            if "txt" in out:
                outputs.append(out)
            else:
                payload = out.get("text", out.get("data", {}).get("text/plain", ""))
                outputs.append(dict(type=out["output_type"], txt="".join(payload)))
        cells.append(
            dict(cell_type=cell["cell_type"], source=cell["source"], outputs=outputs)
        )
    assert len(cells) == 102 and sha256(compact({"cells": cells})).hexdigest() == NB
    rules = rules.read_text("utf8").rstrip("\n")
    assert sha256(rules.encode()).hexdigest() == RULES
    for line in (
        "return not self.low",
        'return self.score == "High"',
        "return not self.vlow",
        "surv = tn + fp",
        "recid = tp + fn",
        "fp / surv * 100",
        "fn / recid * 100",
        "table(recid, surv, prefix='v')",
    ):
        assert line in rules
    ps = ["".join(c["source"]) for c in cells if c["cell_type"] == "markdown"]
    assert (
        len(ps) == 32
        and len("\n".join(ps)) == 5797
        and sha256(compact(ps)).hexdigest() == DOC
    )
    data = {
        i: ("".join(c["source"]), "\n".join(o["txt"] for o in c["outputs"] if o["txt"]))
        for i, c in enumerate(cells)
    }
    return ps, data


def check_submissions(ps, sealed):
    for path, digest in SEALS.items():
        checked(ROOT / path, digest)
    remote = json.loads((ROOT / "deepseek.json").read_bytes())
    local = json.loads((ROOT / "local.json").read_bytes())
    assert local["doc"] == DOC and local["plan"] == SEALS["../两处后用-看正文前.md"]
    assert local["program"] == SEALS["../propose_two_uses.py"] and local["chosen"] == [
        0,
        1,
        10,
    ]
    assert len(remote) == len(local["entries"]) == 3
    refs = []
    for i, row in enumerate(remote):
        items = row["sources"] + row["uses"]
        assert all(
            row[k]
            for k in [
                "alternative",
                "operation",
                "should_change",
                "should_stay",
                "uncertainty",
            ]
        )
        assert [q["p"] for q in items] == [
            [21, 22, 23, 24, 25],
            [14, 18, 15, 15, 19],
            [4, 13, 14, 18],
        ][i]
        for q in items:
            assert q["role"] and q["quote"]
            if ps is not None:
                p, s = q["p"], q["quote"]
                assert ps[p].count(s) == 1
                k = ps[p].index(s)
                refs.append((p, k, k + len(s)))
    if ps is not None:
        assert len(refs) == 14 and len(set(refs)) == 13
        print("DeepSeek，引用的段号和字符半开区间", refs)

    def quote(span):
        p, a, b = span
        assert 0 <= p < 32 and 0 <= a < b
        if ps is not None:
            assert b <= len(ps[p])
            return ps[p][a:b]

    for i, obj in enumerate(local["entries"]):
        slots = [u["slot"] for u in obj["uses"]]
        words = [w for s in obj["sources"] for w in s["words"]]
        assert [x[0] for x in slots + words] == [
            [24, 29, 6, 23],
            [7, 11, 6, 1],
            [8, 28, 4, 6],
        ][i]
        for u in obj["uses"]:
            for w in u["terms"] + [
                span for _, span in u["roles"] + u["operation"] if span
            ]:
                quote(w)
        for x in obj["nearest"]:
            for w in x["words"]:
                quote(w)
        if ps is not None:
            seen = [quote(w) for w in slots + words]
            assert (
                seen
                == [
                    ["higher", "lower", "higher", "lower"],
                    ["19.4% more", "7.4 times", "more", "time"],
                    ["Most surprisingly, people under 25", "Black", "people", "Black"],
                ][i]
            )
            print("本地，接收处及提议的出处", seen)
    print("首次六项与封存摘要一致。语义判断见专题。")
    if sealed:
        raw = sealed.read_bytes()
        if sealed.suffix == ".gz":
            raw = gzip.decompress(raw)
        assert len(raw) == 924042 and sha256(raw).hexdigest() == POOL
        pool = json.loads(raw)
        proposals = pool["candidates"]
        assert len(proposals) == 1199 and len(pool["parts"]) == 64
        for key in ("doc", "program", "plan", "test", "chosen"):
            assert pool[key] == local[key]
        assert [proposals[j] for j in pool["chosen"]] == local["entries"]
        ids = {}
        for j, c in enumerate(proposals):
            ids.setdefault(tuple(x["slot"][0] for x in c["uses"]), j)
        assert all(ids.get(k) == v for k, v in MATCHES.items())
        if ps is not None:
            age_pairs = [
                (j, [quote(u["slot"]) for u in c["uses"]])
                for j, c in enumerate(proposals)
                if [u["slot"][0] for u in c["uses"]] == [8, 11]
            ]
            assert age_pairs[0] == (497, ["Most surprisingly, people", "Defendands"])
            assert next(j for j, pair in age_pairs if pair == ["2.5", "7.4"]) == 968
        print("完整候选，首次出现下标从零起", MATCHES)


def table(text):
    t = tuple(
        int(v)
        for r in ["Survived", "Recidivated"]
        for v in re.search(rf"^{r}\s+(\d+)\s+(\d+)", text, re.M).groups()
    )
    a, b, c, d = t
    assert f"Total: {sum(t)}.00" in text
    assert f"False positive rate: {100 * b / (a + b):.2f}" in text
    assert f"False negative rate: {100 * c / (c + d):.2f}" in text
    return t


def row_rates(x, y, col):
    # x/y 取同一错误在实际类别、全组、预测类别中的比例之比。
    def three(z):
        tn, fp, fn, tp = z
        denom = (tn + fp, sum(z), fp + tp) if col == 1 else (fn + tp, sum(z), tn + fn)
        return [F(z[col], n) for n in denom]

    return [a / b for a, b in zip(three(x), three(y), strict=True)]


def rate_test(data):
    stats = {i: table(data[i][1]) for pair in PAIRS for i in pair}
    results = []
    for i, j in PAIRS:
        x, y = stats[i], stats[j]
        both = [row_rates(x, y, 1), row_rates(y, x, 2)]
        assert all(u > v > 1 > w for u, v, w in both)
        results.append(both)
        for line in both:
            print(f"c{i}/c{j}", *[f"{float(v):.7f}" for v in line])
    percents = []
    for k, (i, j, col) in zip(
        DIV, [(75, 77, 1), (77, 75, 2), (89, 90, 1), (90, 89, 2)], strict=True
    ):

        def label(t):
            a, b, c, d = t
            return f"{100 * (b / (a + b) if col == 1 else c / (c + d)):.2f}"

        left, right = data[k][0].split(" / ")
        assert (left, right) == (label(stats[i]), label(stats[j]))
        pct = 100 * (F(left) / F(right) - 1)
        assert abs(1 + float(pct) / 100 - float(data[k][1])) < 1e-12
        percents.append(pct)
    exact = 100 * (results[0][1][0] - 1)
    assert round(percents[1], 1) == round(exact, 1) == F("70.5")
    assert int(10 * percents[1]) == 704 and int(10 * exact) == 705
    print(
        "直接相除的增幅 %",
        *[f"{float(q):.6f}" for q in percents],
        "原计数重算第二项",
        float(exact),
    )
    # 人工构造的匿名计数变体，仅交换两组再犯者的预测类别，保全各组两行总数和全体四格。
    x, y = stats[75], stats[77]
    new_x = (*x[:2], x[2] - 1, x[3] + 1)
    new_y = (*y[:2], y[2] + 1, y[3] - 1)
    assert [a + b for a, b in zip(x, y)] == [a + b for a, b in zip(new_x, new_y)]
    assert sum(x) == sum(new_x) and sum(y) == sum(new_y)
    assert row_rates(new_x, new_y, 1)[:2] == results[0][0][:2]
    assert row_rates(new_x, new_y, 1)[2] != results[0][0][2]
    assert row_rates(new_y, new_x, 2)[0] != results[0][1][0]
    print("读者换两格各一人，反向假阴性率之比", float(row_rates(new_y, new_x, 2)[0]))
    return results, percents


def first_table(data, cell, key):
    items = [
        line.split()[1:]
        for line in data[cell][1].splitlines()
        if line.startswith(key + " ")
    ]
    return [D(v) for v in items[0][:2]]


def joint_witness(options, either):
    """按给定可行读法查局部投影。核对三处反例和交叉处缺失时的四处反例。"""

    def minimal_errors(row, legal):
        found = []
        for size in range(1, len(row) + 1):
            for positions in combinations(range(len(row)), size):
                if any(set(prev).issubset(positions) for prev in found):
                    continue
                if not any(all(v[i] == row[i] for i in positions) for v in legal):
                    found.append(positions)
        return found

    failures = {"".join(m): minimal_errors(m, either) for m in options}
    assert {key for key, f in failures.items() if f} == {
        "JJJS",
        "JJSJ",
        "JSJJ",
        "JSSJ",
        "JSSS",
    }
    assert failures["JJJS"] == [(1, 2, 3)]
    assert sum(any(len(s) == 2 for s in f) for f in failures.values()) == 4
    for j, k in combinations(range(4), 2):
        witness = "JJJJ" if k != 3 else ("JJSS" if j != 2 else "JSJS")
        assert tuple(witness) in either
        assert all(witness[i] == "JJJS"[i] for i in (j, k))
    # 下标依次为 (1,2)、(1,3)、(2,1)、(3,1)，没有 (1,1)。
    sparse = [s for s in product("JS", repeat=4) if s[0] == s[1] or s[2] == s[3]]
    assert minimal_errors("JSJS", sparse) == [(0, 1, 2, 3)]
    print("按档或按群体，完整记录可行 3、两处能否决 4、需三处 1；缺交叉格可需四处。")


def cox_test(data):
    # 白人高、黑人高、白人中、黑人中。J 直接照 c52 字面公式，S 读分组拟合的 exp(coef)。
    labels = ["White High", "Black High", "White Medium", "Black Medium"]
    terms = ["1.28350", "-0.18976 + 1.28350", "0.84286", "0.84286-0.17261"]
    for label, expr in zip(labels, terms, strict=True):
        assert f'print("{label} Hazard: %.2f" % (math.exp({expr})))' in data[52][0]
    main, inter = D("1.28350"), D("-0.18976")
    medium, other = D("0.84286"), D("-0.17261")
    logs = [main, main + inter, medium, medium + other]
    separate = [
        first_table(data, c, "score_factor" + level)
        for level in ("High", "Medium")
        for c in (60, 61)
    ]
    assert [x[1] for x in separate] == list(
        map(D, ["3.58327", "2.98959", "2.31556", "1.95473"])
    )
    assert separate[3][0] == logs[3] == D(".67025")

    def show(q):
        return tuple(f"{v:.2f}" for v in q)

    def joint(dh="0", dm="0"):
        return [
            (v + D(delta)).exp()
            for v, delta in zip(logs, [dh, dh, dm, dm], strict=True)
        ]

    J = show(joint())
    S = show([x[1] for x in separate])
    for k, v in zip(labels, J, strict=True):
        assert k + " Hazard: " + v in data[52][1]
    assert J == ("3.61", "2.99", "2.32", "1.95") and S == ("3.58", *J[1:])
    print("交互式", *[str(q.quantize(D(".0000001"))) for q in joint()], "分组", S)

    def match(store, version, mask):
        return all(
            symbol == "J" or x == y
            for x, y, symbol in zip(store, version, mask, strict=True)
        )

    options = [m for m in product("JS", repeat=4) if match(S, J, m)]
    assert len(options) == 8 and sum(len(set(m)) == 1 for m in options) == 1
    by_level = [m for m in options if m[0] == m[1] and m[2] == m[3]]
    by_group = [m for m in options if m[0] == m[2] and m[1] == m[3]]
    assert {"".join(m) for m in by_level} == {"JJJJ", "JJSS"}
    assert {"".join(m) for m in by_group} == {"JJJJ", "JSJS"}
    either = set(by_level) | set(by_group)
    assert len(either) == 3 and [len(set(k)) for k in zip(*either)] == [1, 2, 2, 2]
    joint_witness(options, either)
    assert len(by_level) == len(by_group) == 2 and set(by_level) & set(by_group) == {
        tuple("JJJJ")
    }
    grid = [show(joint(x, y)) for y in ("0", ".0005") for x in ("0", "-.0005")]
    for row in grid:
        print(
            "成对移动",
            row,
            "连同原版剩余",
            ["".join(m) for m in options if match(S, row, m)],
        )
    assert [sum(match(S, row, m) for m in options) for row in grid] == [8, 4, 4, 2]
    strong = show(joint("-.0005", ".001"))
    assert strong == ("3.61", "2.98", "2.33", "1.96")
    assert [m for m in options if match(S, strong, m)] == [tuple("JJJJ")]
    # 同一风险档中，怎样只让一个显示值变动？
    lo = [(D(s) - D(".005")).ln() - a for s, a in zip(J, logs, strict=True)]
    hi = [(D(s) + D(".005")).ln() - a for s, a in zip(J, logs, strict=True)]
    for index in range(4):
        print("舍入不变开区间", labels[index], float(lo[index]), float(hi[index]))
    assert lo[0] < D("-.0005") < lo[1] < 0 < hi[0] < D(".002") < hi[1]
    assert lo[3] < D("-.004") < lo[2] < 0 < hi[3] < D(".0005") < hi[2]
    assert show(joint(".002", "-.004")) == ("3.62", "2.99", "2.31", "1.95")
    return grid, S


def age_test(data):
    intercepts = [D("-1.52554"), D("-2.24274")]
    bs = [D("1.30839"), D("3.14591")]
    for c, a in zip((23, 39), intercepts, strict=True):
        assert f"control <- exp({a}) / (1 + exp({a}))" in data[c][0]

    def logistic(v):
        return 1 / (1 + (-v).exp())

    # 用概率之比复核等价代数式。
    age = [[logistic(a + b) / logistic(a) for a in intercepts] for b in bs]
    for j, c in enumerate((27, 41)):
        b = bs[j]
        assert f"exp({b}) / (1 - control + (control * exp({b})))" in data[c][0]
        assert round(age[j][j], 5) == D(data[c][1].split()[1])

    def infer(b, ratio):
        return (b.exp() / ratio - 1) / (b.exp() - 1)

    for b, y, row in zip(bs, [D("2.5"), D("7.4")], age, strict=True):
        print(
            "年龄",
            *[round(float(u), 6) for u in row],
            "近舍基准范围",
            float(infer(b, y + D(".05"))),
            float(infer(b, y - D(".05"))),
        )
    assert [[round(v, 1) for v in row] for row in age] == [
        [D("2.5"), D("2.9")],
        [D("4.7"), D("7.4")],
    ]
    return age


def full_checks(data, ps):
    assert [k for k, c in data.items() if "control <-" in c[0]] == [23, 39]
    for i, inter, age, label in [
        (21, "-1.52554", "1.30839", "score_text"),
        (37, "-2.24274", "3.14591", "v_score_text"),
    ]:
        assert f'factor({label} != "Low"' in data[i][0]
        assert re.search(r"age_factorLess than 25\s+" + re.escape(age), data[i][1])
        assert re.search(r"\(Intercept\)\s+" + re.escape(inter), data[i][1])
    assert "middle aged" in ps[8] and "middle aged" in ps[11] and "As before" in ps[9]
    assert "similar disparity" in ps[15] and "significant" not in ps[15]
    assert "isn't a significant coefficient" in ps[19]
    assert (
        "race_factor * score_factor" in data[50][0]
        and "race_factor * score_factor" in data[65][0]
    )
    assert (
        "coxph(f2, data=data)" in data[50][0]
        and "coxph(vf2, data=violent_data)" in data[65][0]
    )
    assert 'white <- filter(data, race == "Caucasian")' in data[55][0]
    assert 'black <- filter(data, race == "African-American")' in data[55][0]
    assert (
        "coxph(f, data=white)" in data[60][0] and "coxph(f, data=black)" in data[61][0]
    )
    for c, term, p in [
        (50, "High", "0.0574"),
        (50, "Medium", "0.0578"),
        (65, "High", "0.970513"),
    ]:
        name = "race_factorAfrican-American:score_factor" + term
        assert re.search(rf"^{name}\s+-?\d+\.\d+\s+{re.escape(p)}\b", data[c][1], re.M)
    for c, k in zip(
        (46, 48, 50, 60, 61, 63, 65),
        ("636", "664", "646", "625", "623", "651", "663"),
        strict=True,
    ):
        assert "Concordance= 0." + k + " " in data[c][1]
    assert all(
        x in ps[p]
        for x, p in [
            ("63.6%", 13),
            ("66%", 14),
            ("65.1%", 18),
            ("32.35%", 21),
            ("44.85%", 22),
            ("23.45%", 23),
            ("91%", 24),
            ("70.4%", 25),
        ]
    )
    assert (
        "end > start" in data[43][0]
        and "13,334" in ps[12]
        and "n= 13344," in data[46][1]
    )
    assert "730, vpeople" in data[86][0] and "i in vpop" in data[86][0]
    assert table(data[71][1]) == (2681, 1282, 1216, 2035)
    for c, method in [
        (75, "table"),
        (77, "table"),
        (83, "hightable"),
        (84, "hightable"),
        (89, "vtable"),
        (90, "vtable"),
    ]:
        group = "is_afam" if c in (75, 84, 89) else "is_white"
        assert f"{method}(list(filter({group}," in data[c][0]
    # 只查这两列的印刷区间，不能推断拟合的真实系数。
    half = D(".000005")

    def bounds(c, key):
        coeff, exp_c = first_table(data, c, key)
        return max(coeff - half, (exp_c - half).ln()), min(
            coeff + half, (exp_c + half).ln()
        )

    for lev, expected in (("High", False), ("Medium", True)):
        x = "score_factor" + lev
        a = bounds(50, x)
        b = bounds(50, "race_factorAfrican-American:" + x)
        sep = bounds(61, x)
        assert all(low < high for low, high in [a, b, sep])
        common_start = max(a[0] + b[0], sep[0])
        common_end = min(a[1] + b[1], sep[1])
        assert (common_start < common_end) == expected
        if expected:
            u, v = D(".842863"), D("-.172610")
            assert a[0] < u < a[1] and b[0] < v < b[1]
            assert common_start < u + v < common_end
            assert [f"{q.exp():.5f}" for q in (u, v, u + v)] == [
                "2.32301",
                "0.84147",
                "1.95473",
            ]
        print(
            "两列共同允许的对数值",
            lev,
            (float(common_start), float(common_end)) if expected else "空集",
        )
    assert first_table(data, 50, "score_factorHigh")[0] == D("1.28350")
    assert first_table(data, 50, "race_factorAfrican-American:score_factorHigh")[
        0
    ] == D("-0.18976")
    assert first_table(data, 50, "score_factorMedium")[0] == D(".84286")
    assert first_table(data, 50, "race_factorAfrican-American:score_factorMedium")[
        0
    ] == D("-.17261")
    print("公开笔记的正文、系数、方法与统计辅助源码已核。")


def check_tok(tokpath, ps, formula):
    from tokenizers import Tokenizer

    checked(tokpath, TOK)
    tok = Tokenizer.from_file(str(tokpath))
    text = "\n".join(ps)
    enc = tok.encode(text, add_special_tokens=False)
    assert len(enc.ids) == 1324
    for p, q, i, j in [
        (8, "under 25", 492, 495),
        (8, "2.5", 498, 500),
        (9, "Violent Recidivism", 518, 522),
        (9, "As before", 556, 557),
        (11, "under 25", 600, 603),
        (11, "7.4", 606, 608),
        (14, "race interaction term", 870, 872),
        (15, "interaction term", 881, 882),
        (15, "similar disparity", 885, 886),
        (15, "3.61", 900, 903),
        (15, "while", 912, 912),
        (15, "2.99", 919, 922),
        (18, "violent recidivism", 961, 964),
        (19, "isn't a significant coefficient", 987, 991),
        (21, "false positive rate", 1066, 1068),
        (21, "32.35%", 1071, 1076),
        (22, "That number", 1078, 1079),
        (22, "44.85%", 1087, 1092),
        (23, "And lower", 1094, 1095),
        (23, "23.45%", 1100, 1105),
        (24, "91%", 1116, 1118),
        (24, "not", 1127, 1127),
        (25, "white reoffenders", 1147, 1150),
        (25, "low risk", 1152, 1153),
        (25, "70.4%", 1156, 1160),
    ]:
        a = sum(len(x) + 1 for x in ps[:p]) + ps[p].index(q)
        assert [
            k
            for k, (start, end) in enumerate(enc.offsets)
            if start < a + len(q) and a < end
        ] == list(range(i, j + 1))

    def ids(s):
        return tok.encode(s, add_special_tokens=False).ids

    ref = ids(formula)
    for old, new, expected in [
        ("1.28350", "1.28300", [32, 56]),
        ("0.84286", "0.84336", [79, 80, 111, 112]),
        ("0.84286", "0.84386", [79, 111]),
    ]:
        for n in (1, 2):
            cur = ids(formula.replace(old, new, n))
            assert [
                i for i, (a, b) in enumerate(zip(ref, cur, strict=True)) if a != b
            ] == expected[: len(expected) * n // 2]
    print("Qwen 词表，正文 1324 枚、25 处短语、单元 52 的 6 种字面编辑已核。")


def main():
    if not __debug__:
        raise SystemExit("请保留断言")
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("notebook", "rules", "tok"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--sealed", type=Path, default=ROOT / "首次完整候选.json.gz")
    a = parser.parse_args()
    if bool(a.notebook) != bool(a.rules) or (a.tok and not a.notebook):
        parser.error("请同时提供 --notebook 和 --rules，词位复核也需要两份原件")
    rep = ROOT / "独立复算"
    checked(
        rep / "replicate.py",
        "0abb3afedca15925575bcd503ba89f7d75757957e9a6c619e071764a55150a50",
    )
    checked(
        rep / "spec-recalc.txt",
        "243104fc1c018e0df081542420efee5a4d9bae6a4a94cae95dc054179c8ffd8d",
    )
    raw = json.loads(
        checked(
            rep / "input.json",
            "4638c2baa58ff500bdf7c8f12e0d490bd8356a47a8ce98fe9d47260dc17ecd12",
        )
    )
    saved = json.loads(
        checked(
            rep / "result.json",
            "81e53d8b37556db0d669ddf8cf70162d5e279a8090f4c0a04e010d5d6cddddf4",
        )
    )
    data = {int(k): (v["source"], v["output"]) for k, v in raw["cells"].items()}
    ps = None
    if a.notebook:
        ps, all_cells = load_notebook(a.notebook, a.rules)
        assert all(v == all_cells[k] for k, v in data.items())
        full_checks(all_cells, ps)
    else:
        print("仅核项目内的封存结果和匿名算例。未核原件与正文位置。")
    check_submissions(ps, a.sealed)
    results, percents = rate_test(data)
    grid, separate = cox_test(data)
    age = age_test(data)
    assert set(saved) == {"rates", "printed", "grid", "separate", "age"}
    assert saved["rates"] == [
        [[list(v.as_integer_ratio()) for v in row] for row in both] for both in results
    ]
    assert all(
        abs(float(x) - y) < 1e-12
        for x, y in zip(percents, saved["printed"], strict=True)
    )
    assert saved["grid"] == [list(row) for row in grid]
    assert tuple(f"{x:.2f}" for x in saved["separate"]) == separate
    assert all(
        abs(x - D(y)) < D("1e-45")
        for r, t in zip(age, saved["age"], strict=True)
        for x, y in zip(r, t, strict=True)
    )
    print("DeepSeek 按规格复算的五组结果与本地计算一致。")
    if a.tok:
        check_tok(a.tok, ps, data[52][0])


if __name__ == "__main__":
    with localcontext() as ctx:
        ctx.prec = 60
        main()
