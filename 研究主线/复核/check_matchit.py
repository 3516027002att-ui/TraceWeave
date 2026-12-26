"""把建候选时不见的实参和期刊示例分别接回去。只作静态核对，不执行 R。
python -B -X utf8 check_matchit.py paper.pdf tokenizer.json example.R
"""

from pathlib import Path
from hashlib import sha256
import re
from sys import argv
from unicodedata import normalize
import fitz
from tokenizers import Tokenizer
import propose_matchit as blind

ROOT = Path(__file__).parent
SCRIPT = "4c66c44ad0bde22270a6f2357d87b1541b64e53cda762b6eade69add4a7edca6"
PROPOSER = "ec5056b6db5c8abec3ec610108426ff89f3c8e3ed9c401a265ab7400ae3cffef"
FIRST = "afc342b0aae3a83ac5a43c52cc1dd5770f655078ab21c487d5614eb30e0286a5"
SECOND = "d14ca6515009d9d7569ee1b33ab7e858fe4bbca283d34a589148e83361b48be4"
RECORD = "2066e5c8cf19ea99cafc4a1324be88759e05e7eb076ca96ab1c55ae98a181693"
NAME = blind.IDENT


def checked(p, d):
    assert sha256(p.read_bytes()).hexdigest() == d, p
    return p


def replay(pdf, token):
    checked(ROOT / "MatchIt提议-开正文前.md", FIRST)
    checked(ROOT / "MatchIt提议-开调用前.md", SECOND)
    checked(Path(blind.__file__), PROPOSER)
    report = blind.propose(pdf, token)
    assert sha256(blind.reader.dump(report)).hexdigest() == RECORD
    pp = report["prose"]
    assert (len(pp["parts"]), len(pp["offers"]), pp["pivot"], len(pp["ids"])) == (
        481,
        26,
        164,
        244,
    )
    assert [
        z[0] for z in next(o for o in pp["offers"] if o["index"] == 164)["rank"]
    ] == [158, 161, 162, 160, 159, 163]
    assert not any(pp["parts"][o["index"]][0] == 13 for o in pp["offers"])
    assert (
        len(report["rows"]) == 57
        and len(report["offers"]) == 15
        and len(report["selected"]) == 3
    )
    assert not any(31 in o["use"] for o in report["offers"])
    return report


def read_pdf(pdf):
    sections = {}
    commands = {}
    with fitz.open(pdf) as doc:
        for i, p in enumerate(doc, 1):
            s = normalize("NFKC", p.get_text())
            sections[i] = " ".join(s.split())
            lines = s.splitlines()
            for j, line in enumerate(lines):
                if not line.startswith("R> "):
                    continue
                words = line[3:].strip()
                u = j + 1
                while u + 1 < len(lines) and lines[u].strip() == "+":
                    words += " " + lines[u + 1].strip()
                    u += 2
                commands[len(commands)] = (i, words)
    # 页尾一元未完的调用可在下一页由加号提示继续。只跨本版可核的这条接缝。
    assert commands[43][1].endswith(" -")
    with fitz.open(pdf) as doc:
        opening = normalize("NFKC", doc[14].get_text()).splitlines()
        assert opening[:3] == ["Journal of Statistical Software", "15", "+"]
        assert opening[4] == "+" and opening[3].startswith("weighted.mean(")
        commands[43] = (14, commands[43][1] + " " + opening[3] + " " + opening[5])
    return sections, commands


def script(p):
    rows = checked(p, SCRIPT).read_text(encoding="ascii").splitlines()
    calls = {}
    i = 0
    while i < len(rows):
        s = rows[i].strip()
        i += 1
        if not s or s.startswith("#"):
            continue
        j = i
        while s.count("(") > s.count(")"):
            s += " " + rows[i].strip()
            i += 1
        calls[j] = s
    return calls


def clean(s):
    # 对这几条先排除字串内有空格的情况，再忽略 R 语法标记间空白。
    assert not any(re.search(r"\s", part) for part in re.findall(r'"([^"]*)"', s))
    return re.sub(r"\s+", "", s)


def lhs(s):
    m = re.match(rf"^({NAME})\s*<-", s)
    return m[1] if m else None


def arg1(s):
    # 只接受直接对象，不能把公式或 $ 子项截断。
    m = re.match(
        rf"^(?:{NAME}\s*<-\s*)?{NAME}\s*\(\s*(?:{NAME}\s*=\s*)?({NAME})\s*[,)]", s
    )
    assert m, s
    return m[1]


def prior(table, j, name):
    return max((t for t in table if t < j and lhs(table[t]) == name), default=None)


def evaluate(report, pages, printed, code):
    assert len(printed) == len(report["rows"])
    commands = {j: a for j, (_, a) in printed.items()}
    for j, (p, s) in printed.items():
        op = blind.OP.match(s)
        r = report["rows"][j]
        assert (r["page"], r["op"], r["write"]) == (
            p,
            op[2] if op else "?",
            bool(op and op[1]),
        )
    print("正文第164段、示例及手册", commands[10], code[47], commands[9], code[41])
    assert "Quick overview The general syntax is as follows." in pages[11]
    assert "MatchIt output object (m.out)" in pages[11] and clean(
        commands[10]
    ) == clean(code[47])
    assert clean(commands[9]) == clean(code[41]) and 'method = "genetic"' in commands[9]
    assert (
        prior(commands, 10, arg1(commands[10])) == 9
        and prior(code, 47, arg1(code[47])) == 41
    )
    assert (
        lhs(commands[11]) == "z.out"
        and arg1(commands[12]) == arg1(commands[13]) == "z.out0"
    )
    assert prior(commands, 12, arg1(commands[12])) is None
    assert (
        arg1(commands[14]) == "z.out1"
        and prior(commands, 14, arg1(commands[14])) is None
    )
    # 自动用逐行静态相同的表达式对齐。先不借用附件行号。
    by_line = {i: clean(s) for i, s in code.items()}
    match = {}
    for j in range(17, 53):
        same = [i for i, v in by_line.items() if v == clean(commands[j])]
        if len(same) == 1:
            match[j] = same[0]
        elif j in {
            18,
            19,
            20,
            21,
            23,
            24,
            25,
            26,
            28,
            29,
            30,
            31,
            32,
            33,
            34,
            38,
            39,
            40,
            46,
            47,
            49,
            51,
        }:
            raise ValueError((j, commands[j], same))
    print(
        "17至52中按完整命令唯一对齐",
        len(match),
        sorted(set(range(17, 53)) - match.keys()),
    )
    records = []
    for x in report["selected"]:
        chosen = []
        for j in x["use"]:
            a = prior(commands, j, arg1(commands[j]))
            b = prior(code, match[j], arg1(code[match[j]]))
            assert b == match[a] and a in x["src"]
            chosen.append(a)
        records.append(chosen)
        print(
            "两份记录分别追溯",
            x["use"],
            chosen,
            [(match[j], match[k]) for j, k in zip(x["use"], chosen, strict=True)],
        )
    assert records == [[46, 46, 46], [18, 18], [38, 38]]
    for key, expected in [
        ("order", (0, 3)),
        ("reverse", (0, 3)),
        ("recent", (3, 7)),
        ("lex", (3, 7)),
    ]:
        comparisons = [
            [u == v for u, v in zip(x[key], truth, strict=True)]
            for x, truth in zip(report["selected"], records, strict=True)
        ]
        pair = sum(map(all, comparisons)), sum(sum(row) for row in comparisons)
        assert pair == expected
        print(key, "完整组、正确单条", pair)
    assert [match[j] for j in [46, 47, 49, 51, 18, 19, 20, 21, 38, 39, 40]] == [
        174,
        180,
        190,
        192,
        64,
        71,
        72,
        77,
        147,
        148,
        153,
    ]
    for j, frag in [
        (47, "match.data(m.out1)"),
        (49, 'group="treat"'),
        (51, 'group="control"'),
        (19, "treat=0"),
        (20, "treat=1"),
        (21, "x=x.out0,x1=x1.out0"),
        (39, "summary(s.out3)"),
        (40, "subset=2"),
    ]:
        assert frag in clean(commands[j])
    assert all(clean(commands[j]) == clean(commands[j - 7]) for j in [19, 20])
    return commands, match


def actions(commands, match, script):
    sources = [23, 24, 25, 26, 28, 29, 30, 31, 32, 33, 34]
    assert [match[j] for j in sources] == [
        83,
        89,
        96,
        97,
        107,
        114,
        115,
        120,
        125,
        126,
        127,
    ]

    # 逐列查同名标识最近一次定义，限定命令本身无重名的字符串和局部遮蔽。
    def refs(t, j):
        rhs = t[j].split("<-")[-1]
        terms = re.findall(NAME, re.sub('"[^"]*"', "", rhs))
        return [p for name in terms if (p := prior(t, j, name)) is not None]

    refs_pdf = {j: refs(commands, j) for j in sources}
    print("明确实参和字段的来源", refs_pdf)
    assert refs_pdf == {
        23: [],
        24: [23],
        25: [24, 23],
        26: [24, 25],
        28: [23],
        29: [28, 23],
        30: [28, 29],
        31: [26, 30],
        32: [31],
        33: [31],
        34: [31],
    }
    assert all(
        [match[k] for k in refs_pdf[j]] == refs(script, match[j]) for j in sources
    )

    def group(j):
        m = re.search(r'match\.data\(m\.out1,"([a-z]+)"\)', clean(commands[j]))
        assert m
        return m[1]

    pairs = [(group(j), group(j + 1)) for j in (24, 28)]
    assert pairs == [("control", "treat"), ("treat", "control")]
    assert lhs(commands[23]) == lhs(commands[46]) == "m.out1"
    assert prior(commands, 24, "m.out1") == 23 and prior(commands, 47, "m.out1") == 46
    assert clean(commands[31]) == "ate.all<-c(s.out1$qi$att.ev,-s.out2$qi$att.ev)"
    assert [lhs(commands[j]) for j in refs_pdf[31]] == ["s.out1", "s.out2"]
    assert [commands[j].split("(")[0] for j in (32, 33, 34)] == [
        "mean",
        "sd",
        "quantile",
    ]
    print("拟合组、设值组、合并指令", pairs, commands[31])


def order_audit(pages, printed, code):
    """用最左/最右的保序嵌入作独立检查。是否覆盖整份附件由真实记录决定。"""
    rows = {j: clean(s) for j, (_, s) in printed.items()}
    ref = {i: clean(s) for i, s in code.items()}

    def greedy(keys, forward):
        order = 1 if forward else -1
        result = {}
        cursor = -1 if forward else len(rows)
        for i in keys[::order]:
            cand = [j for j in rows if order * (j - cursor) > 0 and rows[j] == ref[i]]
            if not cand:
                return None
            cursor = min(cand) if forward else max(cand)
            result[i] = cursor
        return result

    keys = list(ref)
    left = greedy(keys, True)
    right = greedy(keys, False)
    assert left == right and left is not None
    print(
        "整份示例按序定位",
        len(left),
        "印刷稿未配",
        sorted(rows.keys() - set(left.values())),
    )
    assert len(left) == 50 and rows.keys() - set(left.values()) == {
        0,
        1,
        11,
        12,
        13,
        14,
        15,
    }
    assert (left[47], left[160], left[71], left[72], left[78]) == (10, 42, 19, 20, 22)
    assert rows[10] == rows[42] and ref[47] == ref[160]
    assert [prior(code, i, arg1(code[i])) for i in (47, 160)] == [41, 158]
    assert (
        rows[9] == ref[41]
        and rows[41] == ref[158] == ref[11]
        and 'method="exact"' in ref[158]
    )
    assert (
        printed[43][0] == 14 and rows[43] == ref[162] and "weighted.mean" in pages[15]
    )
    matches = {i: tuple(j for j in rows if rows[j] == ref[i]) for i in keys}
    need = {i: js for i, js in matches.items() if len(js) > 1}
    print("单命令歧义", need)
    assert need == {
        11: (4, 41),
        47: (10, 42),
        71: (12, 19),
        72: (13, 20),
        78: (15, 22),
        158: (4, 41),
        160: (10, 42),
    }

    def count(chosen):
        counts = {-1: 1}
        for i in chosen:
            counts = {
                j: sum(val for pos, val in counts.items() if pos < j)
                for j in matches[i]
            }
        return sum(counts.values())

    assert count(keys) == 1
    # 不预给要查哪一条。找所有非唯一命令在单锚点下能否被消歧。
    for i in need:
        anchors = [k for k in keys if k != i and count(sorted([i, k])) == 1]
        print(
            "给另一个命令就能合定",
            i,
            len(anchors),
            sorted(anchors, key=lambda k: abs(k - i))[:4],
        )
    masked = [i for i in keys if i not in [52, 57, 64]]
    print("撤下夹在两组同形调用之间的三行", count(masked))
    # 77 仍在，首两句分属两份版本也可。不能把三个单次歧义相乘。
    assert count(masked) == 3
    assert count([71, 72, 78]) == 4
    assert count([71, 72, 77, 78]) == 3
    assert count([71, 72]) == 3
    return left


def run(pdf, token, example):
    report = replay(pdf, token)
    code = script(example)
    pages, printed = read_pdf(pdf)
    commands, match = evaluate(report, pages, printed, code)
    actions(commands, match, code)
    order_audit(pages, printed, code)
    return report, pages, commands, Tokenizer.from_file(str(token))


if __name__ == "__main__":
    if not __debug__ or len(argv) != 4:
        raise SystemExit(__doc__)
    run(*map(Path, argv[1:]))
