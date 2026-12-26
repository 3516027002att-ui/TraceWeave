"""复核 JSS 42(13) 写出的配置和表中数值，不执行 R。
python -B -X utf8 check_synth_uses.py article.pdf example.R [tokenizer.json]
"""

from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from unicodedata import normalize

import fitz
import propose_year_uses as before

HERE = Path(__file__).resolve().parent
LOCK = "f6de675549c1e630aa891eb52f2ae182cb3558426991ff8e559d31bc3ef898ac"
CODE = "9fcc3d97d25f16669b2dc6110f546c11862d89020929b2b6b8260a3523fef737"
R = "2065e57b145425942af9c7ec2de48abf0b16d8cbf86d0cff7d6b831d493ff768"
BEFORE = "abbd92769c8286c1261638d437531d86394507e2df14a257ed487055a3a02ab7"


def audit(pdf, tok):
    assert sha256((HERE / "Synth正文提议-开附件前.md").read_bytes()).hexdigest() == LOCK
    assert sha256(Path(before.__file__).read_bytes()).hexdigest() == CODE
    initial = before.run(pdf, tok)
    if tok:
        data = (
            json.dumps(initial, sort_keys=True, indent=1, ensure_ascii=False) + "\n"
        ).encode()
        assert sha256(data).hexdigest() == BEFORE
    orig = initial["items"]
    assert len(orig) == 54 and len(initial["edges"]) == 10
    touched = {x for e in initial["edges"] for x in e["pair"]}
    assert touched == {26, 28, 29, 30, 31} and orig[30]["years"] == [1961, 1969]
    assert [r["years"] for r in orig[34:37]] == [[1961], [1963], [1969]]
    print(
        "封存正文",
        len(orig),
        sorted(touched),
        "缺 34、35、36",
        "含原词号" if tok else "未核分词后的摘要",
    )
    with fitz.open(pdf) as doc:
        return {
            p.number + 1: " ".join(normalize("NFKC", p.get_text()).split()) for p in doc
        }


def parse_years(field):
    if field.startswith("seq("):
        a, b, k = map(int, field[4:-1].split(","))
        return tuple(range(a, b + 1, k))
    if ":" in field:
        a, b = map(int, field.split(":"))
        return tuple(range(a, b + 1))
    return (int(field),)


def vector(s):
    assert s.startswith("c(") and s.endswith(")")
    return tuple(i for v in s[2:-1].split(",") for i in parse_years(v))


def compact(s):
    return re.sub(r"\s+", "", s)


def calls(lines):
    # 这里只读锁定版本的具名赋值与嵌套的 list。外层无跨行字符串。
    blocks = re.findall(
        r"dataprep\((foo=.*?time\.plot=[\d:]+)\)", compact("\n".join(lines))
    )
    assert len(blocks) == 3
    out = []
    for block in blocks:
        keys = list(re.finditer(r"(?:^|,)([\w.]+)=", block))
        args = {
            m.group(1): block[
                m.end() : (keys[i + 1].start() if i + 1 < len(keys) else len(block))
            ]
            for i, m in enumerate(keys)
        }
        out.append(args)
    assert all(a.keys() == out[0].keys() for a in out)
    diff = [k for k in out[0] if len({a[k] for a in out}) > 1]
    assert diff == ["treatment.identifier", "controls.identifier"]
    print("三个准备调用共有参数", len(out[0]), "有变化", diff)
    return out


def predictors(pages, lines, args):
    assert args["predictors.op"] == '"mean"'
    regular = re.findall(r'"([^"]+)"', args["predictors"])
    assert (
        sum(name.startswith("school.") for name in regular) == 5
        and regular[-1] == "invest"
    )
    main = parse_years(args["time.predictors.prior"])
    assert main == tuple(range(1964, 1970))
    fields = re.findall(
        r'list\("([^"]+)",(seq\([^)]+\)|[\d:]+),"mean"\)', args["special.predictors"]
    )
    terms = {name: parse_years(value) for name, value in fields}
    assert len(fields) == len(terms) == 8
    sector = [y for k, y in terms.items() if k.startswith("sec.")]
    assert len(sector) == 6 and set(sector) == {(1961, 1963, 1965, 1967, 1969)}
    assert terms["popdens"] == (1969,)
    fit = parse_years(args["time.optimize.ssr"])
    assert (
        fit == terms["gdpcap"] == tuple(range(1960, 1970))
        and args["dependent"] == '"gdpcap"'
    )
    assert "1961–1969 averages for six industrial-sector shares" in pages[6]
    assert compact(pages[7]).count("seq(1961,1969,2)") == 6
    assert "only available on a biennial basis (1961,1963,...,1969)" in pages[8]
    assert "Averaging over the available years" in pages[8]
    z = (
        re.search(r"R> dataprep.out\$Z1 17 (.*)", pages[8])[1]
        + " "
        + pages[9].split("9 ", 1)[1].split(" It may")[0]
    )
    series = re.findall(r"(\d{4}) (\d+\.\d+)", z)
    assert tuple(int(y) for y, _ in series) == fit
    gdp = sum(F(v) for _, v in series) / len(fit)
    printed = F(re.search(r"special\.gdpcap\.1960\.1969 ([\d.]+)", pages[8])[1])
    assert abs(gdp - printed) <= F(1, 10**6)
    print(
        "行业",
        sector[0],
        "教育与投资",
        main,
        "人口",
        terms["popdens"],
        "GDP",
        len(fit),
        "年，均值",
        float(gdp),
        "印刷",
        float(printed),
    )
    chunks = [
        compact("".join(lines[a : b + 1]))
        for a, b in [(54, 73), (163, 182), (239, 258)]
    ]
    assert len(set(chunks)) == 1
    for arr in ("X1", "X0"):
        name = "dataprep.out$" + arr
        assert (
            f'{name}["school.high",]<-{name}["school.high",]+{name}["school.post.high",]'
            in chunks[0]
        )
        assert f'{name}[-which(rownames({name})=="school.post.high"),]' in chunks[0]
    assert "sum(dataprep.out$X1[lowest:highest,])" in chunks[0]
    assert "center=FALSE,scale=colSums(dataprep.out$X0[lowest:highest,])" in chunks[0]
    values = [F(x) for x in re.findall(r"school\.[a-z.]+ (\d+\.\d+)", pages[8])]
    shown = [F(x) for x in re.findall(r"school\.[a-z.]+ (\d+\.\d+)", pages[11])]
    assert len(values) == 5 and len(shown) == 4
    combined = values[:3] + [sum(values[3:])]
    calc = [100 * x / sum(combined) for x in combined]
    assert [round(x, 3) for x in calc] == shown
    print("按印刷原量复算", *[f"{float(x):.6f}" for x in calc], "与表相容")
    return fit


def scope(pages, lines, blocks, fit):
    base, one, many = blocks
    t, c = "treatment.identifier", "controls.identifier"
    ref, unit = int(base[t]), int(one[t])
    assert "number 17 which is the Basque country" in pages[7] and ref == 17
    assert "Catalonia is region number 10" in pages[14] and unit == 10
    assert "Basque country is excluded from the pools of controls" in pages[14]
    assert one[c] in pages[14] and "every control unit" in pages[14]
    assert (
        "12 Control Regions" in pages[15] and "More than Five Times Higher" in pages[15]
    )
    assert "five time higher" in pages[15]
    loop = parse_years(re.fullmatch(r"for\(iter in ([\d:]+)\)", lines[208])[1])
    assert many[t] == "iter"
    matched = re.fullmatch(r"(c\([\d:]+\))\[-iter\+1\]", many[c])
    avail = vector(matched[1])
    assert avail == loop and "store[,iter-1]<-" in compact(lines[267])
    # R 从 1 起，负下标 -i+1 表示删第 i-1 项。
    calls = {i: tuple(v for k, v in enumerate(avail, 1) if k != i - 1) for i in loop}
    assert all(set(cs) == set(avail) - {i} for i, cs in calls.items())
    assert vector(base[c]) == calls[ref]
    assert set(vector(one[c])) == set(calls[unit]) - {ref}
    assert len(vector(one[c])) == 15 and len(calls[unit]) == 16
    print(
        "相同对象",
        unit,
        "两次候选",
        vector(one[c]),
        calls[unit],
        "另一个同对象",
        ref,
        "两次候选相同",
    )
    for n in (78, 185, 261):
        assert 'synth.out<-synth(data.prep.obj=dataprep.out,method="BFGS")' in compact(
            "".join(lines[n : n + 4])
        )
    assert "path.plot(synth.res=synth.out," in compact(lines[190])
    assert (
        "dataprep.out$Y1plot-(dataprep.out$Y0plot%*%synth.out$solution.w)"
        in compact(lines[267])
    )
    assert compact(lines[271]) == "data<-store"
    years = parse_years(lines[272].split("<-")[1].strip())
    assert years == parse_years(many["time.plot"])
    j = int(lines[275].split("<-")[1])
    end = int(re.search(r'"(\d{4})"', lines[278])[1])
    chosen = years[j - 1 : years.index(end) + 1]
    assert compact(lines[281]) == "mse<-apply(data[gap.start:gap.end.pre,]^2,2,mean)"
    k = int(re.search(r"mse\[(\d+)\]", lines[282])[1])
    assert {i for i in loop if i - 1 == k} == {ref}
    assert compact(lines[284]) == "data<-data[,mse<5*basque.mse]"
    assert "lines(years,data[gap.start:gap.end,i]" in compact(lines[295])
    assert chosen == tuple(range(1955, 1970)) and chosen[-len(fit) :] == fit
    print(
        "筛选",
        chosen[0],
        chosen[-1],
        len(chosen),
        "年，比较第",
        k,
        "列，等于 5 倍时不留",
    )
    return calls


def addresses(pages, lines, tok):
    if not tok:
        return
    from tokenizers import Tokenizer

    tk = Tokenizer.from_file(str(tok))

    def read(s, a, b):
        offsets = tk.encode(s, add_special_tokens=False).offsets
        return s[offsets[a][0] : offsets[b - 1][1]].strip()

    for page, a, b, span in [
        (6, 342, 352, "1961–1969 averages"),
        (6, 353, 357, "six industrial-sector shares"),
        (7, 491, 507, "seq(1961, 1969, 2),"),
        (8, 116, 119, "sector production shares"),
        (8, 126, 128, "only available"),
        (8, 128, 133, "on a biennial basis"),
        (8, 134, 149, "1961,1963,...,1969"),
        (8, 166, 172, "Averaging over the available years"),
        (14, 93, 95, "re-run"),
        (14, 113, 128, "c(2:9,11:16,18),"),
        (14, 263, 266, "every control unit"),
        (14, 348, 360, "The Basque country is excluded from the pools of controls."),
        (15, 85, 89, "12 Control Regions"),
        (15, 101, 106, "More than Five Times Higher"),
        (15, 175, 177, "we exclude"),
        (15, 184, 188, "pre-treatment period"),
        (15, 199, 202, "five time higher"),
    ]:
        assert read(pages[page], a, b) == span
    for n, a, b, span in [
        (23, 21, 22, "2"),
        (231, 9, 14, ")[-iter+1],"),
        (267, 2, 5, "iter-1"),
        (282, 11, 13, "16"),
        (284, 5, 6, "<"),
    ]:
        assert read(lines[n], a, b) == span
    print("原词定位通过，完整页或去掉首尾空白的单行，均从 0 起")


def run(pdf, r, tok=None):
    assert sha256(r.read_bytes()).hexdigest() == R
    pages = audit(pdf, tok)
    lines = [""] + [x.strip() for x in r.read_text(encoding="utf-8").splitlines()]
    blocks = calls(lines)
    fit = predictors(pages, lines, blocks[0])
    scope(pages, lines, blocks, fit)
    addresses(pages, lines, tok)


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) not in (3, 4):
        raise SystemExit(__doc__)
    run(*map(Path, sys.argv[1:]))
