"""复核 Tingley 等 JSS 59(5) 的正文提议与附件，仅读指定文件，不解包落盘，不执行 R。
python -B -X utf8 check_mediation_lineage.py 论文.pdf 示例.R mediation_4.4.2.tar.gz tokenizer.json
"""

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
from pathlib import Path
import re
from sys import argv
from unicodedata import normalize

import fitz
from tokenizers import Tokenizer
import tarfile

import propose_revision_inputs as blind

LOCK = "9c3d16563ac72e4dad7139623966d21e87565231dc01444e6d838965c3666e25"
PROPOSER = "bd7522657c715fd4c9cc30454608da8819e0af6beef10f472df4ae1183956431"
OUTPUT = "27a8176ddbb82ea532076d3198a807994c9d70271c3b245d0faee6774208087c"
SCRIPT = "80650a102b8ccd4dd62ffab8b1e8eee529072c022d67bc4c0a48b936d475ba4b"
PACKAGE = "10574c8212e6012ed70caddbc2a7c779b4b9e87eb38f6c5a5a104e5e59fdf92e"
DIGESTS = dict(
    mediate="cb01063cfd6d7bd623dd201f2a23852d56fea0f771ea09dbd5a5fb7b7f99e60c",
    medtests="0c8838b9bd8270d11b7475db5746280cd9443d27b6df27962a737416db26c2b9",
    medsens="e429bbabadb60923f9c4f7f5bed86ee4f2d261c10ea8135fc673cbb94108a642",
)


def checked(p, expected):
    assert sha256(p.read_bytes()).hexdigest() == expected, p
    return p


def replay(pdf, token):
    here = Path(__file__).resolve().parent
    checked(here / "mediation原文提议-开代码前.md", LOCK)
    checked(Path(blind.__file__), PROPOSER)
    d = blind.make(pdf, token)
    assert sha256(blind.dump(d)).hexdigest() == OUTPUT
    assert (len(d["parts"]), len(d["offers"]), d["pivot"], len(d["ids"])) == (
        543,
        34,
        70,
        239,
    )
    assert [r[0] for r in d["offers"][0]["rank"]] == [64, 67, 68, 65, 69, 66]
    print("程序、原件、封存记录与提议摘要一致。")
    return d


def addresses(page, tk, words):
    enc = tk.encode(page, add_special_tokens=False)
    found = []
    for s in words:
        for m in re.finditer(re.escape(s), page):
            ids = [
                i
                for i, (a, b) in enumerate(enc.offsets)
                if a < m.end() and m.start() < b
            ]
            found.append((s, ids[0], ids[-1] + 1))
    assert set(words) == {s for s, _, _ in found}
    return found


def places(d, body, tk):
    for k, terms in [
        (138, ["Unlike", "initial", "does not need", "directly"]),
        (163, ["passing the object"]),
        (179, ["as before", "passing the object"]),
        (184, ["total variance"]),
    ]:
        print("正文视图单段", k, addresses(d["parts"][k][1], tk, terms))
    for p, terms in [
        (7, ["-0.0497", "-0.0477"]),
        (8, ["med.out object"]),
        (10, ["med.age20", "med.age60"]),
        (11, ["0.0852", "0.06900", "0.2275", "-0.08905"]),
        (
            12,
            [
                "med.init",
                "0.008,",
                "0.3027",
                "does not need",
                "directly in the call",
                "within the",
            ],
        ),
        (13, ["passing the object"]),
        (14, ["med.fit <-", "med.out <-", "medsens(med.out"]),
        (15, ['r.type = "total"', 'sign.prod = "positive"']),
    ]:
        print("PDF整页", p, addresses(body[p], tk, terms))


@dataclass(frozen=True)
class Use:
    row: int
    out: str
    action: str
    args: str
    reads: tuple


def script_calls(source):
    """仅适配第 3 节示例。直列的逐句参数引用，按先前最后一份赋值记行号。"""
    known = {}
    table = {}
    src = [""] + source.splitlines()
    name = r"[a-zA-Z][\w.]*"
    j = 9
    while j <= 71:
        if not src[j].strip() or src[j].lstrip().startswith("#"):
            j += 1
            continue
        first = j
        line = src[j].strip()
        while line.count("(") > line.count(")"):
            assert line.endswith((",", "+")) and j < 71
            j += 1
            line += " " + src[j].strip()
        assert line.count("(") == line.count(")")
        m = re.fullmatch(rf"(?:({name})\s*<-\s*)?({name})\((.*)\)", line)
        assert m, line
        target, act, args = m.groups()
        # 此段无反引号、字符串中的转义引号、函数定义或局部作用域。
        words = re.findall(name, re.sub('"[^"]*"', "", args))
        read = tuple((w, known[w]) for w in words if w in known)
        table[first] = Use(first, target, act, args, read)
        if target:
            known[target] = first
        j += 1
    return table


def check_example(path):
    text = checked(path, SCRIPT).read_text(encoding="utf8")
    rows = script_calls(text)
    uses = defaultdict(list)
    for i, t in rows.items():
        for _, parent in t.reads:
            uses[parent].append(i)
    assert [i for i, t in rows.items() if t.out == "med.out"] == [13, 17, 24, 65]
    assert rows[9].action == "lm" and rows[10].action == "glm"
    assert rows[9].args == "emo ~ treat + age + educ + gender + income, data = framing"
    assert (
        rows[10].args
        == 'cong_mesg ~ emo + treat + age + educ + gender + income, data = framing, family = binomial("probit")'
    )
    for i, j, k in [
        (13, 9, 10),
        (17, 9, 10),
        (24, 21, 22),
        (36, 32, 33),
        (38, 32, 33),
        (44, 32, 33),
        (53, 50, 51),
        (57, 50, 51),
        (65, 62, 63),
    ]:
        assert (
            rows[i].reads == (("med.fit", j), ("out.fit", k))
            and rows[i].action == "mediate"
        )
    assert "robustSE = TRUE" in rows[13].args and "boot = TRUE" in rows[17].args
    assert "emo * treat" in rows[22].args
    assert "treat * age" in rows[32].args and "treat * age + emo * age" in rows[33].args
    assert re.search(r"emo\s*\*\s*treat|treat\s*\*\s*emo", rows[33].args) is None
    assert (
        rows[36].args.replace("age = 20", "age = 60") == rows[38].args
        and "age = 20" in rows[36].args
    )
    assert (
        rows[44].args == 'med.fit, out.fit, treat = "treat", mediator = "emo", sims = 2'
    )
    assert rows[46] == Use(
        46,
        None,
        "test.modmed",
        "med.init, covariates.1 = list(age = 20), covariates.2 = list(age = 60), sims = 100",
        (("med.init", 44),),
    )
    assert uses[36] == [41] and uses[38] == [42] and uses[44] == [46]
    assert rows[41].action == rows[42].action == "summary"
    for i, j in [(9, 62), (10, 63), (13, 65)]:
        assert (rows[i].action, rows[i].args) == (rows[j].action, rows[j].args)
    assert rows[67] == Use(
        67,
        "sens.out",
        "medsens",
        'med.out, rho.by = 0.1, effect.type = "indirect", sims = 100',
        (("med.out", 65),),
    )
    assert uses[65] == [67] and uses[67] == [68, 70, 71]
    assert rows[68].action == "summary" and rows[70].action == rows[71].action == "plot"
    assert 'sens.par = "rho"' in rows[70].args
    assert (
        rows[71].args
        == 'sens.out, sens.par = "R2", r.type = "total", sign.prod = "positive"'
    )
    assert not re.search(r"\bplot\s*\(\s*med\.out\b", text)
    print("第3节有名对象的显式读取。行号、操作、其读取的旧行")
    for i, t in rows.items():
        if t.reads:
            print(i, t.action, tuple(j for _, j in t.reads))
    return rows


def inspect_package(path):
    text = {}
    with tarfile.open(checked(path, PACKAGE), "r:gz") as f:
        for name, digest in DIGESTS.items():
            data = f.extractfile("mediation/R/" + name + ".R").read()
            assert sha256(data).hexdigest() == digest
            text[name] = [""] + [s.strip() for s in data.decode("utf8").splitlines()]
        assert (
            "S3method(test.modmed, mediate)"
            in f.extractfile("mediation/NAMESPACE").read().decode()
        )
    m, t, s = (text[k] for k in ("mediate", "medtests", "medsens"))
    assert (
        m[10] == "cl <- match.call()"
        and "call=cl" in m[1454]
        and 'class(out) <- "mediate"' == m[1456]
    )
    assert (
        "INT <- paste(treat,mediator" in m[1427] and "paste(mediator,treat" in m[1428]
    )
    assert "model.y=model.y, model.m=model.m" in m[1452]
    assert t[46].startswith("test.modmed.mediate <- function(object,")
    assert "sims = object$sims, conf.level = object$conf.level" in t[47]
    assert t[49:52] == ["cl <- getCall(object)", "cl$long <- TRUE", "cl$sims <- sims"]
    assert t[54:56] == ["cl$covariates <- covariates.1", "out.1 <- eval(cl)"]
    assert t[58:60] == ["cl$covariates <- covariates.2", "out.2 <- eval(cl)"]

    def fields(lines, name):
        return set(re.findall(r"\b" + name + r"\$(\w+(?:\.\w+)*)", "\n".join(lines)))

    assert fields(t[46:149], "object") == {"sims", "conf.level", "INT"}
    assert [t[i] for i in (61, 62, 64, 65)] == [
        f"{v}.diff{suffix} <- out.1${v}{suffix} - out.2${v}{suffix}"
        for v in ("d1", "z0")
        for suffix in ("", ".sims")
    ]
    assert t[67] == "if(object$INT){" and t[81] == "if(object$INT){"
    assert (
        "pval(d1.diff.sims, d1.diff)" in t[124]
        and "pval(z0.diff.sims, z0.diff)" in t[133]
    )
    assert "x$tau.coef, x$tau.ci" in m[1961]
    assert m[2387] == "tau.vec <- c(model$tau.coef,model$tau.ci[1],model$tau.ci[2])"
    assert "segments(param$tau.vec[2], 1 , param$tau.vec[3], 1" in m[2504]
    assert (
        "segments(param$lower.vec.1" in m[2471]
        and "segments(param$lower.vec.0" in m[2488]
    )
    assert "adj <- 0.05" in m[2465] and "+ adj" in m[2471] and "- adj" in m[2488]
    assert s[11:13] == ["model.y <- x$model.y", "model.m <- x$model.m"]
    assert fields(s[1:734], "x") == set(
        "model.y model.m treat mediator INT conf.level robustSE cluster control.value treat.value".split()
    )
    assert s[99] == "rho <- seq(-1 + rho.by, 1 - rho.by, rho.by)"
    assert "x$d0" in s[1055] and "x$d1" in s[1056]
    assert "x$r.square.m" in s[1037] and "x$r.square.y" in s[1038]
    assert 'sign.prod == "positive"' in s[1072]
    print("中介估计、两次另算、灵敏度输入与作图字段核对成功")
    return text


def rounded(txt):
    prec = F(1, 2 * 10 ** len(txt.split(".")[1]))
    return F(txt) - prec, F(txt) + prec


def apart(u, v):
    return max(F(0), u[0] - v[1], v[0] - u[1])


def age_values(body):
    two = body[11].split("R> summary(med.age60)")
    assert len(two) == 2
    for what, role, actual in [
        ("ACME", "treated", "0.008"),
        ("ADE", "control", "0.3027"),
    ]:
        pat = rf"{what} \({role}\) (-?[0-9.]+) "
        a, b = [re.search(pat, s)[1] for s in two]
        value = re.search(
            what
            + r"\(covariates\.1\) - "
            + what
            + r"\(covariates\.2\) = ([0-9.]+), p-value",
            body[12],
        )[1]
        assert value == actual
        lhs, rhs = rounded(a), rounded(b)
        diff = (lhs[0] - rhs[1], lhs[1] - rhs[0])
        g = apart(diff, rounded(value))
        assert g > 0
        print(
            what,
            role,
            a,
            b,
            "直接相减",
            tuple(map(float, diff)),
            "后文",
            value,
            "最小间隔",
            float(g),
        )


def figure(page, body):
    # 直接用矢量线段，轴线与标签交叉核对。不由截图估数。
    paths = [
        p["rect"]
        for p in page.get_drawings()
        if len(p["items"]) == 1 and p["items"][0][0] == "l"
    ]
    ticks = sorted(r.x0 for r in paths if r.x0 == r.x1 and 4 < r.height < 6)
    assert len(ticks) == 4
    words = page.get_text("words")
    nums = sorted(
        ((x + u) / 2, float(w.replace("−", "-")))
        for x, y, u, v, w, *_ in words
        if re.fullmatch("−?0\\.[012]", w)
    )
    assert [n for x, n in nums] == [-0.1, 0, 0.1, 0.2]
    assert all(abs(t - x) < 0.02 for t, (x, n) in zip(ticks, nums, strict=True))
    bars = sorted(
        (r.y0, r.x0, r.x1)
        for r in paths
        if r.height == 0 and r.width > 20 and r.y0 < 300
    )
    assert len(bars) == 5
    # 底部 Total Effect 标签，另有同高度纵轴刻度。
    ybot = bars[-1][0]
    assert all(
        any(
            w == label and abs(ybot - y) < 11
            for x, y, *rest in words
            for w in [rest[2]]
        )
        for label in ["Total", "Effect"]
    )
    assert any(r.height == 0 and r.width < 6 and abs(r.y0 - ybot) < 0.02 for r in paths)
    x0, x1 = ticks[1:3]

    def pos(x):
        return (x - x0) / (10 * (x1 - x0))

    assert max(abs(pos(t) - n) for t, (_, n) in zip(ticks, nums, strict=True)) < 0.0001
    print(
        "四刻度",
        ticks,
        "图2五条横线对应区间",
        [(round(pos(x), 6), round(pos(y), 6)) for _, x, y in bars],
    )

    # 对端点与两刻度位置均准许 0.5 PDF point 的误差。穷尽比值在长方体上的端点。
    # 刻度0和0.1固定，其他两刻度先验保留为校验，不用来缩紧此包络。
    def bounds(x, eps):
        u, v, z = map(lambda t: F(str(t)), (x0, x1, x))
        assert v - u > 2 * eps
        ahead = [
            (z + c - u - a) / (10 * (v + b - u - a))
            for a, b, c in product((-eps, eps), repeat=3)
        ]
        return min(ahead), max(ahead)

    raw = re.findall(r"Total Effect (-?[\d.]+) (-?[\d.]+) (-?[\d.]+) ", body[7])
    assert len(raw) == 2
    for x, field in zip(bars[-1][1:], (1, 2), strict=True):
        g = bounds(x, F(1, 2))
        gaps = [apart(g, rounded(row[field])) for row in raw]
        assert all(gap > 0 for gap in gaps)
        print(
            "总效应端点容许范围",
            tuple(map(float, g)),
            "两次打印及最小间隔",
            [(row[field], float(gap)) for row, gap in zip(raw, gaps, strict=True)],
        )


def main(pdf, example, package, token):
    d = replay(pdf, token)
    check_example(example)
    inspect_package(package)
    with fitz.open(pdf) as doc:
        body = {
            p.number + 1: " ".join(normalize("NFKC", p.get_text()).split()) for p in doc
        }
        places(d, body, Tokenizer.from_file(str(token)))
        assert (
            "R> test.modmed(med.init" in body[12]
            and "R> sens.out <- medsens(med.out" in body[14]
        )
        assert "R> plot(sens.out" in body[15] and "R> plot(med.out" not in " ".join(
            body.values()
        )
        age_values(body)
        figure(doc[7], body)


if __name__ == "__main__":
    if not __debug__ or len(argv) != 5:
        raise SystemExit(__doc__)
    main(*map(Path, argv[1:]))
