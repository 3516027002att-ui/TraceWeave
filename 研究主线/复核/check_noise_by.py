"""已读短文的开发复核。候选函数只看存档句法。算术、源码、受控改写另查。不执行 R。"""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
from itertools import combinations, product, takewhile
from math import comb, prod
from pathlib import Path
import tarfile

from check_noise_paths import SOURCES
from check_pair_attempt import ARCHIVE, frozen, load, read
from prepare_pair_article import TOK
from propose_two_uses import parse


def cross_roles(parts, paragraph=False):
    """保留介词与名词的原地址。两介词各与同两个名词相接时，提出四处搭配供查。

    句号或段号只设定查找范围。函数不指定介词、名词、段号或比较任务。
    """
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for sid, part in enumerate(parts):
        p, ws = part["p"], part["words"]
        table = groups[p if paragraph else sid]
        for a, b, marker, pos, head, rel in ws:
            if pos == "ADP" and rel == "case" and head > 0:
                start, end, noun, tag, *_ = ws[head - 1]
                if tag == "NOUN":
                    table[marker][noun].append(((p, a, b), (p, start, end)))
    for window, table in groups.items():
        for x, y in combinations(sorted(table), 2):
            for u, v in combinations(sorted(table[x].keys() & table[y].keys()), 2):
                roles = {(m, n): table[m][n] for m in (x, y) for n in (u, v)}
                yield window, roles


def propose(parts):
    """找一个被动谓词关联的名词在含多个数量修饰语的另一句中重现的位置。

    输入是段号和句法词表。无目标段、名词词表、数字值、否定词表或前后次序限制。
    每个位置为 (段号, 段内起, 段内止)。输出只提议关联，不断言采用。
    """
    counts = defaultdict(list)
    sources = []
    for s, part in enumerate(parts):
        p, ws = part["p"], part["words"]
        children = defaultdict(list)
        for i, w in enumerate(ws, 1):
            children[w[4]].append(i)

        def pos(i, words=ws, para=p):
            return (para, *words[i - 1][:2])

        def has_num(w):
            return w[3] == "NUM" and w[5] == "nummod"

        if sum(map(has_num, ws)) >= 2:
            numbers = tuple(pos(i) for i, w in enumerate(ws, 1) if w[3] == "NUM")
            for i, w in enumerate(ws, 1):
                if w[3] == "NOUN":
                    counts[w[2]].append((s, pos(i), numbers))
        for i, w in enumerate(ws, 1):
            rels = children[i]
            if w[3] != "VERB" or not any(ws[j - 1][5] == "aux:pass" for j in rels):
                continue
            adv = tuple(pos(j) for j in rels if ws[j - 1][5] == "advmod")
            for j in rels:
                z = ws[j - 1]
                if z[3] == "NOUN" and z[5] == "obl":
                    sources.append(
                        (s, pos(i), adv, z[2], pos(j - 1) if j > 1 else None, pos(j))
                    )
    for s, verb, adv, lemma, prev, noun in sources:
        for other, match, numbers in counts[lemma]:
            if s != other:
                yield dict(
                    pair=(s, other),
                    verb=verb,
                    adv=adv,
                    lemma=lemma,
                    left=prev,
                    noun=noun,
                    match=match,
                    nums=numbers,
                )


def locate(doc, parts):
    text = "\n".join(doc)
    tok = load("tokens.json.gz")
    starts, offsets = tok["starts"], tok["offsets"]

    def ids(address):
        p, a, b = address
        return tuple(
            i
            for i, (left, right) in enumerate(offsets)
            if left < starts[p] + b and starts[p] + a < right
        )

    def surface(address):
        p, a, b = address
        return doc[p][a:b]

    def adjacent(i, j):
        return text[offsets[i][0] : offsets[j - 1][1]].strip()

    hits = list(propose(parts))
    # 同一句里两次出现 size，前一次用作比较对象，后一次用于分组。两个地址都保留。
    assert len({h["pair"] for h in hits}) == 3
    assert [ids(h["match"]) for h in hits if h["lemma"] == "size"] == [(775,), (792,)]
    for by_paragraph, expected in ((False, 43), (True, 23)):
        ((where, handles),) = cross_roles(parts, by_paragraph)
        assert where == expected
        assert {k: [(ids(x), ids(y)) for x, y in v] for k, v in handles.items()} == {
            ("of", "size"): [((774,), (775,))],
            ("for", "combination"): [((776,), (778,))],
            ("of", "combination"): [((787,), (789,))],
            ("for", "size"): [((790,), (792,))],
        }
    assert [(h["verb"][0], h["match"][0], h["lemma"]) for h in hits] == [
        (10, 23, "size"),
        (10, 23, "size"),
        (21, 26, "variable"),
        (26, 23, "set"),
    ]
    (selected,) = [h for h in hits if h["adv"]]
    assert selected["pair"] == (39, 49)
    assert [
        surface(x)
        for x in (
            *selected["adv"],
            selected["verb"],
            selected["left"],
            selected["noun"],
        )
    ] == ["not", "used", "by", "variables"]
    assert [
        ids(x)
        for x in (
            *selected["adv"],
            selected["verb"],
            selected["left"],
            selected["noun"],
            selected["match"],
        )
    ] == [(721,), (722,), (724,), (725,), (917,)]
    assert [ids(x) for x in selected["nums"]] == [(897,), (903,), (930, 931)]
    assert [surface(x) for x in selected["nums"]] == ["twenty", "three", "16"]
    assert adjacent(112, 117) == "3x2x2"
    assert adjacent(707, 709) == "simple argument"
    assert adjacent(724, 726) == adjacent(916, 918) == "by variables"
    assert adjacent(799, 804) == "all simple main-effect comparisons"
    assert adjacent(853, 858) == "combine is set to TRUE"
    assert adjacent(884, 896) == "If we re-run this same call with […] or omitted,"
    obj = load("local.json.gz")
    first = obj["candidates"][obj["ranks"]["text"][0]]
    assert first["pair"] == [48, 59] and first["first"] == [[52, 1], [52, 4]]
    a, b = [obj["frames"][i] for i in first["pair"]]
    assert (a["sentence"], b["sentence"]) == selected["pair"]
    assert obj["candidates"][10]["pair"] == [52, 53]
    assert [text[slice(*x)] for x in a["unresolved"]] == ["not"]
    assert [n["value"] for n in b["nums"]] == ["16"]
    print(
        "旧首组 48、59。事后按句法提议 3 对句子、4 对词位，1 对带谓词状语，定位到 721 及后面的三个数。"
    )


def variants(doc, parts, tokenizer, udpipe):
    # 两种主张各有两种措辞。另查一份缩写换名和一份弱化限定，不假定两者都保义。
    substitutions = [
        f"{a} used as {b} variables"
        for a, b in product(("not", "actually"), ("by", "primary"))
    ] + ["not used as grouping factors", "not always used as by variables"]
    old = substitutions[0]
    assert doc[21].count(old) == 1
    texts = [doc[21].replace(old, s) for s in substitutions]
    if tokenizer:
        from tokenizers import Tokenizer

        read(tokenizer, TOK)
        enc = Tokenizer.from_file(str(tokenizer))
        base = load("tokens.json.gz")["ids"]
        for i, para in enumerate(texts[:4]):
            x = "\n".join(doc[:21] + [para] + doc[22:])
            ids = enc.encode(x, add_special_tokens=False).ids
            delta = tuple(
                k for k, (u, v) in enumerate(zip(base, ids, strict=True)) if u != v
            )
            assert len(ids) == 1103 and delta == ((), (724,), (721,), (721, 724))[i]
            assert (ids[721], ids[724]) == ((524, 3404)[i // 2], (539, 5839)[i % 2])
        print("四种措辞各 1103 枚，只动 721、724。")
    if udpipe:
        lead, both = doc[23].split(": ")
        a, b = both.removesuffix(".").split("; and ")
        edits = [
            both,
            b + "; and " + a + ".",
            a + ". " + b.capitalize() + ".",
            a + "; and " + a + ".",
            a + "; and " + b.replace("for each size", "for each car size") + ".",
            a.replace("for each", "within each") + "; and " + b + ".",
        ]
        parsed = parse(texts + [lead + ": " + e for e in edits], udpipe)
        out = []
        for i in range(len(texts)):
            repl = [dict(p=21, words=r["words"]) for r in parsed if r["p"] == i]
            if i == 0:
                assert repl == [p for p in parts if p["p"] == 21]
            combined = (
                [p for p in parts if p["p"] < 21]
                + repl
                + [p for p in parts if p["p"] > 21]
            )
            matches = [
                r
                for r in propose(combined)
                if r["verb"][0] == 21 and r["match"][0] == 26 and r["adv"]
            ]
            out.append(len(matches))
            if i < 4:
                (h,) = matches

                def get(pos):
                    return texts[i][slice(*pos[1:])]

                assert (get(h["adv"][0]), get(h["left"])) == tuple(
                    substitutions[i].split()[j] for j in (0, 3)
                )
        assert out == [1, 1, 1, 1, 0, 0]
        print("同段六种写法，带谓词状语的对应数", out)
        checks = []
        for i in range(len(edits)):
            portion = [r for r in parsed if r["p"] == i + len(texts)]
            if i == 0:
                assert [r["words"] for r in portion] == [
                    r["words"] for r in parts if r["p"] == 23
                ]
            checks.append(
                tuple(len(list(cross_roles(portion, p))) for p in (False, True))
            )
        assert checks == [(1, 1), (1, 1), (0, 1), (0, 0), (1, 1), (0, 0)]
        print("六种搭配的 (句内,段内) 查询数", checks)


def shape(levels, fixed, pairwise=False):
    """给各维水平数以及分组固定的维度，返回分表数与行数。"""
    n = prod(levels)
    groups = prod(levels[i] for i in fixed)
    m = n // groups
    return groups, groups * (m * (m - 1) // 2 if pairwise else m - 1)


def grid():
    counts = (3, 2, 2)
    all_ = frozenset(range(3))
    single = tuple(frozenset({i}) for i in range(3))
    opposite = tuple(all_ - s for s in single)
    listed = (single[0], opposite[0])
    assert Counter(listed) == Counter(all_ - s for s in listed)
    assert [shape(counts, all_ - s, True) for s in listed] == [(4, 12), (3, 18)]
    assert [shape(counts, s, True) for s in listed] == [(3, 18), (4, 12)]
    assert [shape(counts, s) for s in opposite] == [(4, 8), (6, 6), (6, 6)]
    assert [shape(counts, s) for s in single] == [(3, 9), (2, 10), (2, 10)]
    outcomes = Counter()
    for flags in product((0, 1), repeat=3):
        g = tuple((opposite, single)[v][i] for i, v in enumerate(flags))
        outcomes[tuple(map(sum, zip(*(shape(counts, s) for s in g))))] += 1
    assert outcomes == {
        (16, 20): 1,
        (15, 21): 1,
        (12, 24): 2,
        (11, 25): 2,
        (8, 28): 1,
        (7, 29): 1,
    }
    assert shape((4, 2, 2), {0}) == shape((4, 2, 2), {1, 2}) == (4, 12)
    # 隐去参数身份，允许任意非空比较集合，且三次调用可重复。仅以合计数核对。
    choices = [frozenset(s) for r in range(3) for s in combinations(range(3), r)]
    same = [
        g
        for g in product(choices, repeat=3)
        if sum(shape(counts, s)[0] for s in g) == 16
    ]
    assert len(same) == 12
    assert {tuple(sorted(shape(counts, s)[0] for s in g)) for g in same} == {(4, 6, 6)}
    assert sum(Counter(g) == Counter(opposite) for g in same) == 6
    # 实际输出表的每行，三个因素中一个由点占位。核对具体比较及其两个固定值。
    rec = load("verify.json.gz")["rows"]
    assert rec[34][1] == "noise.emm <- emmeans(noise.lm, ~ size * side * type)"
    assert rec[35][1] == 'pairs(noise.emm, simple = "size")'
    assert rec[36][1] == 'pairs(noise.emm, by = c("side", "type"))'
    assert rec[38][1].count("(") == rec[38][1].count(")") + 1
    assert (
        rec[41][1] == 'simple = "each"'
        and rec[42][1] == 'simple = list("size", "side", "type")'
    )
    assert (
        rec[46][1]
        == 'contrast(noise.emm, "consec", simple = "each", combine = TRUE, adjust = "mvt")'
    )
    assert rec[48][1] == "combine = FALSE" and "16 different tables" in rec[49][1]
    table = rec[47][1]
    assert "mvt method for 20 tests" in table
    cells = Counter()
    for line in table.splitlines():
        fields = line.removeprefix("##").split()
        if fields and fields[0] in {"L", "R", "."}:
            cells[tuple(fields[:6])] += 1
    expected = Counter()
    for z, t in product("LR", ("Std", "Octel")):
        for left, right in (("M", "S"), ("L", "M")):
            expected[z, t, ".", left, "-", right] += 1
    for s in "SML":
        for t in ("Std", "Octel"):
            expected[".", t, s, "R", "-", "L"] += 1
        for z in "LR":
            expected[z, ".", s, "Octel", "-", "Std"] += 1
    assert cells == expected and sum(cells.values()) == 20
    assert len({k[:3] for k in cells}) == 16
    print("已核 20 行的比较与分组标签。八种取法的 (表数,行数) 及重数", dict(outcomes))
    print(
        "给出三次调用，隐去参数且允许重复。16 表对应 12 份有序方案，6 份确实各比一维一次。"
    )


def check_order():
    """手算例与边界。检查所提名单的最小核查数和按固定顺序恢复的实际停止位置。"""
    for a, b in ((1, 1), (1, 4), (2, 2), (2, 3)):
        n = a + b
        choices = [frozenset(c) for c in combinations(range(n), a)]
        target = choices[0]
        assert len(choices) == comb(n, a)
        first = next(
            k
            for k in range(n + 1)
            if any(
                sum(
                    (candidate & set(indices)) == (target & set(indices))
                    for candidate in choices
                )
                == 1
                for indices in combinations(range(n), k)
            )
        )
        assert first == min(a, b)
        counts = []
        for p in choices:
            # 直接按逐处答复筛完备读法，只有一个可能才停。
            pool = choices
            for i in range(n):
                pool = [q for q in pool if (i in p) == (i in q)]
                if len(pool) == 1:
                    counts.append(i + 1)
                    break
            tail = list(
                takewhile(lambda j: (j in p) == (n - 1 in p), reversed(range(n)))
            )
            assert counts[-1] == n - len(tail)
        assert len(counts) == len(choices)
        assert min(counts) == min(a, b) and max(counts) == n - 1
        assert Fraction(sum(counts), len(counts)) == n - Fraction(a, b + 1) - Fraction(
            b, a + 1
        )
        if (a, b) == (1, 4):
            assert counts == [1, 2, 3, 4, 4]
    print("逐项核对与直接筛选相符。一甲四乙时所需次数为 1、2、3、4、4。")


def source(path):
    read(path, ARCHIVE)
    with tarfile.open(path, "r:gz") as tar:

        def lines(name):
            raw = tar.extractfile("emmeans/" + name).read()
            assert sha256(raw).hexdigest() == SOURCES[name]
            return raw.decode().splitlines()

        rmd = lines("vignettes/interactions.Rmd")
        code = lines("R/contrast.R")
        methods = lines("R/emm-contr.R")
    assert "*not* used as" in rmd[115]
    assert load("verify.json.gz")["rows"][46][1] == rmd[134]
    assert "combine = FALSE" in rmd[137] and "16 different tables" in rmd[140]
    for i, x in [
        (208, "combine = FALSE"),
        (301, ".find.by.rows(args, by)"),
        (551, "lapply(simple,"),
        (555, "do.call(rbind.emmGrid, result)"),
        (559, "as.list(names(object@levels))"),
        (563, "by = setdiff(facs, simple)"),
        (565, "contrast.emmGrid(object, ..., by = by)"),
    ]:
        assert x in code[i - 1]
    assert "for (i in seq_len(k-1))" in methods[421]
    assert "con[i] = -sgn" in methods[423] and "con[i+1] = sgn" in methods[424]
    print("已核包内原文、默认参数、逐项展开、取补集和相邻对比。未运行 R。")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("keep assertions")
    cli = argparse.ArgumentParser(description=__doc__)
    for opt in ("tokenizer", "package", "udpipe"):
        cli.add_argument("--" + opt, type=Path)
    args = cli.parse_args()
    frozen()
    paragraphs = load("text.json")["text"]
    parts = load("local.json.gz")["parts"]
    locate(paragraphs, parts)
    variants(paragraphs, parts, args.tokenizer, args.udpipe)
    grid()
    check_order()
    if args.package:
        source(args.package)
