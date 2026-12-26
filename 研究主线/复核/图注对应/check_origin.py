"""两段原文、句法候选、图注与图形坐标。均为已读开发材料。"""

import sys
from fractions import Fraction
from itertools import product
from pathlib import Path

from tokenizers import Tokenizer

from caption_cases import cases

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from check_fine_graph import calibrate, column, coords, dense_bands, pixels, table  # noqa: E402
from check_hu import checked  # noqa: E402
from propose_two_uses import parse  # noqa: E402


def triples(words):
    """某名词的修饰项又接一个并列名词。只取名词作中心，保留形容词。"""
    for c in words:
        if c[5] != "conj" or c[3] != "NOUN" or c[4] == 0:
            continue
        b = words[c[4] - 1]
        if b[5] != "nmod" or b[3] != "NOUN" or b[4] == 0:
            continue
        a = words[b[4] - 1]
        if a[3] == "NOUN":

            def label(w):
                mods = [
                    j[2] for j in words if j[5] == "amod" and j[4] == words.index(w) + 1
                ]
                return tuple(mods + [w[2]])

            yield label(a), b[2], label(c)


def markers(words, phrase, dest):
    """一段连续词形后四词内的介词，后面仍能找到同名对象。"""
    seq = [w[2] for w in words]
    n = len(phrase)
    for i in range(len(seq) - n + 1):
        if tuple(seq[i : i + n]) != phrase:
            continue
        for j in range(i + n, min(i + n + 4, len(seq))):
            if words[j][3] == "ADP" and dest in seq[j + 1 :]:
                yield seq[j]


def support(ts, parts):
    out = []
    for a, b, c in ts:
        for i, x in enumerate(parts):
            for j, y in enumerate(parts):
                if i == j:
                    continue
                left = set(markers(x, a, b))
                right = set(markers(y, c, b))
                if left & right:
                    out.append((a, b, c, i, j, sorted(left & right)))
    return out


def syntax(page, other, material, model):
    claim = page[page.index("To strengthen") : page.index(" In the test group")]
    moved = claim.replace("To strengthen this observation, the", "The").replace(
        " (see Figure 2).", " to strengthen this observation (see Figure 2)."
    )
    social = other[other.index("This social norm") : other.index(" After all")]
    assert (
        social
        == "This social norm by itself is not sufficient to explain the observed behavior."
    )
    sentences = [
        claim,
        moved,
        claim.replace("were compared", "were not compared"),
        "The critics claim that " + claim[0].lower() + claim[1:],
        "We compared the medians of the two groups as well as the extreme values of delay to strengthen this observation.",
        social,
        social.replace("is not sufficient", "is sufficient"),
        social.replace(
            "This social norm by itself is", "By itself, this social norm is"
        ),
    ]
    chosen = [0, 1, 4, 8]
    texts = sentences + [material[i][1].split("Figure 2.—")[1] for i in chosen]
    group = [[] for _ in texts]
    for s in parse(texts, model):
        group[s["p"]].append(s["words"])
    assert [len(w) for w in group] == [1] * len(sentences) + [2] * len(chosen)
    ts = list(triples(group[0][0]))
    assert ts == [
        (("median",), "group", ("extreme", "value")),
        (("extreme", "value"), "minimum", ("maximum",)),
    ]
    print("句法提出的三项", ts)
    hits = [support(ts, w) for w in group[len(sentences) :]]
    assert hits == [
        [(*ts[0], 0, 1, ["for"])],
        [(*ts[0], 0, 1, ["for"])],
        [],
        [(*ts[0], 0, 1, ["for"])],
    ]
    print("原图注、换组名、换介词、加否定的候选数", list(map(len, hits)))
    for ix, expected in enumerate(
        [
            ("compare", "advcl"),
            ("compare", "xcomp"),
            ("compare", "advcl"),
            ("claim", "xcomp"),
            ("value", "acl"),
        ]
    ):
        words = group[ix][0]
        (row,) = [w for w in words if w[2] == "strengthen"]
        actual = (words[row[4] - 1][2], row[5])
        assert actual == expected
        print("strengthen", ix, actual)
    for ix in (5, 6, 7):
        words = group[ix][0]
        (it,) = [w for w in words if w[2] == "itself"]
        assert (words[it[4] - 1][2], it[5]) == (
            ("sufficient", "obl") if ix == 7 else ("norm", "nmod")
        )
        assert any(
            w[2] == "not" and words[w[4] - 1][2] == "sufficient" for w in words
        ) == (ix != 6)
    print("itself 后置时接 norm，前置时接 sufficient。")


def anchor(path, sizes, weekly):
    p = pixels(path)
    axis = calibrate(p)
    i = 8
    w = [u[i] for u in weekly]
    assert column(i) == 613
    for cut in (0.85, 0.9, 0.95):
        assert dense_bands(p, i, cut)[0] == 99
    for n in (28, 38):
        ns = sizes[:5] + [n] + sizes[6:]
        rates = [Fraction(v, 5 * m) for v, m in zip(w, ns, strict=True)]
        assert rates.index(max(rates[:6])) == 4 and rates[4] == Fraction(35, 165)
        assert rates.index(max(rates[6:]), 6) == 9 and rates[9] == Fraction(15, 160)
        top = coords(ns[:6], w[:6], axis)[0]
        ctrl = coords(ns[6:], w[6:], axis)[0]
        assert abs(top - 99) < 2 and ctrl - 99 > 270
        print("第9周 处理和对照最高点", n, top, ctrl)
    # 不只挑第 9 周。两种分母预测的最大值不变、两组可分时全查。
    stable = []
    for i, w in enumerate(zip(*weekly, strict=True)):
        a, b = [coords(sizes[:5] + [n], w[:6], axis)[0] for n in (28, 38)]
        c = coords(sizes[6:], w[6:], axis)[0]
        if abs(a - b) < 1e-8 and abs(a - c) > 6:
            obs = dense_bands(p, i, 0.9)
            stable.append(
                (
                    i + 1,
                    abs(a - obs[0]) if obs else float("inf"),
                    abs(c - obs[0]) if obs else float("inf"),
                )
            )
    print(
        "事后两种分母稳定且两组相隔超过6像素的周",
        len(stable),
        "处理最大误差",
        max(x[1] for x in stable),
        "对照最小误差",
        min(x[2] for x in stable),
    )
    assert {w for w, _, _ in stable} == set(range(1, 21)) - {3, 10}
    assert all(d < 3 < e for _, d, e in stable)


def main(pdf, model, tok):
    pg, ns, ws = table(pdf)
    page = pg[6]
    material = cases(pdf)
    assert material[0][1] in page
    enc = Tokenizer.from_file(str(checked(tok, 2)))
    texts = [page.replace(material[0][1], x[1]) for x in material[:4]]
    rows = [enc.encode(s, add_special_tokens=False).ids for s in texts]
    assert all(
        len(v) == 191 and enc.decode(v) == text
        for v, text in zip(rows, texts, strict=True)
    )
    assert [
        p for p, col in enumerate(zip(*rows, strict=True)) if len(set(col)) > 1
    ] == [43, 46, 53, 56]
    assert all(enc.decode([v[59]]).strip() == "respectively" for v in rows)
    assert enc.decode(rows[0][106:110]).strip() == "To strengthen this observation"
    for (a, b), (_, _, _, pairs, _) in zip(
        product((0, 1), repeat=2), material[:4], strict=True
    ):
        assert (dict(pairs)["diamonds"] == "test") == (a == b)
    syntax(page, pg[13], material, model)
    anchor(pdf, ns, ws)


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 4:
        raise SystemExit(
            "python -B -X utf8 check_origin.py 论文.pdf 模型.udpipe tokenizer.json"
        )
    main(*map(Path, sys.argv[1:]))
