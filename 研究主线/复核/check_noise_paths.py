"""静态复核正文、调用与数值信息的区别。不给提议程序新增输入，不运行 R。"""

import argparse
from fractions import Fraction as F
from hashlib import sha256
from math import isqrt
from pathlib import Path
import tarfile

from check_pair_attempt import ARCHIVE, frozen, load, read
from check_noise_data import GRID, anova, margins, original, quantities
from check_noise_roles import edited, point

SOURCES = {
    "vignettes/interactions.Rmd": "571a9b4d5cd0b70920a6434d03e8d616a174313b26c554d4f4358ff48b444e0f",
    "R/emmeans.R": "1f7dd64d4fb1a64f99c2f7808835fef0cdf3ccceb1141c705468e0ab8e76f7bc",
    "R/contrast.R": "28220ffeeb54f91f7d26b19e727865fb527361731c2bb370b522a44946f48ca3",
    "R/emm-contr.R": "95b3bd591fd864d3abc20103f11239449c6f1535faa412ba0c429b1aa1d430e0",
}


def calls(package):
    rows = load("verify.json.gz")["rows"]
    selected = {
        25: (86, "emm_s.t <- emmeans(noise.lm, pairwise ~ size | type)"),
        53: (152, 'contrast(emm_s.t[[1]], "poly")'),
        56: (
            157,
            'IC_st <- contrast(emm_s.t[[1]], interaction = c("poly", "consec"), by = NULL)',
        ),
        60: (168, "coef(IC_st)"),
    }
    for k, (_, call) in selected.items():
        assert (
            rows[k][0] == "record"
            and rows[k][1].splitlines()[0].split("#")[0].strip() == call
        )
    text = "\n".join(load("text.json")["text"])
    offsets = load("tokens.json.gz")["offsets"]
    for i, j, phrase in (
        (980, 982, "compare them"),
        (987, 989, "those contrasts"),
        (994, 996, "these contrasts"),
        (1011, 1012, "[…]"),
        (1048, 1049, "greater"),
        (1056, 1061, "Both quadratic trends are negative"),
        (1062, 1063, "so"),
        (1077, 1083, "as is seen in the plot"),
    ):
        assert text[offsets[i][0] : offsets[j - 1][1]].strip() == phrase
    assert rows[58] == ["inline", "by = NULL"]
    print("已核文字地址和四条调用。打印的对比、再次调用、读取系数分列。")
    if not package:
        return
    read(package, ARCHIVE)
    with tarfile.open(package, "r:gz") as tar:
        files = {}
        for name, digest in SOURCES.items():
            raw = tar.extractfile("emmeans/" + name).read()
            assert sha256(raw).hexdigest() == digest
            files[name] = raw.decode().splitlines()
    vignette, emmeans, contrast, methods = files.values()
    for line, call in selected.values():
        assert vignette[line - 1].split("#")[0].strip() == call
    assert "independence assumption" in vignette[45]
    assert "I have my doubts" in vignette[46]
    assert "comparison of two contrasts" in vignette[169]
    assert "facs = union(specs, by)" in emmeans[346]
    assert "levs[[f]] = RG@levels[[f]]" in emmeans[459]
    assert "result@levels = levs" in emmeans[523]
    assert "emmeans = result, contrasts = ctrs" in emmeans[553]
    assert "vars = names(object@levels)" in contrast[235]
    assert "for (i in k:1)" in contrast[258]
    assert "interaction[[i]], by = vars[-pos]" in contrast[264]
    assert "tcm = object@misc$con.coef %*% tcm" in contrast[269]
    assert "object@misc$con.coef = tcm" in contrast[277]
    assert "cc <- object@misc$con.coef" in contrast[607]
    assert "poly(seq_len(k)" in methods[236]
    assert "con[i] = -sgn" in methods[423] and "con[i+1] = sgn" in methods[424]
    print("已对照固定源码四个文件。仅核通常分支的静态依据，没有执行包。")


def uv(rows):
    means = margins(rows, (0, 1))
    a, b = (tuple(means[s, t] for s in "SML") for t in ("Std", "Octel"))

    def transform(x):
        small, middle, large = x
        return large - small, small - 2 * middle + large

    def subtract(x, y):
        return tuple(u - v for u, v in zip(x, y, strict=True))

    u = (transform(a), transform(b))
    v = subtract(b, a)
    out = transform(v)
    assert out == subtract(u[1], u[0]) == quantities(rows)[3][2:]
    return u, v, out


def alternate(src):
    # 每项除以 2。小、中、大，按标准左、标准右、Octel 左、Octel 右。
    doubled = [
        (166, 166, 167),
        (162, 163, 163),
        (168, 169, 169),
        (167, 168, 168),
        (168, 169, 171),
        (167, 167, 169),
        (167, 168, 169),
        (168, 168, 168),
        (152, 152, 152),
        (156, 157, 157),
        (156, 157, 157),
        (158, 159, 159),
    ]
    other = {
        k: tuple(F(v, 2) for v in row) for k, row in zip(GRID, doubled, strict=True)
    }
    for key in GRID:
        assert (sum(other[key]) - sum(src[key])) / 3 == (
            -F(1, 3) if key[1] == "Std" else F(11, 6)
        )
    return other


def crossed(src):
    states = {}
    for i, rows in enumerate((src, alternate(src))):
        for j in (0, 1):
            data = edited(rows, swap=j, reflect=j)
            assert anova(data) == anova(src)
            assert (min(map(min, data.values())), max(map(max, data.values()))) == (
                76,
                F(171, 2),
            )
            u, v, out = uv(data)
            assert out == (F(-1, 6), 4)
            assert (
                v
                == (
                    (-F(1, 3), -F(29, 12), -F(1, 2)),
                    (F(11, 6), -F(1, 4), F(5, 3)),
                )[i]
            )
            assert (
                tuple(x[1] for x in u)
                == ((-F(109, 12), -F(61, 12)), (F(61, 12), F(109, 12)))[j]
            )
            p = point(data)
            assert p["D"] and p["down"] == p["absolute"] == p["N"] == (j == 0)
            states[u, v] = (p["N"], v[0] > 0)
    assert len({u for u, v in states}) == len({v for u, v in states}) == 2
    assert len(states) == len(set(states.values())) == 4
    print(
        "保持整张方差表、半单位步长和实际范围。两组中间量四种组合均实现，两个交互估计不变。"
    )


def signature(rows):
    p = point(rows)
    gap = p["B"] - p["A"]
    t = (p["A"] + p["B"]) / 2
    assert gap == 4
    bits = tuple(int(p[k]) for k in ("N", "absolute", "down"))
    assert bits == tuple(int(t < threshold) for threshold in (-2, 0, 2))
    return t, bits


def precision(src):
    # 只固定逐尺寸两类之差与除尺寸主效应外的方差表。允许版本包括原表。
    ss = anova(src)
    v = uv(src)[1]
    out = []
    for shift in [(0, 0, 0), (0, 0, F(11, 2)), (0, -4, 0), (0, -5, 0)]:
        r = edited(src, shift)
        assert uv(r)[1] == v
        assert all(z == ss[k] for k, z in anova(r).items() if k != "size")
        out.append(signature(r))
    assert out == [
        (-F(85, 12), (1, 1, 1)),
        (-F(19, 12), (0, 1, 1)),
        (F(11, 12), (0, 0, 1)),
        (F(35, 12), (0, 0, 0)),
    ]
    # 恢复尺寸平方和。总均值差是 1/24 的整数倍。平方和乘 72 是整数。
    raw = load("数值复算/tables.json")
    A = F(
        next(r.split()[3] for r in raw["13"].splitlines() if r.startswith("## size "))
    )
    delta = F(
        next(
            r.split()[5]
            for r in raw["57"].splitlines()
            if r.startswith("##  quadratic ")
        )
    )
    assert A == F("260.514") and delta == 4
    err = F(1, 2000)
    n = round(72 * A)
    assert n == 18757 and abs(72 * A - n) <= 72 * err < F(1, 2)
    assert ss["size"][1] * 72 == n and 12 * err < F(1, 2)
    # 列出和的绝对值。这里是外界，不保证每个值都能实现为全表。
    candidates = []
    for x in range(isqrt(4 * n) + 1):
        y = isqrt((4 * n - x * x) // 3)
        if x * x + 3 * y * y == 4 * n and (x + y) % 2 == 0:
            candidates.append((x, y))
    assert candidates == [(101, 147), (170, 124), (271, 23)]
    assert all(F(x, 24) > 2 for x, y in candidates)
    assert {signature(r)[1] for r in [src, edited(src, swap=True, reflect=True)]} == {
        (1, 1, 1),
        (0, 0, 0),
    }
    print("固定三项滤芯差，放开尺寸平方和有四种回答", out)
    print("加回印刷的尺寸平方和后只余两种。整数必要条件", candidates)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("keep assertions")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--package", type=Path)
    frozen()
    calls(ap.parse_args().package)
    sample = original()
    crossed(sample)
    precision(sample)
