"""caret 的局部证据和两次保序删列。只静态读旧包，不运行外部代码。
python -B -X utf8 check_caret_alignment.py paper.pdf 1823 [--tok tokenizer.json]
"""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from itertools import combinations, product
from math import comb, sqrt
from pathlib import Path
import re
import tarfile
from unicodedata import normalize

import fitz

from propose_caret import PDF

PKG = "542579b995ee22245827ec8cd6af0639c99766caf49459940855e09f81930f38"
TOKEN = "fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927"


def verify_code(path):
    assert sha256(path.read_bytes()).hexdigest() == PKG
    tests = {
        "findCorrelation": {
            8: "abs(x)",
            13: "na.rm = TRUE",
            17: "averageCorr",
            19: "originalOrder",
            33: "if(abs(x[i,j]) > cutoff)",
            35: "mean(x[i, -i]) > mean(x[-j, j])",
            48: "newOrder[deletecol]",
        },
        "preProcess": {
            4: '"center", "scale"',
            10: "if(any(scaleValue == 0))",
            47: "colnames(newdata)",
            52: "names(object$mean) %in% dataNames",
            60: "stop(",
            84: "sweep(x, 2, object$mean",
            85: "sweep(x, 2, object$std",
        },
        "nearZeroVar": {
            1: "freqCut = 95/5, uniqueCut = 10",
            18: "100*length(unique",
            32: "| zeroVar",
        },
        "train.default": {
            9: 'ifelse(is.factor(y), "Accuracy", "RMSE")',
            10: 'ifelse(metric == "RMSE", FALSE, TRUE)',
            228: "trControl$selectionFunction",
            236: "performance[bestIter",
            275: "bestTune",
        },
        "trainControl": {9: 'selectionFunction = "best"'},
        "selection": {112: "best <- function", 115: "which.max(x[,metric])"},
    }
    with tarfile.open(path, "r:gz") as ar:
        assert "Version: 3.45" in ar.extractfile("caret/DESCRIPTION").read().decode(
            "latin1"
        )
        for f, tests_at in tests.items():
            raw = ar.extractfile("caret/R/" + f + ".R").read()
            lines = raw.decode("latin1").splitlines()
            assert all(w in lines[j - 1] for j, w in tests_at.items()), f
            print(f, len(raw), sha256(raw).hexdigest()[:16], list(tests_at))


def pages(pdf):
    assert sha256(pdf.read_bytes()).hexdigest() == PDF
    with fitz.open(pdf) as doc:
        return [" ".join(normalize("NFKC", page.get_text()).split()) for page in doc]


def evidence(text, token=None):
    for i, s in [
        (2, "1,579 predic- tors"),
        (3, "three descriptors to have a single unique value in the training set"),
        (5, "[1] 1576"),
        (5, "cor(trainDescr)"),
        (5, "testDescr[, -highCorr]"),
        (5, "[1] 650"),
        (5, "926 descriptors"),
        (7, "3252 samples"),
        (13, "[1] 1083"),
    ]:
        assert s in text[i - 1], s
    tab = (
        re.search(r"Selected (.*) Accuracy was used", text[7])[1]
        .replace(" *", "")
        .split()
    )
    assert len(tab) == 30
    vals = [list(map(float, tab[j : j + 6])) for j in range(0, 30, 6)]
    assert [r[1] for r in vals] == [0.1, 1.0, 10.0, 100.0, 1000.0]
    orders = [sorted(range(5), key=lambda r: -vals[r][k]) for k in (2, 3)]
    print("表两列名次", orders)
    assert orders[0] == orders[1] == [2, 1, 3, 4, 0]
    assert round(2400 / 4335, 7) == 0.5536332 and round(1800 / 3252, 7) == 0.5535055
    assert not (abs(round(0.5536332 * 4337) - 0.5536332 * 4337) <= 0.00000005 * 4337)
    if token is None:
        return
    from tokenizers import Tokenizer

    assert sha256(token.read_bytes()).hexdigest() == TOKEN
    tokenizer = Tokenizer.from_file(str(token))

    def enc(s):
        return tokenizer.encode(s, add_special_tokens=False)

    for n, x, y, j in [
        (2, "1,579 predic- tors", "1,578 predic- tors", 519),
        (3, "only to evaluate", "also to evaluate", 140),
        (3, "three descriptors", "four descriptors", 546),
        (
            3,
            "a single unique value in the training set",
            "a single unique value in the test set",
            556,
        ),
        (5, "[1] 1576", "[1] 1575", 178),
    ]:
        s = text[n - 1]
        assert s.count(x) == 1
        a = enc(s)
        b = enc(s.replace(x, y))
        assert [
            k for k, (u, v) in enumerate(zip(a.ids, b.ids, strict=True)) if u != v
        ] == [j]
        print(n, j, x, "=>", y, a.offsets[j], a.ids[j], b.ids[j])


def keep(order, reject):
    return tuple(w for w in order if w not in reject)


def seen(order, reject, idx):
    mid = keep(order, reject)
    return tuple(mid[i] for i in idx)


def gaps(order, final):
    g = 0
    result = {}
    for x in order:
        if x in final:
            g += 1
        else:
            result[x] = g
    return result


def passes(order, a, second):
    mid = keep(order, a)
    idx = [j for j, v in enumerate(mid) if v not in second]
    final = seen(order, a, idx)
    loc = gaps(order, final)
    c = Counter(loc[v] for v in a)
    d = Counter(loc[v] for v in second)
    count = 1
    for i, k in c.items():
        count *= comb(k + d[i], k)
    losers = [
        set(b)
        for b in combinations(order, len(a))
        if set(b) != a and seen(order, b, idx) == final
    ]
    assert len(losers) == count - 1
    return mid, idx, final, loc, losers


def movable(order, a, second):
    """只用于固定的极小反例。枚举早删各项可放的空隙，独立按原位置读出。"""
    mid, idx, final, start, losers = passes(order, a, second)
    early = sorted(a)
    later_gaps = {start[t] for t in second}

    def cycle(edges):
        rem = set(edges)
        while rem:
            next_rem = {(i, j) for i, j in rem if j in {u for u, v in rem}}
            if next_rem == rem:
                return True
            rem = next_rem
        return False

    results = []
    for post in product(range(len(final) + 1), repeat=len(a)):
        after = []
        for i in range(len(final) + 1):
            after.extend(k for k, j in zip(early, post, strict=True) if j == i)
            after.extend(x for x in mid if start.get(x) == i)
            if i < len(final):
                after.append(final[i])
        assert keep(after, a) == mid
        edges = [
            (start[k], j)
            for k, j in zip(early, post, strict=True)
            if start[k] in later_gaps
        ]
        left = [b for b in losers if seen(after, b, idx) == final]
        assert bool(left) == cycle(edges)
        results.append((post, left))
    print(
        "原序、末序、错解数、单次可排净的分配数、总分配数",
        order,
        final,
        len(losers),
        sum(not q[1] for q in results),
        len(results),
    )
    return results


def construction():
    # 四列均为一般数值。B=4C+D，C 与 D 垂直。
    train = dict(A=(0, 0, 0), B=(5, -3, -2), C=(1, -1, 0), D=(1, 1, -2))
    test = dict(A=(1, 2), B=(0, 0), C=(3, 5), D=(6, 8))

    def constants(x):
        return {t for t, v in x.items() if len(set(v)) == 1}

    def corr(i, j):
        a, b = train[i], train[j]
        assert sum(a) == sum(b) == 0
        return sum(x * y for x, y in zip(a, b, strict=True)) / sqrt(
            sum(x * x for x in a) * sum(y * y for y in b)
        )

    ca, cb = constants(train), constants(test)
    assert ca == {"A"} and cb == {"B"}
    assert corr("B", "C") > 0.9 > corr("B", "D") > corr("C", "D") == 0
    for order in ("ABCD", "BCAD"):
        h = keep(order, ca)
        idx = [j for j, col in enumerate(h) if col != "B"]
        legitimate, wrong = seen(order, ca, idx), seen(order, cb, idx)
        assert h == tuple("BCD") and legitimate == tuple("CD")
        assert wrong == tuple("CD" if order == "ABCD" else "AD")
        print(order, "预期和竞争读法", legitimate, wrong)
    assert movable("ABCD", ca, cb)[1][1] == []
    # 两个空隙均可互换时，单独换哪个都能区分，一起换却仍可隐藏。
    both = movable("ABKUV", {"A", "U"}, {"B", "V"})
    assert all(left for post, left in both)
    assert not set(map(frozenset, both[0][1])) & set(map(frozenset, both[-1][1]))
    assert both[2][0] == (1, 0) and both[2][1] == [{"B", "V"}]
    assert both[0][1] == [{"B", "U"}] and both[-1][1] == [{"A", "V"}]
    print("只据数目给出的上界", comb(929, 3))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("package", type=Path)
    parser.add_argument("--tok", type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit("保留断言")
    verify_code(args.package)
    evidence(pages(args.pdf), args.tok)
    construction()
