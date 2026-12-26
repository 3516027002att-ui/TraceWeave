"""emmeans 2.0.5 的 36 条原记录，只解固定 SHA256 版本。以分数重算，不执行外来 R 代码。"""

import gzip
import re
import struct
from collections import defaultdict
from fractions import Fraction as F
from itertools import combinations, product
import json

from check_pair_attempt import DATA, ROOT, frozen, load, read

REPL = ROOT / "数值复算"
LEVELS = ("SML", ("Std", "Octel"), "LR")
GRID = list(product(*LEVELS))
REP = {
    "verify_tables.py": "3b8e9d36b542f416b7e48c4f3c15cb1b8310673421318c386cc75aa247da404e",
    "tables.json": "8262950d34ac376b4e5ccb54f54bdf6134b19b63d26bd8ae2b377cbbcb5e6cba",
    "result.json": "95dd3d375da218258921bd1291c1f63fa07a7c157976d19ad20e8005d0ca1b1e",
    "second-run.json": "028d051219a20ad8a0398c5f23bf3262bb416ba2b11cfdd1cb95bbbc8a6912c9",
}


def original():
    raw = gzip.decompress(read(REPL / "auto.noise.RData", DATA))
    assert raw.startswith(b"RDX2\nX\n") and len(raw) == 1083
    # 本固定文件中的大端整数向量。逐一验证长度、水平及列名，不加载 R 环境。
    starts = [61, 213, 484, 710]
    assert [raw[k - 8 : k] for k in starts] == [
        struct.pack(">ii", tag, 36) for tag in (13, 781, 781, 781)
    ]

    def names(start, n):
        out = []
        for _ in range(n):
            tag, z = struct.unpack_from(">ii", raw, start)
            assert tag == 262153
            out.append(raw[start + 8 : start + 8 + z].decode())
            start += 8 + z
        return out

    assert names(951, 4) == ["noise", "size", "type", "side"]
    assert [
        names(k, len(level)) for k, level in zip((387, 644, 870), LEVELS, strict=True)
    ] == [list(x) for x in LEVELS]
    cols = [struct.unpack_from(">36i", raw, k) for k in starts]
    rows = defaultdict(list)
    for y, *indices in zip(*cols, strict=True):
        assert y % 5 == 0 and all(
            1 <= i <= len(level) for level, i in zip(LEVELS, indices, strict=True)
        )
        key = tuple(level[i - 1] for level, i in zip(LEVELS, indices, strict=True))
        rows[key].append(F(y, 10))
    assert set(rows) == set(GRID)
    assert all(len(v) == 3 for v in rows.values())
    assert (min(cols[0]), max(cols[0])) == (760, 855)
    return {k: tuple(rows[k]) for k in GRID}


def mean(seq):
    v = list(seq)
    return sum(v, F(0)) / len(v)


def margins(rows, axes):
    data = defaultdict(list)
    for key, ys in rows.items():
        data[tuple(key[i] for i in axes)].extend(ys)
    return {k: mean(x) for k, x in data.items()}


def anova(rows):
    """平衡设计。按子集递推减去严格子集效应，保留各项平方和与自由度。"""
    title = ("size", "type", "side")
    stats = {}
    terms = {}
    for dim in range(4):
        for axes in combinations(range(3), dim):
            m = margins(rows, axes)
            term = {}
            for k in GRID:
                term[k] = m[tuple(k[j] for j in axes)] - sum(
                    t[k] for sub, t in terms.items() if set(sub) < set(axes)
                )
            terms[axes] = term
            if axes:
                ss = 3 * sum(v * v for v in term.values())
                stats[":".join(title[i] for i in axes)] = (2 if 0 in axes else 1, ss)
    residual = sum(sum((v - mean(ys)) ** 2 for v in ys) for ys in rows.values())
    assert sum(q for d, q in stats.values()) + residual == sum(
        (v - terms[()][k]) ** 2 for k, ys in rows.items() for v in ys
    )
    stats["Residuals"] = (24, residual)
    return stats


def diff(row):
    """第一项中减小，第二项中减大，第三项大减小，第四项小减两倍中再加大。"""
    a, b, c = row
    return b - a, b - c, c - a, a - 2 * b + c


def quantities(rows):
    m = margins(rows, (0, 1, 2))
    group = margins(rows, (0, 1))
    cells = {
        (t, z): diff([m[i, t, z] for i in LEVELS[0]]) for t, z in product(*LEVELS[1:])
    }
    q = {t: diff([group[i, t] for i in LEVELS[0]]) for t in LEVELS[1]}
    all_ = margins(rows, (0,))
    pooled = diff([all_[i,] for i in LEVELS[0]])
    gap = tuple(y - x for x, y in zip(q["Std"], q["Octel"], strict=True))
    return cells, q, pooled, gap


def agrees(number, display):
    err = F(1, 2 * 10 ** len(display.partition(".")[2]))
    assert abs(number - F(display)) <= err, (number, display)


def lines(tables, k):
    return [s.removeprefix("##").strip() for s in tables[str(k)].splitlines()]


def verify_printed(rows):
    raw = load("verify.json.gz")["rows"]
    for n, call in {
        12: "noise/10 ~ size * type * side",
        16: "pairwise ~ size)",
        22: "type ~ size | side",
        25: "pairwise ~ size | type",
        46: 'simple = "each"',
        53: 'emm_s.t[[1]], "poly"',
        56: 'interaction = c("poly", "consec"), by = NULL',
        60: "coef(IC_st)",
    }.items():
        assert call in raw[n][1]
    for n, h in REP.items():
        read(REPL / n, h)
    tables = json.loads((REPL / "tables.json").read_bytes())
    assert tables == {str(i): raw[i][1] for i in (13, 18, 28, 47, 54, 57, 61)}
    stats = anova(rows)
    df_e, ss_e = stats["Residuals"]
    assert df_e == 24 and ss_e == F(7, 2)
    seen = set()
    for line in lines(tables, 13):
        fields = line.split()
        if not fields or fields[0] not in stats:
            continue
        name = fields[0]
        seen.add(name)
        deg, ss = stats[name]
        assert deg == int(fields[1])
        agrees(ss, fields[2])
        agrees(ss / deg, fields[3])
        if name != "Residuals":
            agrees((ss / deg) / (ss_e / df_e), fields[4])
    assert seen == set(stats)
    cells, q, pooled, gap = quantities(rows)
    m = margins(rows, (0, 1, 2))
    exact = 0
    for k, axes in [(18, (0,)), (28, (0, 1))]:
        means = margins(rows, axes)
        t = ()
        for line in lines(tables, k):
            if line.startswith("type = "):
                t = (line[7:-1],)
            if r := re.match(r"^([SML])\s+(-?\d+\.\d+)\s", line):
                agrees(means[(r[1],) + t], r[2])
                exact += 1
            if r := re.match(r"^([SML]) - ([SML])\s+(-?\d+\.\d+)\s", line):
                agrees(means[(r[1],) + t] - means[(r[2],) + t], r[3])
                exact += 1
    assert exact == 18
    for s in lines(tables, 47):
        w = s.split()
        if not w or w[0] not in {"L", "R", "."}:
            continue
        side, typ, size, left, op, right, value = w[:7]
        assert op == "-" and [size, typ, side].count(".") == 1

        def fetch(level):
            return m[tuple(level if x == "." else x for x in (size, typ, side))]

        agrees(fetch(left) - fetch(right), value)
        exact += 1
    assert exact == 38
    for k in (54, 57):
        for s in lines(tables, k):
            if s.startswith("type = "):
                typ = s[7:-1]
            if not s.startswith(("linear ", "quadratic ")):
                continue
            w = s.split()
            idx = {"linear": 2, "quadratic": 3}[w[0]]
            if k == 57:
                assert w[1:4] == ["Octel", "-", "Std"]
            agrees(q[typ][idx] if k == 54 else gap[idx], w[1 if k == 54 else 4])
            exact += 1
    assert exact == 44
    weights = []
    for s in lines(tables, 61):
        if not s or not s[0].isdigit():
            continue
        _, size, typ, c1, c2 = s.split()
        j = LEVELS[0].index(size)
        orient = 1 if typ == "Octel" else -1
        assert int(c1) == orient * (-1, 0, 1)[j] and int(c2) == orient * (1, -2, 1)[j]
        f = margins(rows, (0, 1))[size, typ]
        weights.append((int(c1) * f, int(c2) * f))
    assert len(weights) == 6 and tuple(map(sum, zip(*weights, strict=True))) == gap[2:]
    # 单独查执行者以显示值复算的结果，包括所有自行报告通过的字段。
    ds = json.loads((REPL / "result.json").read_bytes(), parse_float=F)
    assert not ds["errors"] and ds["checks"] == {
        str(k): True for k in (18, 28, 54, 57, 61)
    }
    assert len(ds["cells"]) == 4 and len(ds["averages"]) == 2
    assert {(r["type"], r["side"]) for r in ds["cells"]} == set(cells)
    assert {r["type"] for r in ds["averages"]} == set(q)
    rounded = {}
    for r in ds["cells"]:
        key = (r["type"], r["side"])
        a, b, *_ = cells[key]
        assert (round(a, 3), round(b, 3)) == (r["MS"], r["ML"])
        assert (min(a, b) > 0) == r["peak"]
        rounded[key] = (r["MS"], r["ML"])
    avg = {}
    for t in LEVELS[1]:
        x, y = [mean(z) for z in zip(rounded[t, "L"], rounded[t, "R"], strict=True)]
        avg[t] = (x, y, x - y, -x - y)
    for r in ds["averages"]:
        assert (
            tuple(r[k] for k in ("MS", "ML", "linear", "quadratic")) == avg[r["type"]]
        )
    assert tuple(ds["pooled"][k] for k in ("MS", "ML")) == tuple(
        mean(z) for z in zip(*rounded.values(), strict=True)
    )
    for i, key in enumerate(("linear", "quadratic"), 2):
        assert ds["differences"][key] == avg["Octel"][i] - avg["Std"][i]
    assert (pooled[0], pooled[1], gap[2], gap[3]) == (F(23, 24), F(49, 8), F(-1, 6), 4)
    print(
        "原表各平方和、自由度、均方、7 个 F 值、44 个均值和对比、6 行系数以及执行者的显示值复算均通过。"
    )
    for k, v in cells.items():
        print(k, *(str(y) for y in v[:2]))
    print("跨侧", q, "合并", pooled, "Octel 减标准", gap)
    return stats


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("keep assertions")
    frozen()
    print(verify_printed(original()))
