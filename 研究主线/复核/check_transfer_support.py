"""有限反例范围、两层归因和同分实验行的静态复核。无需模型。
python -B -X utf8 check_transfer_support.py [--table 论文集版.pdf]
"""
from argparse import ArgumentParser
from itertools import chain, combinations, product
from pathlib import Path


def subsets(xs):
    xs = tuple(xs)
    return (frozenset(s) for n in range(len(xs)+1) for s in combinations(xs, n))


def minimal(family):
    return {s for s in family if not any(t < s for t in family)}


def hits(I, edges):
    return minimal({s for s in subsets(I) if all(s & e for e in edges)})


def members(supports):
    return set(chain.from_iterable(supports))


def survives(i, include, forbid):
    return any(i in d and not any(e <= d - {i} for e in forbid) for d in include)


def uncertain():
    # 只查小反例，L、H 为同一组可观测位置上的反例差异集合族。
    I = frozenset("iabc")
    lo = {frozenset("ia"), frozenset("bc")}
    hi = lo | {frozenset("b"), frozenset("c"), frozenset("aic")}
    groups = [hits(I, lo | f) for f in subsets(hi-lo)]
    assert len(groups) == 8
    assert set.intersection(*(members(x) for x in groups)) == {i for i in I if survives(i, lo, hi)}
    assert set.union(*(members(x) for x in groups)) == {i for i in I if survives(i, hi, lo)}
    assert not set.intersection(*groups)
    assert not any(all(s & e for e in hi)
                   and all(any(s & e == {i} for e in lo) for i in s) for s in subsets(I))
    assert all("i" in members(x) for x in groups)
    print("八种补全均有 i 参加，没有一份各处都极小的共同证据组")

    # 两个可选反例只能一同出现或一同缺席。自由补全允许了不可行的中间情形。
    lo = {frozenset("ia")}
    hi = lo | {frozenset("a"), frozenset("ib")}
    assert all("i" in members(hits(I, f)) for f in [lo, hi])
    assert not survives("i", lo, hi)
    assert "i" not in members(hits(I, lo | {frozenset("a")}))
    print("相依补全仍有 i，放松到任意子族后不再保证")


def supports(states, read, fields, target=0):
    edges = {frozenset(k for k in fields if s[k] != states[target][k])
             for s in states if read(s) != read(states[target])}
    return hits(fields, edges)


def combine():
    bits = [dict(zip("abc", row)) for row in product([0, 1], repeat=3)]
    x = bits.index(dict(a=1, b=1, c=0))
    def pair(s):
        return (s["a"] or s["b"], s["b"] or s["c"])
    assert set(map(pair, bits)) == set(product([0, 1], repeat=2))
    e, f = [supports(bits, lambda s: pair(s)[i], "abc", x) for i in (0, 1)]
    both = supports(bits, pair, "abc", x)
    assert e == {frozenset("a"), frozenset("b")} and f == {frozenset("b")}
    assert both == minimal({a | b for a in e for b in f}) == {frozenset("b")}
    assert supports(bits, lambda s: all(pair(s)), "abc", x) == both
    print("两个局部都被需要，a 可支持第一项，合用只需 b")

    # 上游输出相同与否。观察组合关系时，某处可在两个单项中均未入选。
    states = [dict(zip("aiEF", row)) for row in [(0, 0, 0, 0), (1, 0, 1, 1), (1, 1, 1, 0)]]
    for key in "EF":
        assert supports(states, lambda s: s[key], "ai") == {frozenset("a")}
    assert supports(states, lambda s: (s["E"], s["F"]), "ai") == {frozenset("a")}
    assert supports(states, lambda s: s["E"] == s["F"], "ai") == {frozenset("a"), frozenset("i")}
    print("只问两项是否相同，i 是替代依据。把两个具体值全读回时 i 不入选")


def separate():
    # 两块彼此独立，第一块两位异或，第二块两位取或。核一个需合用的上层目标。
    dom = [dict(zip("abcd", row)) for row in product([0, 1], repeat=4)]
    g = lambda s: s["a"] != s["b"]
    h = lambda s: s["c"] or s["d"]
    root = lambda s: g(s) and h(s)
    for j, s in enumerate(dom):
        out = [{"x": g(t), "y": h(t)} for t in dom]
        outer = supports(out, lambda t: t["x"] and t["y"], "xy", j)
        local = {"x": supports(dom, g, "ab", j), "y": supports(dom, h, "cd", j)}
        joint = {frozenset().union(*parts) for need in outer
                 for parts in product(*(local[k] for k in need))}
        assert joint == supports(dom, root, "abcd", j), s
    # 单块有三个可区分的值，同一个合格状态可接受其中两个。
    states = [dict(a=a, b=b, u=a*(1+b)) for a, b in product([0, 1], repeat=2)]
    assert supports(states, lambda s: s["u"], "ab") == {frozenset("a")}
    assert supports(states, lambda s: s["u"] != 2, "ab") == {
        frozenset("a"), frozenset("b")}
    print("独立二值块合成通过。三值块只传当前值的依据会漏掉 b")


def table(path):
    from check_table3 import extract, recover
    _, rows = recover(extract(path))
    fields = {"h", "dk", "dv", "PPL", "BLEU"}
    states = [dict(s, PPL=p, BLEU=b, row=j) for j, (_, _, s, _, (p, b)) in enumerate(rows)]
    x, y = states[4], states[6]
    assert x["PPL"] == y["PPL"] == "5.01" and x["BLEU"] == y["BLEU"] == "25.4"
    assert (x["h"], x["dk"], x["dv"]) == ("32", "16", "16")
    assert (y["h"], y["dk"], y["dv"]) == ("8", "32", "64")
    assert [s["row"] for s in states if s["PPL"] == x["PPL"]] == [4, 6]
    cols = fields - {"BLEU"}
    assert frozenset({"PPL"}) in supports(states, lambda s: s["BLEU"], cols, 4)
    assert not supports(states, lambda s: s["row"], {"PPL", "BLEU"}, 4)
    assert frozenset({"PPL", "dk"}) in supports(states, lambda s: s["row"], fields, 4)
    assert frozenset({"h"}) in supports(states, lambda s: s["row"], fields, 4)
    # 只保留同分的两行，问实际头数。再允许 B2 改 h 而不同时改 dk。
    assert supports([x, y], lambda s: s["h"], {"h", "dk"}) == {
        frozenset({"h"}), frozenset({"dk"})}
    x, y = ({k: s[k] for k in ("h", "dk")} for s in (x, y))
    alt = dict(y, h=x["h"])
    assert supports([x, y, alt], lambda s: s["h"], {"h", "dk"}) == {
        frozenset({"h"}), frozenset({"dk"})}
    decoy = dict(x, h=y["h"])
    assert supports([x, y, alt, decoy], lambda s: s["h"], {"h", "dk"}) == {
        frozenset({"h"})}
    print("表3：18行，PPL 5.01 只见于 A4 与 B2。两分同值，头数各为 32 与 8。")
    print("仅对配置字段独立改写，不生成任何新实测分数。")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("需要启用断言")
    p = ArgumentParser()
    p.add_argument("--table", type=Path)
    arg = p.parse_args()
    uncertain()
    combine()
    separate()
    if arg.table:
        table(arg.table)
