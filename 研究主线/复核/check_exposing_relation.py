"""只看版本和排版约定，提议一项可核查的关系，再另开原典。
python -B -X utf8 check_exposing_relation.py 梁文.html 阳货.html 卫灵公.html tokenizer.json
复用 check_cut_gap 的两份排版。只处理开发材料，不作盲测或模型前向。
"""

from collections import defaultdict
from itertools import product, combinations
from pathlib import Path
from sys import argv

from check_anchor_versions import differences, fibers, signatures
from check_cut_gap import layouts, quotes, load_sources
from check_quote_switches import grams


def blockers(rows, style, a):
    # 每个目标类的每份版面。只允许固定它与起点相同的地址。
    p = fibers(differences(rows))[a]
    deps = defaultdict(set)
    for i, c in enumerate(style):
        if c != style[a]:
            deps[c].add(frozenset(style[j] for j in p[i]) - {style[a], c})
    return deps


def solve(rows, style, a):
    # 0 表示与起点相同。除了每个受遮挡类都须相同，还需每类至少有一条可行的见证。
    deps = blockers(rows, style, a)
    required = {s for s, b in deps.items() if frozenset() not in b}
    allowed = set(style) - required - {style[a]}
    free = sorted(allowed)
    for bits in product((0, 1), repeat=len(free)):
        opposite = {k for k, b in zip(free, bits, strict=True) if b}
        if all(any(g <= opposite for g in deps[s]) for s in required):
            v = tuple(int(i in opposite) for i in style)
            yield tuple(x ^ v[0] for x in v)


def audit_solver(rows, style):
    # 直接比较每一种目标在给定起点的原值及全部极小变值组。
    possible = [
        tuple(w[u] for u in style) for w in product((0, 1), repeat=len(set(style)))
    ]
    valid = [set() for _ in rows]
    for v in possible:
        if v[0]:
            continue
        d = differences([r + (i,) for r, i in zip(rows, v, strict=True)])
        answers = [signatures(d, f) for f in possible]
        for a in range(len(rows)):
            if len({t[a] for t in answers}) == len(answers):
                valid[a].add(v)
    assert all(set(solve(rows, style, a)) == v for a, v in enumerate(valid))
    print("起点 0 与所有起点", valid[0], set.intersection(*valid))
    return valid


def match(rows, w):
    for k in range(1, 6):
        pools = [set(grams(r, k)) for r in rows]
        full = set.union(*pools)
        good = [
            x
            for x in full
            if all(
                ((x in q) != (x in pools[0])) == b
                for q, b in zip(pools, w, strict=True)
            )
        ]
        print("宽度、短串数、命中数", k, len(full), len(good))
        if good:
            return sorted(good)
    return []


def variants(tk, raw):
    out = []
    for r in raw:
        t = tk.decode(r)
        a = t.index("「")
        q = t[:a] + "\n　　\n　　" + t[a:]
        w = tuple(tk.encode(q, add_special_tokens=False).ids)
        assert len(w) == 102 and tk.decode(w) == q and quotes(q)[0] == quotes(t)[0]
        out.append(w)
    return out


def propose(tk, raw, pad):
    short = None
    for rows in (raw, pad, pad + variants(tk, raw)):
        # 仅将插入引号外空白前后同一份文字视作同类。
        style = list(range(4)) * (len(rows) // 4)
        valid = audit_solver(rows, style)
        (v,) = set.intersection(*valid)
        assert all(z == {v} for z in valid)
        options = match(rows, v)
        assert options and len(options) == 4
        if short is not None:
            assert short == options
        short = options
        print("找到的字串", [tk.decode(x) for x in short])
    blind = audit_solver(pad, list(range(8)))
    (p,) = blind[0]
    assert not set.intersection(*blind) and p[:4] != p[4:]
    assert not match(pad, p)
    return short


def minimum(observations, labels):
    out = []
    for n in range(5):
        for c in combinations(range(4), n):
            if any(set(m) <= set(c) for m in out):
                continue
            rules = {
                (tuple(x[i] for i in c), y)
                for x, y in zip(observations, labels, strict=True)
            }
            if len(rules) == len({x for x, _ in rules}):
                out.append(c)
    return out


def more(tk, raw, short, docs):
    def ok(q):
        return any(q in text for _, _, text in docs)

    short = sorted(short, key=tk.decode)
    verified = tuple(i for i, g in enumerate(short) if ok(tk.decode(g)))
    false = tuple(i for i in range(4) if i not in verified)
    assert len(verified) == len(false) == 2
    entries = sorted({q for r in raw for q in quotes(tk.decode(r))[0]})
    assert len(entries) == 4
    p = tk.decode(raw[0])
    x, y = quotes(p)[0]

    def row(a, b):
        q = p.replace(x, "@@").replace(y, "##").replace("@@", a).replace("##", b)
        assert quotes(q)[0] == (a, b)
        w = tuple(tk.encode(q, add_special_tokens=False).ids)
        return [grams(w, 5)[s] for s in short], int(ok(a)) + int(ok(b))

    seen, score = zip(*(row(a, b) for a, b in product(entries, repeat=2)), strict=True)
    assert all(
        sum(u) == 2 and sum(u[j] for j in verified) == s
        for u, s in zip(seen, score, strict=True)
    )
    assert sorted(score) == [0] * 4 + [1] * 8 + [2] * 4
    both = [int(t == 2) for t in score]
    presence = [list(map(bool, x)) for x in seen]
    print("扩充到 16 版。顺序和原典", [tk.decode(t) for t in short], verified)
    print(
        "只记出现，两句全对、正确句数",
        minimum(presence, both),
        minimum(presence, score),
    )
    print("给出次数，两句全对、正确句数", minimum(seen, both), minimum(seen, score))
    assert minimum(presence, both) == [false]
    assert minimum(presence, score) == [(0, 1, 2, 3)]
    assert minimum(seen, both) == minimum(seen, score) == sorted([verified, false])
    t = [row(*quotes(tk.decode(r))[0]) for r in raw]
    assert [k for _, k in t] == [2, 0, 2, 0]
    assert minimum([u for u, _ in t], [v for _, v in t]) == [(j,) for j in range(4)]
    # 同一句被正确地重复两次，仍没有给出两个不同的出处。
    assert len([1 for e in entries if ok(e) and row(e, e)[1] == 2]) == 2


if __name__ == "__main__":
    if not __debug__ or len(argv) != 5:
        raise SystemExit(__doc__)
    src, first, second, tok = map(Path, argv[1:])
    tk, raw, pad = layouts(src, tok)
    short = propose(tk, raw, pad)
    more(tk, raw, short, load_sources(first, second))
