"""BMJ c2220 的离线开发检查。只读一个 BioC JSON，可选本地分词器。
python -B check_bmj_bindings.py article.json [tokenizer.json]
不使用勘误、问题、目标词或给定的局部候选提议。核对函数中的预期值来自已读材料。
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path
import json
import re

SPLIT = re.compile(r"(?:[^.!?]|\.(?=\S))+[.!?]?")
WORD = re.compile(r"[A-Za-z]+(?:[-'][A-Za-z]+)*|\d+(?:\.\d+)?|[^\s]")


def windows(texts, join=False):
    for p, t in texts.items():
        units = [m.span() for m in SPLIT.finditer(t) if m[0].strip()]
        for j, (a, b) in enumerate(units):
            yield (p, a, b), t[a:b]
            if join and j+1 < len(units):
                d = units[j+1][1]
                yield (p, a, d), t[a:d]


def frames(words):
    groups = defaultdict(list)
    for i, w in enumerate(words):
        if w[0].isascii() and w[0][0].isalnum():
            for side in (-1, 1):
                j = i-side
                if j in range(len(words)) and words[j][0].isalpha():
                    groups[words[j][0].lower(), side].append(i)
    for (center, side), idx in groups.items():
        if len(idx) != 2:
            continue
        x, y = (words[i][0].lower() for i in idx)
        if x != y:
            yield (center, side, *sorted((x, y))), tuple(idx), int(x > y)


def propose(texts, strict=True, join=False):
    """边端点为框架。每条记录保留窗口、同序或异序、实际八处字位的段内位置。"""
    edges, where = defaultdict(list), defaultdict(list)
    for loc, s in windows(texts, join):
        p, start, _ = loc
        words = list(WORD.finditer(s))
        slots = sorted(frames(words))
        for f, _, _ in slots:
            where[f].append(loc)
        for (f, (a, b), i), (g, (c, d), j) in combinations(slots, 2):
            if not (a < c < b < d or c < a < d < b):
                continue
            pos = (a, a-f[1], b, b-f[1], c, c-g[1], d, d-g[1])
            if strict and len(set(pos)) < 8:
                continue
            spans = tuple((p, start+words[h].start(), start+words[h].end()) for h in pos)
            edges[f, g].append((loc, i ^ j, spans))
    return edges, where


def triangles(edges):
    nbr = defaultdict(set)
    for f, g in edges:
        nbr[f].add(g)
    for f in sorted(nbr):
        for g in sorted(nbr[f]):
            for h in sorted(nbr[f] & nbr.get(g, set())):
                for es in product(edges[f, g], edges[f, h], edges[g, h]):
                    if len({e[0] for e in es}) == 3:
                        yield (f, g, h), es, sum(e[1] for e in es) % 2


def summary(texts, strict=True, join=False):
    edges, where = propose(texts, strict, join)
    raw = list(triangles(edges))
    unique = {(vs, tuple((bit, ps) for loc, bit, ps in es), v) for vs, es, v in raw}
    separate = {r for r in unique if len({pos for bit, ps in r[1] for pos in ps}) == 24}
    stats = (sum(len(v) for v in where.values()), len({f for fg in edges for f in fg}),
             len(edges), sum(map(len, edges.values())),
             *((len(u), sum(r[-1] for r in u)) for u in (raw, unique, separate)))
    return stats, raw, where


def change(texts, p, a, b):
    assert texts[p].count(a) == 1, a
    return {**texts, p: texts[p].replace(a, b)}


def effective_checks(edges):
    """先消去框架名，再消去由相同邻词位置重复产生的比较。
    这里只算给定字位编码下的线性维数。保留源行用于定位，基不唯一。
    """
    columns, pivots = {}, {}
    checks = []

    def vector(*keys):
        result = 0
        for key in keys:
            result ^= 1 << columns.setdefault(key, len(columns))
        return result

    rows = sorted((loc, ps, bit, f, g) for (f, g), records in edges.items()
                  for loc, bit, ps in records)
    for j, (_, ps, bit, f, g) in enumerate(rows):
        x = vector(f, g)
        y = vector((ps[0], ps[2]), (ps[4], ps[6]))
        used = 1 << j
        while x or y:
            key = (bool(x), (x or y).bit_length()-1)
            if key not in pivots:
                pivots[key] = x, y, bit, used
                if not x:
                    checks.append((bit, tuple(rows[i][0][:2] for i in range(j+1) if used >> i & 1)))
                break
            u, v, sign, ids = pivots[key]
            x ^= u
            y ^= v
            bit ^= sign
            used ^= ids
        else:
            assert bit == 0
    rank = len(pivots) - len(checks)
    return rank, len(rows)-rank, len(checks), checks


def all_same(vs, es, bit):
    (_, _, ab), (_, _, ac), (_, _, bc) = es
    return ab[:4] == ac[:4] and ab[4:] == bc[:4] and ac[4:] == bc[4:]


def follow(texts, keys, where):
    """按全部已提议的框架、通用货币词形和局部相邻关系召回候选，保持文档顺序。"""
    units = dict(windows(texts))
    locs = sorted({loc for key in keys for loc in where[key]})
    signs = defaultdict(list)
    successor = {}
    previous = None
    for loc, s in units.items():
        if previous and previous[0] == loc[0]:
            successor[previous] = loc
        previous = loc
        for m in re.finditer(r"[$£€] *\d+(?:\.\d+)?", s):
            signs[m[0]].append(loc)
    repeated = {val: hits for val, hits in signs.items()
                if len({k[0] for k in hits}) > 1 and set(hits) & set(locs)}
    pool = set(locs).union(*repeated.values())
    extras = []
    for _ in range(2):
        pool.update({successor[k] for k in pool if k in successor})
        extras.append((len(pool), sum(len(units[k]) for k in pool)))
    return locs, repeated, extras, sorted(pool)


def repeated_numbers(texts):
    """在全部句段寻找同一个左二词与右一项包围的数字。"""
    groups = defaultdict(list)
    for loc, s in windows(texts):
        words = list(WORD.finditer(s))
        for j in range(2, len(words)-1):
            if words[j][0][0].isdigit() and all(w[0].isalpha() for w in words[j-2:j]):
                key = tuple(words[t][0].lower() for t in (j-2, j-1, j+1))
                groups[key].append((loc, words[j][0], loc[1]+words[j].start()))
    proposals = []
    for key, occurrences in groups.items():
        for (l, x, i), (r, y, j) in zip(occurrences, occurrences[1:]):
            if x == y or l[0] != r[0] or l[2] != r[1]:
                continue
            context = texts[l[0]][l[1]:r[2]]
            labels = re.findall(r"\b[A-Za-z]{2,} [A-Z]\b", context)
            unit = re.compile(r"\d+(?:\.\d+)?\s*" + re.escape(key[2]), re.I)
            sources = [k[:2] for k, s in windows(texts)
                       if k not in (l, r) and unit.search(s) and any(w in s for w in labels)]
            proposals.append((key, (l[0], i, j), (x, y), labels, sources))
    return (sum(map(len, groups.values())), len(groups),
            sum(len({x for _, x, _ in v}) > 1 for v in groups.values())), proposals


def check_scope(texts):
    from fractions import Fraction as Q
    counts, props = repeated_numbers(texts)
    print("相同词框的数字", counts, props)
    assert counts == (103, 80, 6)
    [(key, loc, values, labels, hits)] = props
    assert (key, loc, values, labels) == (("more", "than", "%"), (86, 556, 628), ("80", "75"), ["intervention A"])
    assert hits == [(7, 0), (54, 88), (61, 213), (61, 386), (61, 700), (63, 52), (65, 84), (71, 79)]
    for orig, new in [("the first injection", "the last injection"),
                      (" and stopped attending", " or stopped attending"),
                      (" more than 80% did not", " more than 80% did")]:
        [(k1, l1, v1, names1, hits1)] = repeated_numbers(change(texts, 86, orig, new))[1]
        assert (k1, v1, names1, hits1) == (key, values, labels, hits)
        assert l1 == (86, 556, 624 if orig.endswith("not") else 628)
    assert repeated_numbers(change(texts, 86, "more than 80%", "over 80%"))[1] == []
    # 以下输入为指定的口径假设，程序未从上面的 8 个候选自动判定语义。
    n, full = 379, 68
    starts = [i for i in range(n+1) if 775*n <= 1000*i < 785*n]
    assert starts == [294, 295, 296, 297]
    u, z = n-full, max(starts)-full
    assert u == 311 and z == 229 and 4*z < 3*u
    assert all(4*(i-full) > 3*i and 225*i <= 1000*full < 235*i for i in starts)
    print("开始人数、未完成、开始而未完成上限", starts, u, z)
    for den in (n, u, min(starts), max(starts)):
        print("分母、严格超过四分之三需要", den, 3*den//4+1)
    # 候选假设族。若 h 人有某态度，其中至少 h-z0 人已开始。
    z0 = n-min(starts)
    h = (u+1)//2
    assert h == 156 and z0 == 85
    assert Q(h-z0, h) == Q(71, 156)
    assert Q(h-z0, h) > Q(45, 100) and Q(h-z0, h) < Q(46, 100)
    print("未完成者内至少半数时，起始比例允许值下限", Q(h-z0, h))


def check(all_texts, texts):
    pieces = list(windows(texts))
    counts = len(texts), sum(map(len, texts.values())), len(pieces), sum(len(WORD.findall(s)) for _, s in pieces)
    print("段、字符、句段、词项", counts)
    assert counts == (55, 33685, 197, 6144)
    print("框架次数、连边端点数、配对种数、实例数、三角(总数,异序环数)原始/按位置去重/24处互异")
    strict, raw, where = summary(texts)
    loose, other, _ = summary(texts, strict=False)
    extended, wider, _ = summary(all_texts)
    print("严格", strict, "\n宽松", loose, "\n全部段", extended)
    assert strict[:5] == (611, 371, 456, 461, (1, 1))
    assert loose[:5] == (611, 510, 751, 760, (1, 1))
    assert raw == other == wider
    (keys, triplet, flag), = raw
    print("找到", keys, [(loc, bit) for loc, bit, _ in triplet], flag)
    assert [(loc[:2], bit) for loc, bit, _ in triplet] == [((7, 0), 1), ((73, 0), 0), ((7, 694), 0)]
    for key in keys:
        print("复现", key, [loc[:2] for loc in where[key]])
    split = change(texts, 7, "A and $56", "A. The corresponding amount was $56")
    swaps = [
        ("成本句换组", 7, "A and $56 (2202 rupees) in intervention B",
         "B and $56 (2202 rupees) in intervention A", [0]),
        ("首句换组", 7, "B villages (reliable immunisation with incentives), 18% (68/379, 11% to 23%) for intervention A",
         "A villages (reliable immunisation with incentives), 18% (68/379, 11% to 23%) for intervention B", [0]),
        ("只换美元", 7, "$28 (1102 rupees, about £16 or €19) in intervention A and $56",
         "$56 (1102 rupees, about £16 or €19) in intervention A and $28", [1]),
        ("换口径", 7, "average cost", "marginal cost", [1]),
        ("换主体", 73, "average cost to Seva Mandir", "average cost to the government", [1]),
        ("加千分位", 7, "1102 rupees", "1,102 rupees", []),
        ("省去中心", 7, "in intervention B.", "in B.", []),
        ("改短语", 73, "camp with incentives and $55.83", "camp offering incentives and $55.83", []),
    ]
    for label, p, a, b, exp in swaps:
        got = [r[-1] for r in summary(change(texts, p, a, b))[1]]
        print(label, got)
        assert got == exp
    assert not summary(split)[1]
    for m in (texts, split):
        joined, records, _ = summary(m, join=True)
        print("允许相邻合读", joined)
        assert joined[-3:] == ((179, 2), (43, 1), (1, 1))
        assert sum(all_same(*r) for r in records) == 177
        assert all(all_same(*r) == (not r[-1]) for r in records)
        for j in (False, True):
            edges, _ = propose(m, join=j)
            rank, closed, dim, basis = effective_checks(edges)
            print("合读", j, "框架秩、闭合维数、扣除位置重复后", rank, closed, dim)
            if m is texts and not j:
                assert (rank, closed, dim) == (297, 164, 4)
                assert [(b, len(steps)) for b, steps in basis] == [(0, 2), (0, 2), (0, 4), (1, 3)]
                print("基的一种选择", basis)
    locs, repeated, extras, pool = follow(texts, keys, where)
    print("回查框架与跨段复现金额", len(locs), repeated, extras)
    print("召回句段", [k[:2] for k in pool])
    return raw


def show_tokens(texts, raw, path):
    from tokenizers import Tokenizer
    assert sha256(path.read_bytes()).hexdigest() == "fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927"
    tok = Tokenizer.from_file(str(path))
    enc = {p: tok.encode(texts[p], add_special_tokens=False) for p in (7, 54, 61, 73, 77, 83, 84, 86)}
    for p, t in enc.items():
        print(p, len(t.ids))
        if p in (61, 77, 86):
            for (n, a, b), _ in windows({p: texts[p]}):
                print("句", n, a, t.char_to_token(a), t.char_to_token(b-1)+1)
    for _, es, _ in raw:
        for _, _, ps in es:
            print([ (p, texts[p][a:b], enc[p].char_to_token(a), enc[p].char_to_token(b-1)+1)
                    for p, a, b in ps ])


if __name__ == "__main__":
    arg = ArgumentParser()
    arg.add_argument("article", type=Path)
    arg.add_argument("tokenizer", nargs="?", type=Path)
    args = arg.parse_args()
    data = args.article.read_bytes()
    assert sha256(data).hexdigest() == "7b2d271ad0a9fcd4c2ef7e3c77b9d7bf3b55d66c073bc03999cb4d1be59b416c", "请核 PMC BioC 下载版本"
    docs = json.loads(data)[0]["documents"][0]["passages"]
    all_texts = {i: p.get("text", "") for i, p in enumerate(docs)}
    texts = {i: s for i, s in all_texts.items() if docs[i]["infons"]["type"] in ("abstract", "paragraph")}
    findings = check(all_texts, texts)
    check_scope(texts)
    if args.tokenizer:
        show_tokens(texts, findings, args.tokenizer)
