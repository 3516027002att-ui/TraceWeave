"""开发材料的结构提议与小型反例。无模型，无统计重算，校验部分另给 Rmd。
python -B -X utf8 check_hu_structure.py manuscript.pdf [manuscript.rmd] [tokenizer.json]
页内 token 复核另给分词器。无 Rmd 时只读 PDF 和枚举小图。
"""

from collections import Counter, defaultdict
from functools import cache
from itertools import combinations, product
from pathlib import Path
from sys import argv
from unicodedata import normalize

import fitz

from check_hu import checked, contrasts
from check_hu_keys import frames, masked, pdf_text, reports, sources, words
from check_hu_six import blocks


def tandem(x):
    pairs = defaultdict(list)
    for n in range(2, len(x) // 2 + 1):
        for start in range(len(x) - 2 * n + 1):
            w = x[start : start + n]
            if len(set(w)) > 1 and w == x[start + n : start + 2 * n]:
                pairs[w].append(start)
    return dict(pairs)


@cache
def parse(x, lo=0):
    """连续二叉树。按根在左、右、中分裂，每份返回根和全部边，输入按原文先后。"""
    if x == "A":
        return ((lo, ()),)
    if x.count("A") != x.count("B") + 1:
        return ()
    out = []
    for i, symbol in enumerate(x):
        if symbol != "B":
            continue
        mid = 0 < i < len(x) - 1
        rest = x[:i] + x[i + 1 :]
        first = lo + int(i == 0)
        for j in (i,) if mid else range(1, len(rest)):
            for a, e in parse(rest[:j], first):
                for b, f in parse(rest[j:], first + j + int(mid)):
                    out.append((lo + i, ((lo + i, a, b),) + e + f))
    return tuple(out)


def reduce_triples(x):
    """独立地依次缩并任一相邻的二叶一根。去掉不同缩并次序的重复项。"""

    def walk(xs, edges):
        if len(xs) == 1 and xs[0][0] == "A":
            yield tuple(sorted(edges))
        for j in range(len(xs) - 2):
            group = xs[j : j + 3]
            leaves = [k for t, k in group if t == "A"]
            if len(leaves) == 2:
                (root,) = [k for t, k in group if t == "B"]
                yield from walk(
                    xs[:j] + [("A", root)] + xs[j + 3 :], edges + [(root, *leaves)]
                )

    return set(walk([(t, k) for k, t in enumerate(x)], []))


def bounds(inner):
    """零层外部材料无限制复用，每项操作取给定数目的互异本地结果。"""
    deg = sorted(inner)
    if not deg:
        return {0}
    if any(x < 0 or x > i for i, x in enumerate(deg)):
        return set()
    levels = [0]
    for p in deg:
        levels.append(1 + levels[p])
    return set(range(levels[-1], 2 + len(deg) - deg.count(0)))


def end_bounds(inner, j):
    if not bounds(inner):
        return set()
    if inner[j] == 0:
        return {1}
    rest = sorted(inner[:j] + inner[j + 1 :])
    levels = [0]
    for count in rest:
        if count >= len(levels):
            break
        levels.append(1 + levels[count])
    return set(range(1 + levels[inner[j]], len(levels) - rest.count(0) + 2))


def depths(edges):
    d = {}
    for _ in edges:
        for k, u, v in edges:
            if all(j in d or all(z != j for z, *_ in edges) for j in (u, v)):
                d[k] = 1 + max(d.get(u, 0), d.get(v, 0))
    return d if len(d) == len(edges) else {}


def height(edges):
    return max(depths(edges).values(), default=None)


def local_graphs(n, m):
    """n 个原量、m 个操作，任取无序的两个不同输入。允许共享、留置、逆序。"""
    base = set(range(n))
    ops = tuple(range(n, n + m))
    pool = [tuple(combinations((u for u in range(n + m) if u != k), 2)) for k in ops]
    hist = Counter()
    endpoints = defaultdict(set)
    twice = Counter()
    for entry in product(*pool):
        edges = tuple((k, *p) for k, p in zip(ops, entry, strict=True))
        depth = depths(edges)
        if not depth:
            continue
        h = max(depth.values())
        inner = tuple(sum(t in ops for t in p) for p in entry)
        for j, v in enumerate(ops):
            endpoints[inner, j].add(depth[v])
        use = Counter(u for pair in entry for u in pair)
        missing = sum(use[t] == 0 for t in base)
        repeated = sum(max(0, use[t] - 1) for t in base)
        assert sum(inner) == 2 * m - n + missing - repeated
        hist[inner, h, missing] += 1
        if n == 3 and not missing and repeated:
            twice[next(t for t in base if use[t] == 2), h] += 1
    for deg in product(range(3), repeat=m):
        assert {d for (p, d, _) in hist if p == deg} == bounds(deg)
        for j in range(m):
            assert endpoints[deg, j] == end_bounds(deg, j), (deg, j, endpoints[deg, j])
    if n == 3:
        assert twice == {(0, 1): 2, (1, 1): 2, (2, 1): 2}
    return hist


def small_graphs():
    num = Counter()
    for aa in combinations(range(7), 4):
        w = "".join("A" if i in aa else "B" for i in range(7))
        trees = parse(w)
        other = reduce_triples(w)
        assert {tuple(sorted(es)) for _, es in trees} == other
        assert len(trees) == len(other)
        num[len(trees)] += 1
    print("35 种次序的解析数分布", sorted(num.items()))
    assert num == {1: 5, 2: 10, 4: 10, 5: 5, 9: 5}
    for w in ("BBAABAA", "BAABAAB", "AABAABB", "AABAB"):
        print(w, len(parse(w)), "层数", Counter(height(es) for _, es in parse(w)))
    assert [len(parse(w)) for w in ("BBAABAA", "BAABAAB", "AABAABB", "AABAB")] == [
        4,
        9,
        4,
        2,
    ]
    assert Counter(height(es) for _, es in parse("AABAB")) == {2: 2}
    assert Counter(height(es) for _, es in parse("AABAABB")) == {2: 1, 3: 3}
    for root, es in parse("AABAABB"):
        assert root == 6 and (height(es) == 2) == (es[0] == (6, 2, 5))
        print("七项根与子项", es)
    for n, m in ((3, 2), (4, 3)):
        hist = local_graphs(n, m)

        def by_depth(test):
            c = Counter()
            for (p, h, g), v in hist.items():
                if test(p, g):
                    c[h] += v
            return c

        all_g = by_depth(lambda p, g: True)
        cover = by_depth(lambda p, g: not g)
        last = by_depth(lambda p, g: p[-1] == 2)
        both = by_depth(lambda p, g: p[-1] == 2 and not g)
        print(n, m, "自由、用齐原量、末项取双结果、两者同时", all_g, cover, last, both)
        if n == 3:
            assert sum(all_g.values()) == 27 and cover == {1: 6, 2: 6}
        else:
            assert sum(all_g.values()) == 2196 and cover == {1: 114, 2: 342, 3: 72}
            assert last == {2: 36, 3: 48} and both == {2: 6}
    print("无原量覆盖约束的全局及具名终点层数范围与逐图枚举一致")


def project(s, table, x, groups):
    """重读给定框架。在改词诊断中冻结框架和词表，重查字位与连接。"""
    gaps = [
        tuple(range(table[j - 1][-1] + 1 if j else 0, a))
        for j, (a, *_) in enumerate(table)
    ]
    outputs = [j for j, t in enumerate(x) if t == "B"]
    earlier = {j: tuple(range(prev + 1, j)) for prev, j in zip([-1] + outputs, outputs)}
    with_a = [j for j in outputs if earlier[j]]
    without_a = [j for j in outputs if not earlier[j]]
    # 每个 A 必须找得到一个词，B 前的间隔也可补一个。组内不许重名。
    paths = {}
    for v in groups:
        pos = tuple(next((k for k in reversed(g) if s[k] in v), None) for g in gaps)

        def row(j):
            return [s[pos[i]] for i in (*earlier[j], j) if pos[i] is not None]

        if all(
            all(pos[i] is not None for i in earlier[j])
            and len(row(j)) == len(set(row(j)))
            for j in with_a
        ):
            paths[v] = pos
    heads = {s[table[j][0] - 2] for j in with_a}
    plural = [j for j in without_a if s[table[j][0] - 2] in {w + "s" for w in heads}]
    readings = {}
    for pos in paths.values():
        empty = [j for j in without_a if pos[j] is None]
        readings[pos] = (empty, connect(s, x, earlier, with_a, pos, empty))
    return earlier, with_a, paths, heads, plural, readings


def connect(s, x, earlier, with_a, pos, empty):

    def nearest(item, ancestors, k):
        return tuple(sorted(t for t in ancestors if t < item)[-k:])

    edges = {}
    for j in with_a:
        ids = list(earlier[j])
        if pos[j] is not None:
            ids.extend(
                nearest(
                    j,
                    [k for k, t in enumerate(x) if t == "A" and s[pos[k]] == s[pos[j]]],
                    1,
                )
            )
        edges[j] = tuple(ids)
    for j in empty:
        edges[j] = nearest(j, with_a, 2)
    return edges


def propose(s, table, solo):
    """从数字框架到具体回查位置。所有词集合均由本稿生成。"""
    x = "".join("A" if r in solo else "B" for r in table)
    runs = tandem(x)
    groups = frames(masked(s))
    earlier, with_a, paths, heads, plural, readings = project(s, table, x, groups)
    ((empty, edges),) = readings.values()  # 本修订的两套词表指向同一组字位
    print(x, "相邻重复", runs)
    print(
        "前后夹词集合",
        len(groups),
        "通过",
        list(paths),
        "字位方案",
        len(set(paths.values())),
    )
    for v, pos in paths.items():
        print(
            v,
            [
                (j, s[k], k)
                for j, k in enumerate(pos)
                if k is not None and (x[j] == "A" or earlier[j])
            ],
        )
    print(
        "首组",
        with_a,
        "余组",
        [j for j in earlier if not earlier[j]],
        "词尾",
        sorted(heads),
        "复数",
        plural,
        "空位",
        empty,
    )
    print("按最近位置试接的提议，未定方向", edges)
    return x, runs, earlier, with_a, groups, paths, heads, plural, empty, edges


def check_proposal(s, table, proposal):
    x, runs, earlier, with_a, groups, paths, heads, plural, empty, edges = proposal
    assert len(s) == 10014 and x == "AABABAABABAABABBBBBBBBBBAABAABBAABAABBBBBBBB"
    assert [(i, w) for w, z in runs.items() if len(w) == 7 for i in z] == [
        (22, "BBAABAA"),
        (23, "BAABAAB"),
        (24, "AABAABB"),
    ]
    assert sorted(set(map(len, runs))) == [2, 3, 4, 5, 7]
    assert [
        j
        for j in range(7)
        if (lambda z: z[:3] * 2 == z)("AABAABB"[:j] + "AABAABB"[j + 1 :])
    ] == [5, 6]
    assert len(groups) == 403 and len(paths) == 2 and len(set(paths.values())) == 1
    assert sorted(paths) == [
        ("bad", "good", "moral", "neutral"),
        ("bad", "good", "neutral"),
    ]
    assert len(with_a) == 10 and sorted(
        Counter(len(earlier[j]) for j in earlier).items()
    ) == [(0, 17), (1, 3), (2, 7)]
    assert (
        heads == {"difference", "effect"}
        and plural == [16, 19, 30, 37]
        and empty == [30, 37]
    )
    (pos,) = set(paths.values())
    assert [pos[j] for j in (4, 9, 14)] == [4605, 4731, 4838]
    assert [s[k] for k in (6182, 6336)] == ["effects", "effects"]
    assert [edges[j] for j in (4, 9, 14, 30, 37)] == [
        (3, 1),
        (8, 6),
        (13, 11),
        (26, 29),
        (33, 36),
    ]
    assert all(len(b) == 2 for b in edges.values())
    # 固定词表与框架下只改条件或复数前的回指。刻意不作语义有效性的假设。
    for j in (4, 9, 14):
        k = pos[j]
        assert s[k] == "neutral"
        for alt in ("good", "moral"):
            changed = s.copy()
            changed[k] = alt
            z = project(changed, table, x, groups)
            assert set(z[2]) == set(paths)
            assert len(z[-1]) == (1 if alt == "good" else 2)
            for v, q in z[2].items():
                assert q[j] == (k if alt in v else None)
                assert z[-1][q][1][j] == ((j - 1, j - 4) if alt == "good" else (j - 1,))
    for j in empty:
        a = table[j][0]
        k = next(k for k in range(a - 8, a) if s[k] == "these")
        assert k in (6180, 6335)
        changed = s.copy()
        changed[k] = "other"
        assert project(changed, table, x, groups) == (
            earlier,
            with_a,
            paths,
            heads,
            plural,
            {pos: (empty, edges)},
        )
    print(
        "原位改词诊断：三处换 good 改接，换 moral 无可接的同名原量，两处换 other 原规则不读。"
    )


def check_rmd(file, s, table, proposal):
    _, _, _, _, _, paths, _, _, _, edges = proposal
    _, embedded = sources(file, s, masked(s))
    src = [""] + checked(file, 0).read_text(encoding="utf-8").splitlines()
    code = blocks(src, True)
    (pos,) = set(paths.values())
    labels = {table.index(k): (db, *attrs) for k, db, attrs in embedded}
    assert len(labels) == 17 and all(s[pos[j]] == attr[1] for j, attr in labels.items())
    names = {}
    # 源文件核验层的对照表。先以每项所在的表、试次、身份和品德找到原量。
    for j, (db, v, person, trial) in labels.items():
        if db == "df_m1_std_fixed_effect":
            name = "dprime_" + v.title()
        elif db == "df_m1_rt_fixed_effect":
            name = v.title() + "_" + trial
        elif db == "df_exp4a_sdt_hdi":
            name = "dprime_" + person.title() + "_" + v.title()
        else:
            assert db == "df_exp4a_rt1_hdi" and trial == "M"
            name = trial + "_" + person.title() + "_" + v.title()
        names[j] = name
    assert len(set(names.values())) == len(names)
    # 只对特定版本的列序作核验，不能把 sexit 的列序直接当成正文顺序。
    for start, sel, expected in [(344, 419, "9:10"), (556, 652, "c(6:7,9:10)")]:
        assert "[, " + expected + "]" in src[sel] or "[," + expected + "]" in src[sel]
        colstr = " ".join(src[start + 6 : start + 9])
        assert "condition, " in colstr
        assert [item[1] for item in code[start]] == [
            y.strip(" )") for y in colstr.split(".draw`,")[-1].split(",")
        ]
    for first, last, selection in [(1249, 1260, 1373), (1519, 1530, 1613)]:
        ops, sel = contrasts(src, first, last, selection)
        assert ops[sel[2]] == tuple(sel[:2])
    checks = {}
    # 本开发例的段组与行号对齐。故意不通过是否命中来挑源文件行。
    for start, targets, rows in [
        (344, (2, 4), (348, 349)),
        (556, (7, 9), (560, 561)),
        (556, (12, 14), (557, 558)),
        (1249, (26, 29, 30), (1249, 1252, 1258)),
        (1519, (33, 36, 37), (1519, 1522, 1528)),
    ]:
        for j, n in zip(targets, rows, strict=True):
            ln, out, a, b = code[start][n - start]
            assert ln == n and {names[t] for t in edges[j]} == {a, b}
            names[j] = out
            checks[j] = (ln, a, b)
    assert set(checks) == set(edges)
    print("按源文件预定行核无序输入", checks)


def check_tokens(pdf, tok):
    from tokenizers import Tokenizer

    enc = Tokenizer.from_file(str(checked(tok, 2)))
    with fitz.open(checked(pdf, 1)) as doc:
        for page, spans in {
            16: [(460, 461, "good"), (479, 480, "good")],
            17: [
                (25, 26, "neutral"),
                (139, 140, "bad"),
                (173, 174, "neutral"),
                (298, 299, "good"),
                (335, 336, "neutral"),
                (367, 368, "effect"),
                (443, 444, "bad"),
                (475, 482, "slower as compared to the neutral character"),
                (480, 481, "neutral"),
                (578, 579, "good"),
                (615, 616, "neutral"),
                (719, 720, "bad"),
                (756, 757, "neutral"),
            ],
            22: [
                (57, 58, "self"),
                (67, 68, "good"),
                (104, 105, "neutral"),
                (137, 138, "difference"),
                (212, 213, "other"),
                (230, 231, "good"),
                (261, 262, "neutral"),
                (293, 294, "difference"),
                (363, 369, "The difference between these two effects"),
                (455, 460, "RTs in matched trials"),
                (464, 465, "self"),
                (474, 475, "good"),
                (517, 518, "neutral"),
                (550, 551, "effect"),
                (621, 622, "other"),
                (628, 629, "good"),
                (663, 664, "neutral"),
                (694, 695, "effect"),
                (754, 763, "The difference between these 436 effects"),
            ],
        }.items():
            line = " ".join(normalize("NFKC", doc[page - 1].get_text()).split())
            record = enc.encode(line, add_special_tokens=False)
            for a, b, w in spans:
                start, end = record.offsets[a][0], record.offsets[b - 1][1]
                assert line[start:end].strip() == w, (page, a, b, line[start:end])
            print("逐页原生 token 坐标", page, len(spans))


if __name__ == "__main__":
    if not __debug__ or len(argv) not in (2, 3, 4):
        raise SystemExit("请保留断言，传入 PDF、可选同版 Rmd 和可选 tokenizer.json")
    pdf = Path(argv[1])
    s = words(pdf_text(pdf))
    table, solo = reports(s, masked(s))
    proposal = propose(s, table, solo)
    check_proposal(s, table, proposal)
    small_graphs()
    if len(argv) >= 3:
        check_rmd(Path(argv[2]), s, table, proposal)
    if len(argv) == 4:
        check_tokens(pdf, Path(argv[3]))
