"""《问题与主义》同词异用的开发检查。位置发现只读原文，复核用已见例子。
python -B -X utf8 check_huwen_frames.py [HTML] [tokenizer.json] [--dump]
无权重、网络或语义裁判。各项以原文位置计数，不作独立样本。
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from itertools import combinations, product
from pathlib import Path
import re
from tempfile import gettempdir

from check_huwen_gaps import anthology

HAN = re.compile(r"[\u4e00-\u9fff]+")
QUOTED = re.compile("「([^「」]+)」")


def echoes(ps, sec):
    groups = defaultdict(list)
    for i, p in enumerate(ps):
        prev = ps[i - 1] if i and sec[i] == sec[i - 1] else ""
        for j in range(len(p) - 3):
            w = p[j:j + 4]
            if not HAN.fullmatch(w):
                continue
            for d in (0, 2):
                k, a = w[d:d + 2], w[2 - d:4 - d]
                if a in p[:j] or a in prev:
                    groups[d, k].append((a, i, j))
    return {k: v for k, v in groups.items() if len({a for a, _, _ in v}) >= 2}


def outside(ps, sec):
    qs = [[(m.start(1), m[1]) for m in QUOTED.finditer(p)] for p in ps]
    used = [{a for j, s in row for a in range(j, j + len(s))} for row in qs]
    out = {}
    for i, row in enumerate(qs):
        for j, term in row:
            if len(term) < 2:
                continue
            # 按每次引号起点分别计。允许重合的出现，要求整次命中在引号外。
            out[i, j, term] = [
                (n, h)
                for n in range(i, len(ps)) if sec[n] == sec[i]
                for h in range(j + len(term) if n == i else 0, len(ps[n]) - len(term) + 1)
                if ps[n].startswith(term, h) and used[n].isdisjoint(range(h, h + len(term)))
            ]
    return sum(map(len, qs)), out


def near_pairs(out, one):
    local = {key: [v for v in hits if v[0] <= key[0] + 1]
             for key, hits in out.items() if not one or len(hits) == 1}
    local = {key: hits for key, hits in local.items() if hits}
    choices = {}
    for a, b in combinations(local, 2):
        if a[2] == b[2] or b[0] > a[0] + 1:
            continue
        picks = [(u, v) for u, v in product(local[a], local[b]) if v[0] <= a[0] + 1]
        if picks:
            choices[a, b] = picks
    return local, choices


def runs(p):
    # 删除引号后才切字串。保留每个字原来的下标，不能把跨引号的字符当作连续原文。
    ix = [i for i, c in enumerate(p) if c not in "「」"]
    bare = "".join(p[i] for i in ix)
    return [(m[0], ix[m.start():m.end()]) for m in HAN.finditer(bare)]


def frames(blocks):
    """同段内，两个不同双字前缀分别接上两种相同的尾项。不给词表。"""
    occ = defaultdict(list)
    endings = defaultdict(set)
    for t, (s, ix) in enumerate(blocks):
        for c in range(2, len(s) - 1):
            left, tail = s[c - 2:c], s[c:]
            occ[left, tail].append((t, c))
            endings[left].add(tail)
    for x, y in combinations(endings, 2):
        for a, b in combinations(sorted(endings[x] & endings[y]), 2):
            if a.endswith(b) or b.endswith(a):
                continue
            for f in product(occ[x, a], occ[x, b], occ[y, a], occ[y, b]):
                if len({t for t, _ in f}) == 4:
                    yield (x, y, a, b), f


def contexts(blocks, f):
    """每处的上一块、本块前缀以前的余文、下一块。遮住四个目标块的交叉借用。"""
    occupied = {i for i, _ in f}
    for i, c in f:
        row = {}
        for d in (-1, 0, 1):
            j = i + d
            index = defaultdict(list)
            if 0 <= j < len(blocks) and (not d or j not in occupied):
                w, ix = blocks[j]
                span = len(w) if d else c - 2
                for k in range(span - 1):
                    index[w[k:k + 2]].append(tuple(ix[k:k + 2]))
            row[d] = index
        yield row


def bindings(blocks, f):
    ctx = list(contexts(blocks, f))
    for i, j in product((-1, 0, 1), repeat=2):
        maps = [c[i if h < 2 else j] for h, c in enumerate(ctx)]
        a, b, x, y = (set(m) for m in maps)
        for flip, (r, s) in enumerate(((x, y), (y, x))):
            for first, second in product(sorted((a - b) & (r - s)), sorted((b - a) & (s - r))):
                names = [first, second] + ([second, first] if flip else [first, second])
                for coords in product(*(m[v] for m, v in zip(maps, names, strict=True))):
                    if len({h for span in coords for h in span}) == 8:
                        yield (i, j), tuple(names), coords


def proposals(p):
    blocks = runs(p)
    for names, f in frames(blocks):
        points = tuple(blocks[t][1][c] for t, c in f)
        yield names, points, tuple(bindings(blocks, f))


def other_uses(p):
    """从两次候选中取相同的左二字，在同段找它接出的别项。每份候选独立处理。"""
    blocks = runs(p)
    addr = {a: (i, j) for i, (_, pos) in enumerate(blocks) for j, a in enumerate(pos)}
    for (x, y, _, _), f in frames(blocks):
        seeds = {x: set(f[:2]), y: set(f[2:])}
        for _, _, coords in bindings(blocks, f):
            for first, second in (coords[:2], coords[2:]):
                i, j = addr[first[0]]
                n, k = addr[second[0]]
                if i == n or min(j, k) < 2:
                    continue
                left = blocks[i][0][j - 2:j]
                if left == blocks[n][0][k - 2:k]:
                    seeds.setdefault(left, set()).update(((i, j), (n, k)))
        for left, taken in seeds.items():
            for i, (s, pos) in enumerate(blocks):
                for k in range(2, len(s)):
                    if (i, k) not in taken and s[k - 2:k] == left:
                        yield left, pos[k - 2], s


def verify_base(ps, sec, dump):
    groups = echoes(ps, sec)
    assert (len(groups), sum(map(len, groups.values()))) == (768, 3753)
    assert groups[2, "之後"] == [("斷定", 70, 174), ("分析", 71, 0)]
    assert len(groups[0, "這種"]) == 45
    assert ("繁難", 70, 257) in groups[0, "這種"] and ("綜合", 71, 76) in groups[0, "這種"]
    n, out = outside(ps, sec)
    print("引文、可用、至少一次、位置对", n, len(out), sum(map(bool, out.values())), sum(map(len, out.values())))
    assert (n, len(out), sum(map(bool, out.values())), sum(map(len, out.values()))) == (126, 123, 51, 533)
    for use_one, expected in ((False, (43, 215, 59, 2007)), (True, (11, 11, 8, 8))):
        local, pairs = near_pairs(out, use_one)
        counts = len(local), sum(map(len, local.values())), len(pairs), sum(map(len, pairs.values()))
        print("限定同篇后用唯一", use_one, counts)
        assert counts == expected
        if dump and not use_one:
            print("全部引文和同篇后用", out)
        if dump:
            print("近处候选及配对", local, pairs)
    assert Counter(k[0] for k, _ in pairs) == {54: 6, 70: 1, 76: 1}
    assert local[51, 880, "新村"] == [(51, 902)]
    assert out[92, 19, "歷史的態度"] == [(92, 74), (92, 106)]
    assert out[75, 68, "實行的方法"] == [(76, 72), (76, 200)]
    assert [(i, j) for i, p in enumerate(ps) for j in range(len(p)) if p.startswith("綜合", j)] == [
        (71, 15), (71, 52), (71, 70), (71, 78)]
    print("双字前缀和尾项", sum(len(runs(p)) for p in ps),
          sum(max(0, len(w) - 3) for p in ps for w, _ in runs(p)))
    all_rows = [(i, row) for i, p in enumerate(ps) for row in proposals(p)]
    print("四处位置组合", Counter(i for i, _ in all_rows))
    print("回取得到的八字", Counter((i, names) for i, (_, _, bs) in all_rows for _, names, _ in bs))
    if dump:
        print("候选含无外部配对者", all_rows)
    assert Counter(i for i, _ in all_rows) == {51: 8, 76: 1, 79: 1}
    assert Counter(i for i, (_, _, bs) in all_rows for _ in bs) == {51: 3, 79: 1}
    assert sum(max(0, len(w) - 3) for p in ps for w, _ in runs(p)) == 12182
    assert sum(len(runs(p)) for p in ps) == 2124
    more = [(i, u) for i, p in enumerate(ps) for u in other_uses(p)]
    print("未占用的另一次出现，原数与按地址去重", Counter(i for i, _ in more), Counter(i for i, _ in set(more)))
    assert Counter(i for i, _ in more) == {51: 168, 76: 1, 79: 1}
    assert Counter(i for i, _ in set(more)) == {51: 23, 76: 1, 79: 1}
    assert list(other_uses(ps[76])) == [("便是", 169, "便是犯了這兩種病")]
    assert list(other_uses(ps[79])) == [("不是", 111, "但是我們要知道這並不是民治主義的自然適應環境")]
    if dump:
        print("另一次出现", sorted(set(more)))


def check_flips(ps, tk):
    p = ps[79]
    assert [p[i:i + 2] for i in (34, 43, 78, 94)] == ["法國", "英國", "英國", "法國"]
    assert p[70:101] == "所謂自由，又不是英國的消極自由，所謂平等，也不是法國的天然平等"
    [(names, points, base)] = proposals(p)
    assert names == ("偏重", "所謂", "平等", "自由") and points == (39, 48, 88, 72)
    assert base == (((0, 1), ("法國", "英國", "法國", "英國"),
                     ((34, 35), (43, 44), (94, 95), (78, 79))),)
    table = {}
    for a, b in product((0, 1), repeat=2):
        s = (p[:34] + "英國" + p[36:43] + "法國" + p[45:]) if a else p
        if b:
            s = s[:78] + "法國" + s[80:94] + "英國" + s[96:]
        [(q, at, ((directions, labels, coords),))] = proposals(s)
        assert (q, at, directions, coords) == (names, points, (0, 1), base[0][2])
        assert int(labels[0] != labels[2]) == a ^ b
        assert Counter(p) == Counter(s)
        table[a, b] = labels
        if tk:
            orig, new = [tk.encode(z, add_special_tokens=False) for z in (p, s)]
            assert len(orig.ids) == 270 and orig.offsets == new.offsets
            assert Counter(orig.ids) == Counter(new.ids)
            diff = [i for i, z in enumerate(zip(orig.ids, new.ids, strict=True)) if z[0] != z[1]]
            assert diff == [23, 30] * a + [53, 63] * b
    print("两处早期与两处后期搭配", table)
    assert len(set(table.values())) == 4
    swapped = p[:70] + p[86:101] + "，" + p[70:85] + p[101:]
    short = p[:83] + p[85:99] + p[101:]
    for alt, place in ((swapped, 111), (short, 107)):
        [(q, _, ((_, labels, _),))] = proposals(alt)
        assert q == names and labels == table[0, 0]
        assert [(k, i) for k, i, _ in other_uses(alt)] == [("不是", place)]
    single = p[:78] + "法國" + p[80:]
    assert list(proposals(single)) == [(names, points, ())]
    for z in (single, p.replace("並不是", "並非"), p.replace("並不是", "卻正是")):
        assert list(proposals(z)) and not list(other_uses(z))
    assert not list(proposals(p[:72] + "自主" + p[74:]))
    # 变更局部断言力度，并保留四处搭配。语义未按生成操作自动标为正确或错误。
    opposite = p.replace("又不是英國", "正是英國")
    [(q, _, ((_, labels, _),))] = proposals(opposite)
    assert q == names and labels == table[0, 0]
    original = ps[76]
    changed = original.replace("這兩種病", "其中一病")
    assert list(proposals(changed)) == list(proposals(original))
    assert list(other_uses(changed)) == [("便是", 169, "便是犯了其中一病")]
    delayed = original[:148] + original[178:] + original[148:178]
    assert list(other_uses(delayed)) == [("便是", 205, "便是犯了這兩種病")]
    assert not list(other_uses(original.replace("便是犯了", "便犯了")))
    assert original[178:197] == "只管提出「涵蓋力大」的主義，便是目的熱"
    assert original[198:213] == "不管實行的方法如何，便是方法盲"
    altered = original[:178] + original[198:207] + original[191:198] + original[178:191] + original[207:]
    flipped = original[:178] + original[198:213] + "；" + original[178:197] + original[213:]
    [(kind, _, empty)] = proposals(original)
    assert empty == () and kind == ("面是", "便是", "方法盲", "目的熱")
    for z in (altered, flipped):
        [(k, _, _)] = proposals(z)
        assert k == kind and Counter(z) == Counter(original)
        assert list(other_uses(z)) == list(other_uses(original))
    if tk:
        a, b, c, d = [tk.encode(z, add_special_tokens=False) for z in (original, changed, altered, flipped)]
        assert len(a.ids) == 141 and a.offsets == b.offsets
        assert [j for j, t in enumerate(zip(a.ids, b.ids, strict=True)) if t[0] != t[1]] == [113, 114]
        assert Counter(a.ids) == Counter(c.ids) == Counter(d.ids)


def check_spans(ps, tk):
    marks = [
        (51, 880, "新村", 529, 530), (51, 888, "像", 534, 535), (51, 902, "新村", 544, 546),
        (54, 572, "證明", 413, 414), (54, 574, "婦女國有", 414, 417),
        (69, 174, "分析", 114, 115), (70, 272, "分析", 184, 185),
        (71, 0, "分析之後", 0, 2), (71, 8, "各分子的現象", 5, 8),
        (71, 15, "綜合", 9, 10), (71, 52, "綜合", 32, 33),
        (71, 70, "綜合", 45, 46), (71, 76, "這種綜合的結果", 48, 51),
        (76, 133, "目的熱", 87, 89), (76, 143, "方法盲", 93, 95),
        (76, 173, "這兩種病", 113, 116), (76, 194, "目的熱", 128, 130),
        (76, 210, "方法盲", 138, 140), (77, 8, "這個毛病", 6, 8),
        (79, 34, "法國", 23, 24), (79, 43, "英國", 30, 31),
        (79, 39, "平等", 27, 28), (79, 48, "自由", 34, 35),
        (79, 72, "自由", 50, 51), (79, 78, "英國", 53, 54),
        (79, 88, "平等", 60, 61), (79, 94, "法國", 63, 64),
        (79, 109, "這並不是", 70, 72), (79, 125, "這都是因為", 79, 82),
        (92, 19, "歷史的態度", 13, 15), (92, 74, "歷史的態度", 51, 53),
        (92, 106, "歷史的態度", 69, 71),
    ]
    cache = {}
    for n, j, text, start, stop in marks:
        p = ps[n]
        assert p.startswith(text, j)
        if tk:
            if n not in cache:
                cache[n] = tk.encode(p, add_special_tokens=False).offsets
            assert [k for k, (a, b) in enumerate(cache[n]) if a < j + len(text) and j < b] == list(range(start, stop))
    print("位置复核", len(marks), "含原生词号" if tk else "仅字符")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("html", type=Path, nargs="?", default=Path(gettempdir()) / "openo1_theory_huwen_20261219.html")
    parser.add_argument("tokenizer", type=Path, nargs="?")
    parser.add_argument("--dump", action="store_true")
    if not __debug__:
        parser.error("请保留 Python 断言")
    args = parser.parse_args()
    tk = None
    if args.tokenizer:
        from check_hu import checked
        from tokenizers import Tokenizer
        tk = Tokenizer.from_file(str(checked(args.tokenizer, 2)))
    ps, sec = anthology(args.html)
    verify_base(ps, sec, args.dump)
    check_flips(ps, tk)
    check_spans(ps, tk)
    print("OK")
