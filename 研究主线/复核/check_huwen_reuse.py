"""从《问题与主义》全本提议旧段重引、外框与另列的词组，另做开发反例。
python -B -X utf8 check_huwen_reuse.py [HTML] [tokenizer.json]
只核字位、排列和局部代换。不把字串地址当成说话者、态度或动作的金标。
"""
from argparse import ArgumentParser
from bisect import bisect_left, bisect_right
from itertools import accumulate
from collections import Counter, defaultdict
from pathlib import Path
import re
from tempfile import gettempdir

from check_huwen_gaps import anthology

HAN = re.compile("[\u4e00-\u9fff]+")
ITEM = re.compile("「([^「」]+)」")
LIST = re.compile("「[^「」]+」(?:[，、]「[^「」]+」)+")
STEP = re.compile("第([一二三四五六七八九十]+)步工夫")


def reuse(ps, sec, width=6):
    """只计后段中被旧段覆盖的字位并集，不要求连续匹配或确定同一个对齐。"""
    earlier = defaultdict(set)
    hits = defaultdict(set)
    for j, p in enumerate(ps):
        for k in range(len(p) - width + 1):
            w = p[k:k + width]
            for i in earlier[w]:
                if sec[i] < sec[j]:
                    hits[i, j].update(range(k, k + width))
            earlier[w].add(j)
    return dict(hits)


def outer(ps, sec, width=6):
    """整本独立找前后共有、中间没有的连续汉字段。先不看跨章命中。"""
    out = {}
    for j in range(1, len(ps) - 1):
        if sec[j - 1] != sec[j + 1]:
            continue
        left, body, right = ps[j - 1:j + 2]
        found = set()
        for t in range(len(left) - width + 1):
            s = left[t:t + width]
            if HAN.fullmatch(s) and s in right and s not in body:
                found.add(s)
        if found:
            out[j] = found
    return out


def quoted_lists(ps):
    out = {}
    for j, p in enumerate(ps):
        for m in LIST.finditer(p):
            items = tuple(ITEM.findall(m[0]))
            old = [i for i in range(j) if all(s in ps[i] for s in items)]
            out[j, m.start()] = (items, old)
    return out


def ends(ps):
    """只为本版显式结尾标号划区，不推断省略的分界。首区含导语。"""
    groups = {}
    for j, p in enumerate(ps):
        matches = list(STEP.finditer(p))
        if len(matches) >= 2:
            cuts = [0] + [m.end() for m in matches]
            groups[j] = [(m[1], p[a:b]) for m, a, b in zip(matches, cuts[:-1], cuts[1:], strict=True)]
    return groups


def sentence_runs(ps, sec, w=6):
    """同章合并，按标点重切。每次冒号后连续有旧章字串的块为一次提议。"""
    starts = list(accumulate(map(len, ps), initial=0))

    def locate(x):
        i = bisect_right(starts, x) - 1
        return i, x - starts[i]

    idx = defaultdict(list)
    n = 0
    runs = {}
    count = 0
    for s in sorted(set(sec)):
        t = "".join(p for i, p in enumerate(ps) if sec[i] == s)
        parts = list(re.finditer(r"[^。！？：]*[。！？：]|[^。！？：]+$", t))
        for mi, part in enumerate(parts):
            if not part[0].endswith("："):
                continue
            count += 1
            steps = []
            for m in parts[mi + 1:]:
                sites = sorted({pos for k in range(len(m[0]) - w + 1) for pos in idx[m[0][k:k+w]]})
                if not sites:
                    break
                steps.append((n + m.start(), n + m.end(), sites))
            if steps:
                runs[steps[0][0]] = steps
        for k in range(len(t) - w + 1):
            idx[t[k:k+w]].append(n + k)
        n += len(t)
    assert n == starts[-1]
    return count, runs, locate


def ordered(steps, sec, locate, w=6):
    """在同一旧章保留每步可取的最早起点。每块只要求一个不重叠的窗口。"""
    options = {s: -w for s in set(sec)}
    for t, (_, _, sites) in enumerate(steps):
        out = {}
        for i in sites:
            s = sec[locate(i)[0]]
            if s in options and i >= options[s] + w:
                out.setdefault(s, i)
        if not out:
            return t
        options = out
    return len(steps)


def check_runs(ps, sec):
    n, runs, loc = sentence_runs(ps, sec)
    assert n == 44 and len(runs) == 14
    raw = "".join(ps)
    for start, steps in runs.items():
        assert raw[start-1] == "：" and start == steps[0][0]
        for i, j, sites in steps:
            assert raw[i:j].endswith(("。", "！", "？", "："))
            assert all(raw[k:k+6] in raw[i:j] and sec[loc(k)[0]] < sec[loc(i)[0]] for k in sites)
    lengths = {loc(a): (len(r), ordered(r, sec, loc)) for a, r in runs.items()}
    fail = [u for u, (n, k) in lengths.items() if n > k]
    assert fail == [(69, 6), (69, 98), (72, 23), (87, 0)]
    assert [lengths[i, 0] for i in (63, 74, 78, 87)] == [(7, 7), (6, 6), (4, 4), (2, 1)]
    for a, r in runs.items():
        if loc(a)[0] in (63, 74, 78):
            assert loc(r[-1][1] - 1) == (loc(a)[0], len(ps[loc(a)[0]]) - 1)
        if loc(a) != (87, 0):
            continue
        assert {loc(j)[0] for j in r[0][2]} == {35, 79}
        assert [loc(j) for j in r[0][2] if loc(j)[0] == 35] == [(35, 8)]
        assert [loc(j) for j in r[1][2]] == [(66, 113)]
        assert loc(r[1][1] - 1) == (88, 26)
        assert ps[35][8:14] == ps[87][12:18] == "上，政治上，"
        assert ps[66][113:119] == ps[88][5:11] == "參考的材料，"
        p, q = [x[2] for x in r]
        assert bisect_left(q, min(p) + 6) < len(q)  # 不限旧章时会通过
    joined = ps[:63] + [ps[63] + ps[64]] + ps[65:]
    assert sentence_runs(joined, sec[:64] + sec[65:])[:2] == (n, runs)
    _, h, at = sentence_runs(ps, sec, 7)
    assert len(h) == 10 and [len(r) for a, r in h.items() if at(a) == (87, 0)] == [1]
    print("合章重切 / 有候选 / 同章顺次约束失败", n, len(runs), fail, "七字时", len(h))


def edit(ps, *changes):
    result = ps.copy()
    for n, old, new in changes:
        assert result[n].count(old) == 1
        result[n] = result[n].replace(old, new)
    return result


def check_material(ps, sec):
    h, f, q, g = reuse(ps, sec), outer(ps, sec), quoted_lists(ps), ends(ps)
    ranked = sorted([(len(v), k) for k, v in h.items()], reverse=True)
    assert len(h) == 127 and ranked[:3] == [(239, (15, 63)), (118, (52, 78)), (96, (79, 87))]
    assert len(ps[63]) == 243 and set(range(243)) - h[15, 63] == {152, 228, 229, 230}
    assert [len(ps[i]) for i in (78, 87)] == [132, 105]
    assert len(h[33, 74]) == 81 and len(h[35, 74]) == 54 and not (h[33, 74] & h[35, 74])
    assert min(h[79, 87]) == 0
    # 逆向查旧句中的字位，旧句前后还有其他内容。
    old = reuse([ps[87], ps[79]], [0, 1])[0, 1]
    assert (min(old), max(old) + 1, len(old)) == (237, 339, 95)
    preceded = [i for i in range(1, len(ps) - 1) if sec[i-1] == sec[i+1] and ps[i-1].endswith("：")]
    assert preceded == [1, 4, 50, 63, 74, 78, 87, 94]
    assert len(f) == 9 and set(f) & {j for _, j in h} == {45, 53, 63, 67, 75, 87, 90}
    assert {j: f[j] for j in f if j in preceded} == {63: {"極力恭維理想"}, 87: {"我對於輸入學"}}
    print("跨章段对 / 后段覆盖最多的三对", len(h), ranked[:3])
    print("两侧重合 / 同时有跨章候选 / 前段带冒号", len(f), sorted(set(f) & {j for _, j in h}),
          sorted(set(f) & set(preceded)))
    print("列举和更早包含全部字串的段", q)
    assert len(q) == 2 and {j for j, _ in q} == {67, 75}
    a, b = q.values()
    words, old = a
    assert words == ("推想", "假設", "想像") and old == [62] and b[1] == []
    assert set(g) == {15, 63}
    for i, group in g.items():
        assert [u for u, _ in group] == ["一", "二", "三"]
        counts = [tuple(part.count(s) for s in (*words, "假定")) for _, part in group]
        assert counts == [(0, 0, 0, 0), (0, 0, 0, 0), (3, 0, 1, 2)]
        print("各标号以前的分段词次", i, counts)
    return h, f


def check_edits(ps, sec, h, f, tk):
    swapped = edit(ps, (62, "我說", "他說"), (77, "他說", "我說"))
    assert Counter("".join(ps)) == Counter("".join(swapped))
    h2 = reuse(swapped, sec)
    assert all(ps[j] == swapped[j] for j in (15, 52, 63, 64, 78, 79))
    assert all(h[k] == h2[k] for k in [(15, 63), (52, 78), (79, 87)])
    assert outer(swapped, sec) == f
    same = edit(ps, (64, "極力恭維理想", "大力稱讚理想"))
    assert 63 not in outer(same, sec) and reuse(same, sec)[15, 63] == h[15, 63]
    joined = ps[:63] + [ps[63] + ps[64]] + ps[65:]
    assert 63 not in outer(joined, sec[:64] + sec[65:])
    assert "".join(ps) == "".join(joined)
    assert 78 not in f and 74 not in f
    print("外框互换保留三对覆盖和全部两侧命中。近义改词与仅合段均失去第 63 段的两侧命中。")
    if not tk:
        return
    enc = {i: tk.encode(ps[i], add_special_tokens=False) for i in (15, 62, 63, 64, 65, 67, 77, 78, 79, 87, 88)}
    assert [len(enc[i].ids) for i in enc] == [149, 191, 150, 9, 60, 135, 11, 85, 270, 69, 56]
    changes = [
        (62, "我說", "他說", 189, 133671, 118102),
        (77, "他說", "我說", 9, 118102, 133671),
        (64, "這不是", "這就是", 0, 146148, 121630),
        (67, "假設", "假想", 81, 97938, 96074),
        (67, "假設", "假說", 81, 97938, 97085),
    ]
    for n, x, y, t, before, after in changes:
        new = tk.encode(edit(ps, (n, x, y))[n], add_special_tokens=False)
        assert enc[n].offsets == new.offsets
        diff = [(j, a, b) for j, (a, b) in enumerate(zip(enc[n].ids, new.ids, strict=True)) if a != b]
        assert diff == [(t, before, after)]
    assert Counter(enc[62].ids + enc[77].ids) == Counter(
        tk.encode(swapped[62], add_special_tokens=False).ids + tk.encode(swapped[77], add_special_tokens=False).ids
    )
    marks = [
        (62, "極力恭維理想", [(183, 188)]), (62, "我說", [(189, 190)]),
        (63, "第一步工夫", [(31, 33)]), (63, "第二步工夫", [(56, 58)]),
        (63, "第三步工夫", [(116, 118)]), (63, "想像", [(67, 68)]),
        (63, "推想", [(70, 72), (84, 86), (98, 100)]), (63, "假定", [(74, 76), (106, 108)]),
        (64, "這不是", [(0, 1)]), (64, "極力恭維理想", [(1, 6)]),
        (65, "創造的想像力", [(17, 21)]), (65, "並不是", [(22, 23)]),
        (67, "這是我所承認的", [(55, 60)]), (67, "上文我所說的", [(71, 74)]),
        (67, "推想", [(75, 77)]), (67, "假設", [(80, 82)]), (67, "想像", [(85, 86)]),
        (67, "幾步工夫", [(87, 90)]), (67, "並不是說", [(91, 93)]),
        (77, "他說", [(9, 10)]), (88, "若要用這種參考的材料", [(0, 5)]),
    ]
    for i, word, expected in marks:
        actual = []
        for m in re.finditer(word, ps[i]):
            span = [k for k, (a, b) in enumerate(enc[i].offsets) if b > m.start() and a < m.end()]
            actual.append((min(span), max(span) + 1))
        assert actual == expected, (i, word, actual)
    print("原生区间", sum(len(r) for _, _, r in marks), "同边界单处替换", len(changes))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("html", nargs="?", type=Path, default=Path(gettempdir()) / "openo1_theory_huwen_20261219.html")
    parser.add_argument("tokenizer", nargs="?", type=Path)
    if not __debug__:
        parser.error("请保留断言")
    args = parser.parse_args()
    tk = None
    if args.tokenizer:
        from check_hu import checked
        from tokenizers import Tokenizer
        tk = Tokenizer.from_file(str(checked(args.tokenizer, 2)))
    ps, sec = anthology(args.html)
    hits, frames = check_material(ps, sec)
    check_runs(ps, sec)
    check_edits(ps, sec, hits, frames, tk)
    print("OK")
