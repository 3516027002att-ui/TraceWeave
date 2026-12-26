"""先从成稿寻找一次同名回指，再单独核指定版本的参数来源和式子。
python -B -X utf8 check_derived_reference.py [--pdf FILE] [--rmd FILE] [--method FILE] [--tokenizer FILE]
无参数只复核文中的有限算例。不拟合、不生成、不执行分析源文件。
"""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from fractions import Fraction as F
from hashlib import sha256
from itertools import permutations
from pathlib import Path
import re
from statistics import median

METHOD = "ddf164660a48ae3521e959fed50d1f8f2c01dafe3ed9d486ac1718ceb573f0c7"


def join(d, e, positive=False):
    """构造两种配对。d_i = x_i-y_i，e_i = x_i-y_(i+1)。"""
    if not d or len(d) != len(e) or sum(d) != sum(e):
        raise ValueError("要求等长非空、等和")
    y = [0]
    for a, b in zip(d, e, strict=True):
        y.append(y[-1] + a - b)
    assert y.pop() == 0
    x = [t + z for t, z in zip(d, y, strict=True)]
    offset = 1 - min(x + y) if positive else 0
    return [t + offset for t in x], [t + offset for t in y]


def contrast(x, y):
    return tuple(u - v for u, v in zip(x, y, strict=True))


def step(current, target, j):
    """每次只循环重排第 j 个处理列。各行共用同一对照。"""
    ordered = target[j][1:] + target[j][:1]
    _, ref = join(current[j], ordered)
    values = [[a + b for a, b in zip(row, ref, strict=True)] for row in current]
    offset = 1 - min(map(min, [ref] + values))
    rows = [[x + offset for x in col] for col in values]
    ref = [x + offset for x in ref]
    assert [contrast(col, ref) for col in rows] == current
    before = [sorted(col) for col in rows]
    # join 顺移对照。这里反向移动被处理的一列，得到对齐后的目标。
    # 为让其他差值在同一行上不变，开头已把目标顺移一格。
    rows[j] = rows[j][-1:] + rows[j][:-1]
    assert before == [sorted(col) for col in rows]
    after = [contrast(col, ref) for col in rows]
    assert after == current[:j] + [target[j]] + current[j + 1 :]
    return after


def star():
    # 两行时，每列只有原序和换序。零起点经过一次，除零外最多有一对相反数。
    start, goal = [(0, 0), (0, 0)], [(1, -1), (2, -2)]
    a = step(start, goal, 0)
    b = step(a, goal, 1)
    assert a == [goal[0], start[1]] and b == goal
    step([(0, 1, -1), (0, 2, -1)], [(0, 1, -1), (-2, 4, -1)], 1)
    print("共同对照，两次换配", start, a, b)


def fixed_example():
    for d, e in [
        ((-1, -1, -1), (1, 1, -5)),
        ((0, 0), (-1, 1)),
        ((F(-7, 2), F(1, 2), 3), (F(2, 3), F(2, 3), F(-4, 3))),
    ]:
        x, y = join(d, e, positive=True)
        assert min(x + y) > 0
        assert contrast(x, y) == d and contrast(x, y[1:] + y[:1]) == e
        print("同一对边际", x, y, "两种差", d, e)
    # 以下六数为自造的反例，不能解释成论文的历史输入。
    x, y = join((-1, -1, -1), (1, 1, -5), positive=True)
    assert x == [5, 3, 1] and y == [6, 4, 2]
    vals = {contrast(x, b) for b in permutations(y)}
    prob = {F(sum(z > 0 for z in ds), len(ds)) for ds in vals}
    meds = {median(ds) for ds in vals}
    print("六个配对中严格为正的比例、中位数", sorted(prob), sorted(meds))
    assert len(vals) == 6 and prob == {0, F(1, 3), F(2, 3)} and meds == {-3, -1, 1}
    # 不能把单个对照组传给两条独立的路径当作两份可自由改排的对照。
    # 两条差的完整分布若恰是给定的，保留共同对照的可行域如下。
    x, b, y = (0, 1), (0, 2), (0, 4)

    def outcomes(a, c, d):
        return (tuple(sorted(contrast(a, d))), tuple(sorted(contrast(c, d))))

    shared = {outcomes(u, v, y) for u in permutations(x) for v in permutations(b)}
    assert len(shared) == 4
    # 固定 x,b 两者的联合行，仅重新配对 y。
    locked = {outcomes(x, b, d) for d in permutations(y)}
    assert len(locked) == 2 and locked < shared
    print("两个比较分别可改、锁定两列时的共同输出数", len(shared), len(locked))


def scan(raw, s):
    """从正文给通用的英语模板。不接收动词、方法名、页号、目标词和计算记录。"""
    repeated = defaultdict(list)
    for j in range(1, len(s) - 2):
        if (
            s[j] not in ("with", "using", "via", "through", "by")
            or not s[j + 1].isalpha()
        ):
            continue
        k = j + 1 + (s[j + 1] in ("a", "the", "an"))
        for i in range(j - 2, max(-1, j - 60), -1):
            if raw[i].endswith((".", "?", "!", ";")):
                break
            if s[i] in ("we", "i", "they"):
                first_verb = i + 1 + (s[i + 1] in ("then", "also", "further"))
                m = max(
                    [first_verb]
                    + [
                        u + 2
                        for u in range(first_verb, j - 3)
                        if s[u : u + 2] in (["and", "then"], ["and", "also"])
                    ]
                )
                if m < j - 1:
                    repeated[s[m], s[j], s[k]].append((i, first_verb, m, j, k))
                break
    return dict(repeated)


def repeated_object(s, groups):
    for key, family in groups.items():
        if len(family) <= 1:
            continue
        for i, first_verb, m, j, k in family:
            if s[m + 1] not in {"these", "those", "this", "that"} or first_verb == m:
                continue
            name = s[m + 2 : j]
            if not name:
                continue
            for a in range(first_verb + 1, m - len(name) + 1):
                if s[a : a + len(name)] == name:
                    yield key, (i, first_verb, m, j, k), a, name


def proposal(s, raw):
    # 只有下列候选分支，不把词形站位等同于语义角色。
    groups = scan(raw, s)
    print(
        "总框架",
        len(groups),
        "重复框架",
        {k: len(v) for k, v in groups.items() if len(v) > 1},
    )
    result = []
    for key, row, a, name in repeated_object(s, groups):
        i, first_verb, m, j, k = row
        print(
            "命中", key, row, a, name, "上一动作", s[first_verb], s[first_verb + 1 : a]
        )
        for _actor, _earlier, v, end, _instrument in groups[key]:
            print("接收候选", v, " ".join(s[v + 1 : end]))
        for r in range(first_verb + 1, a - 1):
            if s[r] not in ("between", "among", "of", "from"):
                continue
            # 这里只在本稿可见的一项斜线并列及一个同名中心语上展开。
            for h in range(a + len(name), m - 1):
                if raw[h] != raw[h + 1] or raw[h] != s[h] + "/" + s[h + 1]:
                    continue
                for z in range(h + 3, m - 2):
                    shared = z + 1 + (s[z + 1] in ("the", "a", "an"))
                    if s[z] == "and" and shared + 1 < m and s[h + 2] == s[shared + 1]:
                        p, q, common = h, h + 1, shared
                        items = [(t, s[t]) for t in (p, q, common)]
                        pairs = [((t, s[t]), (common, s[common])) for t in (p, q)]
                        print("同名输入", items, "操作产物候选", s[r - 1], pairs)
                        result.append((i, m, a, r - 1, tuple(w for _, w in items)))
    return groups, result


def manuscript(pdf):
    import fitz
    from check_hu import checked
    from check_hu_missing import layout

    with fitz.open(checked(pdf, 1)) as doc:
        raw, lines, s = layout(doc)
    g, out = proposal(s, raw)
    assert len(s) == 10014 and len(g) == 17
    assert sorted(len(f) for f in g.values() if len(f) > 1) == [2, 2, 4]
    assert out == [(4082, 4101, 4088, 4085, ("good", "bad", "neutral"))]
    assert lines[4085] == 301 and lines[4102] == 302
    # 诊断用前置分词短语。为避免把标点当成单词，单独重建局部正则项。
    from trace_hu import words

    phrase = " ".join(t for u, t in enumerate(raw[4084:4099], 4084) if u != 4093)
    new = "After calculating " + phrase + ", we tested " + " ".join(raw[4102:4109])
    tokens = [t for t in new.split() for _ in words(t)]
    edited = s[:4082] + words(new) + s[4109:]
    group = scan(raw[:4082] + tokens + raw[4109:], edited)
    assert len(group["tested", "with", "sexit"]) == 4
    assert not list(repeated_object(edited, group))
    # 两次相同词形不能判定检验对象。
    for pos in (4088, 4103):
        assert s[pos : pos + 2] == ["posterior", "distributions"]
    print("前置改写", new, "回指提议数", len(list(repeated_object(edited, group))))
    return out[0][-1]


def token_check(pdf, tokenizer):
    from tokenizers import Tokenizer
    from check_hu import checked
    from check_records import page

    x = page(pdf, 15)
    t = Tokenizer.from_file(str(checked(tokenizer, 2))).encode(
        x, add_special_tokens=False
    )
    for w, expected in [
        ("calculated", (297, 298)),
        ("differences between", (299, 301)),
        ("good/bad character", (310, 314)),
        ("the neutral character", (315, 318)),
        ("and then tested", (318, 321)),
        ("these posterior distributions", (321, 324)),
        ("with the SEXIT approach", (328, 333)),
    ]:
        z = x.index(w, x.index("we calculated the differences"))
        hit = [i for i, (a, b) in enumerate(t.offsets) if a < z + len(w) and z < b]
        assert hit == list(range(*expected)), (w, hit)
    assert t.ids[302:304] == t.ids[322:324] == [43406, 41270]
    print("两次名词短语的词号", t.ids[302:304])


def source_check(path, labels):
    from check_hu import checked
    from check_hu_six import blocks

    src = [""] + checked(path, 0).read_text(encoding="utf8").splitlines()
    assert 'child = "general_method.rmd"' in src[221]
    expressions = blocks(src, True)
    cases = [(344, 419, [9, 10]), (556, 652, [6, 7, 9, 10])]
    all_rows = []
    for first, action, columns in cases:
        source = src[first - 2].split(" <- ")[0]
        cap = src[action].split("sexit(")[1].split(")")[0]
        assert cap.startswith(source + "[,")
        s = re.sub(r"[\s)c(\]]", "", cap.split("[,")[1])
        cols = [
            i
            for t in s.split(",")
            for i in range(int(t.split(":")[0]), int(t.split(":")[-1]) + 1)
        ]
        assert cols == columns
        select = " ".join(src[first + 6 : first + 9])
        assert re.search(
            r"select\(condition, .\.chain., .\.iteration., .\.draw.,", select
        )
        names = [w.strip(" )") for w in select.split(".draw", 1)[1].split(",")[1:]]
        rows = expressions[first]
        assert [out for _, out, _, _ in rows] == names
        for col in cols:
            line, out, a, b = rows[col - 5]
            print("调用、列、直接表达式", action, col, line, out, a, b)
            u, v = [re.sub(r"^dprime_|_(?:NM|M)$", "", name).lower() for name in (a, b)]
            all_rows.append((u, v))
    assert Counter(all_rows) == {(labels[i], labels[2]): 3 for i in (0, 1)}
    assert src[1699].lstrip().startswith("#diff_diff_SO_GN")
    assert all("c(10, 11, 12)" in src[t] and "sexit(" in src[t] for t in (1772, 1907))


def main():
    arg = ArgumentParser()
    for name in ("pdf", "rmd", "method", "tokenizer"):
        arg.add_argument("--" + name, type=Path)
    args = arg.parse_args()
    if not __debug__ or (not args.pdf and (args.rmd or args.tokenizer)):
        arg.error("启用断言，给 Rmd 或分词器时须先给 PDF")
    fixed_example()
    star()
    if args.pdf:
        labels = manuscript(args.pdf)
        if args.tokenizer:
            token_check(args.pdf, args.tokenizer)
        if args.rmd:
            source_check(args.rmd, labels)
    if args.method:
        assert sha256(args.method.read_bytes()).hexdigest() == METHOD
        s = args.method.read_text(encoding="utf8").splitlines()
        assert "or other effects" in s[98]
        assert "and then tested these posterior distributions" in s[101]
        print("方法子稿第 99、102 行核对通过")


if __name__ == "__main__":
    main()
