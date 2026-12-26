"""读《敬业与乐业》与 Hu 等的指定版本，检查回指、定位与作用的区别。
python -B -X utf8 check_named_effect.py 梁文.html 阳货.html 卫灵公.html tokenizer.json 成稿.pdf 写作源文件.rmd
无参数核对集合判据。不运行模型和原作者程序。本文已见开发材料。
"""

from collections import defaultdict
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path
import re
from sys import argv
from unicodedata import normalize

from check_use_bundles import Edit, minimal_supports, subsets


def minimal(family):
    return {s for s in family if not any(t < s for t in family)}


def grouped(S, rows):
    """直接枚举每次只解除一处观察后放过的版本。"""
    result = {}
    for i in S:
        private = [v for v in rows if v.diff & S == {i}]
        if private:
            result[i] = frozenset.intersection(*(v.changed for v in private))
    return result


def blocked_unions(rows):
    """只在极小例子上直接列尽所有极小冲突。"""
    outcomes = frozenset().union(*(v.changed for v in rows))
    blocks = set()
    # 每项各找一个不改变它的版本，足以凑出交集为空的一批。
    for group in product(*([v for v in rows if q not in v.changed] for q in outcomes)):
        blocks.add(frozenset().union(*(v.diff for v in group)))
    return minimal(blocks)


def verify_criterion(fields, rows):
    assert rows and all(v.changed and v.diff for v in rows)
    fields = frozenset(fields)
    assert all(v.diff <= fields for v in rows)
    changes = minimal({v.diff for v in rows})
    tasks = frozenset().union(*(v.changed for v in rows))
    result = set()
    for d in changes:
        common = frozenset.intersection(*(v.changed for v in rows if v.diff == d))
        result.update((i, q) for i in d for q in common)
    direct = set()
    cuts = blocked_unions(rows)
    ok = set()
    for s in subsets(fields):
        if not all(s & d for d in changes):
            continue
        roles = grouped(s, rows)
        direct.update((i, q) for i, group in roles.items() for q in group)
        clean = all(roles.values())
        assert clean == all(len(s & u) >= 2 for u in cuts)
        if clean:
            ok.add(s)
    assert direct == result
    return minimal_supports(fields, tasks, rows), minimal(ok), result


def local():
    # 两种后果共用同一处单点错写，给全体位置仍无法确定唯一的共同改变。
    def records(*descs):
        return [
            Edit(frozenset(d), frozenset(q), str(j)) for j, (d, q) in enumerate(descs)
        ]

    assert verify_criterion("a", records(("a", "L"), ("a", "R")))[1:] == (set(), set())
    assert verify_criterion("ab", records(("a", "L"), ("ab", "R")))[1:] == (
        {frozenset("ab")},
        {("a", "L")},
    )
    # 去掉任一项都有共同改变，三项合看才冲突。
    conflict = records(("xa", "LM"), ("xb", "LR"), ("xc", "MR"))
    assert blocked_unions(conflict) == {frozenset("xabc")}
    assert verify_criterion("xabc", conflict)[1] == {
        frozenset(z) for z in ("xa", "xb", "xc", "abc")
    }
    print("同范围异作用、需要定位、三项合起来冲突，核对通过")


def language(ps):
    """只给段落。索引编号短语、引文、用法及相邻两分句。没有题面配对。"""
    quotes = defaultdict(list)
    heads = []
    refs, direct = [], []
    for j, s in enumerate(ps):
        for m in re.finditer(
            "第([一二三四五六七八九十])([一-鿿]{2,9})(?=[。，；：！？」])", s
        ):
            heads.append((j, m.start(2), m[1], m[2]))
        for m in re.finditer("「([一-鿿]{1,8})」", s):
            quotes[m[1]].append((j, m.start(1)))
        for m in re.finditer("[這那][兩二][一-鿿]{2}", s):
            refs.append((j, m.start(), m[0]))
        for m in re.finditer("「([^「」]+)」", s):
            direct.append((j, m.start(1), m[1]))
    pairs = set()
    titles = defaultdict(list)
    for (i, p, k, x), (j, t, w, y) in combinations(heads, 2):
        if k == w or x == y:
            continue
        shared = 0
        while shared < min(len(x), len(y)) and x[shared] == y[shared]:
            shared += 1
        if shared and shared < min(len(x), len(y)):
            pairs.add(frozenset((x[shared:], y[shared:])))
            titles[x[shared:]].append((i, p + shared))
            titles[y[shared:]].append((j, t + shared))
    matches = []
    for j, s in enumerate(ps):
        for m in re.finditer("[一-鿿]+", s):
            for left, right in product(titles, quotes):
                t = m[0]
                a, b = (j, m.start()), (j, m.end() - len(right))
                if (
                    t.startswith(left)
                    and t.endswith(right)
                    and len(t) > len(left) + len(right)
                    and any(z != a for z in titles[left])
                    and any(z != b for z in quotes[right])
                ):
                    matches.append(
                        (j, m.start(), left, t[len(left) : -len(right)], right)
                    )
    joined = []
    for a, b in combinations(matches, 2):
        if a[0] != b[0] or frozenset((a[2], b[2])) not in pairs:
            continue
        end = a[1] + sum(map(len, a[2:]))
        if ps[a[0]][end : b[1]] in {"，", "。", "；"}:
            joined.append((a, b))
    return heads, titles, quotes, refs, direct, matches, joined


def previous(ps):
    heads, titles, quotes, refs, direct, matches, joined = language(ps)
    print(
        "题头、候选两端、局部短引语、回指、总引号、逐句、成对",
        list(map(len, (heads, titles, quotes, refs, direct, matches, joined))),
    )
    print("两项回指", refs, "单句提议", matches)
    print(
        "前两条近引",
        [
            (j, n, [q[:14] for h, k, q in direct if (h, k) < (j, n)][-2:])
            for j, n, _ in refs
        ],
    )
    assert len(joined) == 1 and len(matches) == 3
    # 前文有两引，后面短引把两次相同的句尾中的字各复述一遍。
    echo = []
    for j, t, ref in refs:
        prev = [r for r in direct if r[:2] < (j, t)]
        aft = [r for r in direct if r[:2] > (j, t)]
        if len(prev) < 2 or not aft or aft[0][0] != j:
            continue
        parts = re.findall("[一-鿿]+", aft[0][2])
        if (
            len(parts) == 2
            and parts[0] == parts[1]
            and all(parts[0] in r[2] for r in prev[-2:])
        ):
            echo.append((ref, tuple(prev[-2:]), aft[0]))
    print("复现", echo)
    assert len(echo) == 1
    return joined[0], echo[0]


def tokens(tk, s):
    return tuple(tk.encode(s, add_special_tokens=False).ids)


def token_span(tk, s, start, end):
    enc = tk.encode(s, add_special_tokens=False)
    found = [k for k, (a, b) in enumerate(enc.offsets) if a < end and b > start]
    return found[0], found[-1] + 1


def proposal_value(ps):
    forms = {"即是": 1, "不是": 0, "便是": 1, "並非": 0}
    pairs = language(ps)[-1]
    if len(pairs) != 1 or any(w[3] not in forms for w in pairs[0]):
        return None
    return {a: (b, forms[op]) for _, _, a, op, b in pairs[0]}


def source_links(ps, a, b, tk):
    from check_quote_switches import load_sources

    (one, two), (ref, prior, echo) = previous(ps)
    docs = load_sources(a, b)
    sources = [[(rev, i) for rev, i, p in docs if t in p] for _, _, t in prior]
    assert sources == [[(1075085, 21)], [(12969985, 15)]]
    assert echo[2] == "難！難！" and all("無業游民" not in t for _, _, t in prior)
    assert all("無業游民" not in t for rev, i, t in docs if [(rev, i)] in sources)
    print("原典命中", sources)
    for j, terms in (
        (2, [ref, "可見", "無業游民"]),
        (3, ["一日不做事，一日不吃飯"]),
        (
            4,
            [
                "儒門、佛門",
                "這兩段話",
                "不外證明",
                "人人都要有正當職業",
                "人人都要不斷地勞作",
            ],
        ),
        (9, ["敬業即是責任心", "樂業即是趣味"]),
    ):
        print(
            j,
            [
                (t, token_span(tk, ps[j], ps[j].index(t), ps[j].index(t) + len(t)))
                for t in terms
            ],
        )
    # 交换句序只换字位。后半句错接保留回指与“難”，出处失效。
    first, second = (t for _, _, t in prior)
    j = prior[0][0]
    assert prior[1][0] == j and ps[j].count(first) == ps[j].count(second) == 1
    p, q = (x.split("，", 1) for x in (first, second))
    for u, v, expected in (
        (second, first, 2),
        (p[0] + "，" + q[1], q[0] + "，" + p[1], 0),
    ):
        edit = ps[j].replace(first, "#").replace(second, v).replace("#", u)
        seq = ps[:j] + [edit] + ps[j + 1 :]
        assert language(seq)[3] == language(ps)[3]
        assert all("難" in x for x in (u, v))
        assert sum(any(x in t for _, _, t in docs) for x in (u, v)) == expected
    assert one[:2] == (9, 67) and two[:2] == (9, 75)
    return one, two


def liang_pairs(ps, spans, tk):
    one, two = spans
    j, start = one[:2]
    end = two[1] + sum(map(len, two[2:]))
    subjects = [one[2], two[2]]
    objects = [one[4], two[4]]
    before, after = ps[j][:start], ps[j][end:]
    signs = ["即是", "不是"]
    rows = []
    for a, b, c, d in product(range(2), repeat=4):
        clause = (
            subjects[a]
            + signs[c]
            + objects[b]
            + "，"
            + subjects[1 - a]
            + signs[d]
            + objects[1 - b]
        )
        s = before + clause + after
        row = tokens(tk, s)
        assert len(row) == 73
        answer = {
            subjects[a]: (objects[b], 1 - c),
            subjects[1 - a]: (objects[1 - b], 1 - d),
        }
        proposal = proposal_value(ps[:j] + [s] + ps[j + 1 :])
        assert answer == proposal
        assert token_span(tk, s, start, start + len(clause)) == (45, 55)
        rows.append((row, answer, clause))
    assert rows[0][0] == tokens(tk, ps[j]) and len(set(t for t, _, _ in rows)) == 16
    anchors = (0, 12)
    together = []
    for n in anchors:
        base, answer, s = rows[n]
        fields = range(45, 55)
        edits = []
        for t, a, h in rows:
            dd = frozenset(
                i for i, (m, v) in enumerate(zip(base, t, strict=True)) if m != v
            )
            assert dd <= set(fields)
            cc = frozenset(p for p in subjects if a[p][1] != answer[p][1])
            if cc:
                edits.append(Edit(dd, cc, h))
        supports, extra, roles = verify_criterion(fields, edits)
        places = (47, 53) if n == 0 else (52, 47)
        assert supports == {frozenset(places)}
        assert grouped(frozenset(places), edits) == dict.fromkeys(places, frozenset())
        assert roles == set(zip(places, subjects, strict=True))
        for chosen in extra:
            assert grouped(chosen, edits) == {
                k: {subj} for k, subj in zip(places, subjects, strict=True)
            }
        assert extra == {frozenset((*places, k)) for k in (45, 51 if n == 0 else 50)}
        print(
            "原句或换序",
            s,
            "只保方向",
            [sorted(v) for v in supports],
            "可分别点名",
            sorted(sorted(v) for v in extra),
        )
        print("可归到哪个词", sorted(roles))
        if n == 0:
            alone = minimal_supports(fields, {subjects[0]}, edits)
            assert alone == {frozenset([47, k]) for k in (45, 51, 53)}
            only = [
                v.label
                for v in edits
                if v.diff & set(places) == {53} and subjects[0] in v.changed
            ]
            print("只问敬業", sorted(sorted(v) for v in alone), "靠第 53 位排掉", only)
        whole = []
        for t, a, h in rows:
            changed = frozenset(p for p in subjects if answer[p] != a[p])
            if changed:
                whole.append(
                    Edit(frozenset(i for i in fields if t[i] != base[i]), changed, h)
                )
        assert minimal_supports(fields, set(subjects), whole) == extra
        together.append(extra)
    assert not set.intersection(*together)
    # 在所有起点间共享同一组固定位置，必须分开任意异答对。
    allpairs = []
    for (t, a, h), (u, b, k) in combinations(rows, 2):
        if a != b:
            allpairs.append(
                Edit(
                    frozenset(i for i in fields if t[i] != u[i]),
                    frozenset("X"),
                    h + " / " + k,
                )
            )
    shared = minimal_supports(fields, set("X"), allpairs)
    assert shared == {frozenset([45, 47, 52, 53]), frozenset([47, 50, 51, 52, 53])}
    print("16 版共用的绝对地址", sorted(sorted(v) for v in shared))
    for s in (
        "敬業便是責任心；樂業並非趣味",
        "敬業即是責任心，樂業亦然",
        "敬業即是責任心，我卻以為樂業即是趣味",
        "敬業即是責任心，樂業即是責任心",
        "敬業未必就是責任心，樂業就是趣味",
    ):
        print(
            "域外另查", s, proposal_value(ps[:j] + [before + s + after] + ps[j + 1 :])
        )
    # 这批地址是预先给定的读法，同一次否定在两版中搬家。
    for i in (0, 12):
        assert rows[i][1] == rows[0][1]
        print(
            "同一项否定",
            [
                (k, rows[k][2], [z for z in fields if rows[i][0][z] != rows[k][0][z]])
                for k in (i + 1, i + 2)
            ],
        )


def hu_pair(pdf, rmd, tk):
    import fitz
    from check_hu import checked, contrasts

    with fitz.open(checked(pdf, 1)) as f:
        pages = [" ".join(normalize("NFKC", p.get_text()).split()) for p in f]
    # 成稿中分开在两页找方法和报告。这里只做定位复核。
    for j, locators in (
        (
            16,
            [
                "goodself−neutralselfand",
                "goodother−neutralother",
                "difference between these differences",
            ],
        ),
        (
            22,
            [
                "The difference between these two effects",
                "RTs in matched trials",
                "the effect (median = -8",
                "the effect (median = 12",
                "The difference between these 436 effects",
            ],
        ),
    ):
        s = pages[j - 1]
        print(
            j,
            [(q, token_span(tk, s, s.index(q), s.index(q) + len(q))) for q in locators],
        )
    src = [""] + checked(rmd, 0).read_text(encoding="utf-8").splitlines()
    ops, call = contrasts(src, 1519, 1530, 1613)
    target = call[2]
    args = ops[target]
    cols = list(ops)
    assert args == tuple(call[:2]) == (cols[0], cols[3])
    opposite = cols[6:8]

    # 第一处既定目标的两种等值算法，第二处检验实际选取的列。
    def expand(name, ops):
        from collections import Counter

        if name not in ops:
            return Counter({name: 1})
        a, b = ops[name]
        ans = expand(a, ops)
        ans.subtract(expand(b, ops))
        return ans

    kept = []
    for change_op, change_call in product(range(2), repeat=2):
        lines = src[:]
        if change_op:
            lines[1528] = lines[1528].replace(" - ".join(args), " - ".join(opposite))
        if change_call:
            lines[1613] = lines[1613].replace("4, 7, 13", "10, 11, 13")
        temp, selected = contrasts(lines, 1519, 1530, 1613)
        assert expand(target, temp) == expand(target, ops)
        assert (temp[target] != args) == bool(change_op)
        assert (selected != call) == bool(change_call)
        d = frozenset(k for k in [1528, 1613] if lines[k] != src[k])
        c = frozenset(
            q
            for q, c in (
                ("直接操作数", temp[target] != args),
                ("检验选列", selected != call),
            )
            if c
        )
        assert (list(temp[target]) == selected[:2]) == (change_op == change_call)
        if d:
            kept.append(Edit(d, c, str((change_op, change_call))))
    assert verify_criterion([1528, 1613], kept)[2] == {
        (1528, "直接操作数"),
        (1613, "检验选列"),
    }
    for j, look in ((1528, [" - ".join(args)]), (1613, ["4, 7, 13"])):
        print(
            j,
            [
                (q, token_span(tk, src[j], src[j].index(q), src[j].index(q) + len(q)))
                for q in look
            ],
        )
    print("直接采用与一同检验", args, call, "同值替代", opposite)


def real(p, a, b, tok, manuscript, source):
    from tokenizers import Tokenizer
    from check_open_questions import paragraphs

    assert (
        sha256(tok.read_bytes()).hexdigest()
        == "fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927"
    )
    tk = Tokenizer.from_file(str(tok))
    ps = paragraphs(p, "2027137")
    spans = source_links(ps, a, b, tk)
    liang_pairs(ps, spans, tk)
    hu_pair(manuscript, source, tk)


if __name__ == "__main__":
    if not __debug__ or len(argv) not in (1, 7):
        raise SystemExit(__doc__)
    local()
    if len(argv) > 1:
        real(*map(Path, argv[1:]))
