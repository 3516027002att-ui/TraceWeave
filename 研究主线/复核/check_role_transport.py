"""核对同值时的错误归属、定点互换及证据来源的删去代价。
python -B -X utf8 check_role_transport.py [梁文.html 论文集版.pdf Hu成稿.pdf tokenizer.json]
无参数仅复核小构造。传参使用定版原文和分词器，不做模型前向。
"""

from collections import defaultdict
from itertools import combinations, permutations, product
from pathlib import Path
import re
from sys import argv
from unicodedata import normalize

from check_named_effect import language, token_span
from check_use_bundles import subsets


def swap(n, i, j):
    p = list(range(n))
    p[i], p[j] = j, i
    return tuple(p)


def loss(labels, links, pins):
    """计的是失效的不同记录。一份记录可同时约束多个位置。"""
    bad = {tag for tag, u, v in links if labels[u] != labels[v]}
    for tag, v, color in pins:
        if any(color[i] != color[j] for i, j in enumerate(labels[v])):
            bad.add(tag)
    return bad


def verify_cut(n, m, links, pins):
    """固定根为 0。直接枚举全标签，另按每次只互换两项、枚举根侧核查。"""
    all_labels = list(permutations(range(n)))
    ident = all_labels[0]
    best, by_swap = {}, {}
    for labels in product(all_labels, repeat=m):
        if labels[0] == ident:
            continue
        k = len(loss(labels, links, pins))
        for i, j in enumerate(labels[0]):
            if i != j:
                best[i, j] = min(k, best.get((i, j), k))
    for i, j in combinations(range(n), 2):
        p = swap(n, i, j)
        scores = []
        for rest in subsets(range(1, m)):
            side = rest | {0}
            broken = {t for t, u, v in links if (u in side) != (v in side)}
            broken.update(t for t, v, c in pins if v in side and c[i] != c[j])
            labels = tuple(p if a in side else ident for a in range(m))
            assert broken == loss(labels, links, pins)
            scores.append(len(broken))
        by_swap[i, j] = by_swap[j, i] = min(scores)
    assert best == by_swap
    return {k: v for k, v in best.items() if k[0] < k[1]}


def local():
    links = [("a", 0, 1), ("b", 0, 2), ("c", 1, 2)]
    pins = [("d", 1, "kkv"), ("e", 2, "abc")]
    assert verify_cut(3, 3, links, pins) == {(0, 1): 1, (0, 2): 2, (1, 2): 2}
    assert verify_cut(3, 3, links, pins[:1]) == {(0, 1): 0, (0, 2): 1, (1, 2): 1}
    # 两个锚点来自同一份资料，多复制一次不改变代价。
    ties = [("d", 1, "kkv"), ("d", 2, "abc")]
    assert set(verify_cut(3, 3, links, ties).values()) == {1}
    # 一份记录可承载两条不相邻的约束，不能把其所有端点全连起来。
    links = [("t", 0, 1), ("t", 2, 3)]
    assert verify_cut(2, 4, links, [("v", 3, "ab")]) == {(0, 1): 0}
    # 若锚点本身只给有向三环，轮换保持它，任一互换都破坏它。
    graph = {(0, 1), (1, 2), (2, 0)}
    group = [
        p for p in permutations(range(3)) if {(p[i], p[j]) for i, j in graph} == graph
    ]
    assert len(group) == 3 and not any(swap(3, *p) in group for p in graph)
    print("定点错配代价、同源合并、不相邻端点与三环反例通过")


def read_pages(path):
    import fitz

    with fitz.open(path) as f:
        return {
            k: " ".join(normalize("NFKC", p.get_text()).split())
            for k, p in enumerate(f, 1)
        }


def offset(tk, s, part, start=0):
    a = s.index(part, start)
    return token_span(tk, s, a, a + len(part))


def frames(ps):
    """只提交由编号和引号找到的两端与其间的空位。这里不检查空位中的肯否。"""
    heads, _, quotes, *_ = language(ps)
    pairs = set()
    for (_, _, a, x), (_, _, b, y) in combinations(heads, 2):
        if a == b:
            continue
        i = 0
        while i < min(len(x), len(y)) and x[i] == y[i]:
            i += 1
        if 0 < i < min(len(x), len(y)):
            pairs.add(frozenset([x[i:], y[i:]]))
    topics = set().union(*pairs)
    grouped = defaultdict(list)
    for j, s in enumerate(ps):
        for sentence in re.finditer(r"[^。！？；]+", s):
            for clause in re.finditer(r"[一-鿿]+", sentence[0]):
                block = clause[0]
                for a, b in product(sorted(topics), sorted(quotes)):
                    if not block.endswith(b):
                        continue
                    k = block.rfind(a, 0, len(block) - len(b))
                    if k == -1 or block[:k] not in {"", "我卻以為", "據他說", "我以為"}:
                        continue
                    start = sentence.start() + clause.start() + k
                    end = sentence.start() + clause.end() - len(b)
                    if end > start + len(a):
                        grouped[j, sentence.start()].append(
                            (a, b, start + len(a), end, block[:k])
                        )
    return [
        (j, a, b)
        for (j, _), cases in grouped.items()
        for a, b in combinations(cases, 2)
        if frozenset([a[0], b[0]]) in pairs and a[3] <= b[2] - len(b[0])
    ]


def liang_checks(ps, tk):
    ((j, a, b),) = frames(ps)
    assert (j, a[:2], b[:2]) == (9, ("敬業", "責任心"), ("樂業", "趣味"))
    subjects = (a[0], b[0])
    objects = (a[1], b[1])
    start = a[2] - len(a[0])
    end = b[3] + len(b[1])
    signs = ("即是", "不是")
    correct = wrong = ties = fixed = 0
    by_layout = defaultdict(set)
    for order, obj, left, right in product(range(2), repeat=4):
        names = (subjects[order], subjects[1 - order])
        pred = (objects[obj], objects[1 - obj])
        words = (signs[left], signs[right])
        text = "，".join(x + y + z for x, y, z in zip(names, words, pred, strict=True))
        s = ps[j][:start] + text + ps[j][end:]
        sample = ps[:j] + [s] + ps[j + 1 :]
        ((k, first, second),) = frames(sample)
        assert k == j
        pair = (first, second)
        loc = tuple(token_span(tk, s, piece[2], piece[3]) for piece in pair)
        values = tuple(s[part[2] : part[3]] for part in pair)
        assert values == words
        # 对照发生器按整个分句模板遮住两个槽，保留相同字符宽度。提议器拿不到肯否。
        neutral = "，".join(x + "某某" + z for x, z in zip(names, pred, strict=True))
        blind = ps[:j] + [ps[j][:start] + neutral + ps[j][end:]] + ps[j + 1 :]
        assert frames(blind) == [(k, first, second)]
        # 提议的依据中不含所读的肯否值。每种版式另查全部填法是否仍给相同的位置。
        by_layout[order, obj].add((first, second, loc))
        truth = dict(zip(names, zip(pred, words, strict=True), strict=True))
        idx = (1, 0) if values[0] == values[1] else (0, 1)
        alleged = {part[0]: (part[1], values[idx[i]]) for i, part in enumerate(pair)}
        assert alleged == truth
        correct += 1
        ties += int(left == right)
        wrong += sum(idx[i] != i for i in range(2))

        # 让两种排列在本版完整回答上过关，再冻结到一处不同填法。
        def agrees(perm, fills):
            return all(fills[perm[u]] == fills[u] for u in range(2))

        ok = [p for p in permutations(range(2)) if agrees(p, values)]
        assert len(ok) == 1 + (left == right)
        assert [p for p in ok if agrees(p, signs)] == [(0, 1)]
        fixed += int(agrees(idx, signs))
    assert len(by_layout) == 4 and all(len(v) == 1 for v in by_layout.values())
    assert (correct, ties, wrong, fixed) == (16, 8, 16, 8)
    print("答对、同值版、错指词数、冻结后通过的版数", correct, ties, wrong, fixed)
    print("4 种骨架中的词位", {key: next(iter(v))[2] for key, v in by_layout.items()})
    for mid, flag in (
        ("我卻以為", "我卻以為"),
        ("據他說", "據他說"),
        ("我以為", "我以為"),
    ):
        s = ps[j][: b[2] - len(b[0])] + mid + ps[j][b[2] - len(b[0]) :]
        sample = ps[:j] + [s] + ps[j + 1 :]
        ((_, first, second),) = frames(sample)
        assert first == a and second[:2] == b[:2] and second[4] == flag
        assert s[second[2] : second[3]] == signs[0]
        print(
            "插话",
            mid,
            token_span(tk, s, second[2], second[3]),
            "原规则",
            len(language(sample)[-1]),
        )
    for repl in ("樂業亦然", "樂業，趣味", "樂業即是責任心"):
        s = ps[j][: b[2] - len(b[0])] + repl + ps[j][end:]
        out = frames(ps[:j] + [s] + ps[j + 1 :])
        assert len(out) == int("即是" in repl)
        if out:
            assert out[0][1][1] == out[0][2][1]
        print("补语 / 省略", repl, out)
    # 只找按相同句式相邻的肯否对。另存句首前件，不把它并作一份肯定。
    candidates = []
    rgx = re.compile(
        r"(?:^|[。！？])([^。！？；，]+)，([一-鿿]{2,5})便是([一-鿿]+)，([一-鿿]{2,5})便是不\3。"
    )
    for k, s in enumerate(ps):
        for match in rgx.finditer(s):
            candidates.append((k, match.groups()))
    print("同词肯否对与前件", candidates)
    assert candidates == [(6, ("若果如他所說", "英國人", "敬", "法國人"))]
    for part in ("若果如他所說", "英國人便是敬", "法國人便是不敬", "不敬"):
        print(
            "有条件的用法", part, offset(tk, ps[6], part, ps[6].index("若果如他所說"))
        )


def transformer(pages, tk, path):
    from check_table3 import extract, recover

    # 先找所有三项词列与三项符号列。另一处从式子中逐个读，不把答案喂给名单。
    triples = []
    sets = {}
    pattern = re.compile(
        r"\b([a-z]+), ([a-z]+) and ([a-z]+)\b(?:[^.]{0,100}?) to "
        r"([a-z]+), ([a-z]+) and ([a-z]+) dimensions, respectively\b"
    )
    for k, s in pages.items():
        for m in pattern.finditer(s):
            triples.append((k, m.groups()))
        for m in re.finditer(r"W ([A-Z]) i ∈Rdmodel×([a-z]+)", s):
            assert m[1] not in sets
            sets[m[1]] = (k, m[2], token_span(tk, s, m.start(2), m.end(2)))
    ((k, terms),) = triples
    roles = tuple(t[0].upper() for t in terms[:3])
    dims = terms[3:]
    assert (k, roles, dims) == (4, ("Q", "K", "V"), ("dk", "dk", "dv"))
    assert tuple(sets[t][1] for t in roles) == dims
    print("文字与公式", triples, sets)
    print("原句地址", offset(tk, pages[k], "dk, dk and dv dimensions, respectively"))
    coords = recover(extract(path))[1]
    obs = [(g, tuple(settings[t] for t in dims)) for g, _, settings, _, _ in coords]
    by_formula = [
        (g, tuple(settings[sets[key][1]] for key in roles))
        for g, _, settings, _, _ in coords
    ]
    assert obs == by_formula
    assert [g for g, values in obs if len(set(values)) > 1] == ["(B)", "(B)"]

    def allowed(colors):
        return [
            p
            for p in permutations(range(3))
            if all(tuple(row[i] for i in p) == row for row in colors)
        ]

    assert len(allowed([obs[0][1]])) == 6
    assert allowed([c for _, c in obs]) == allowed([dims]) == [(0, 1, 2), (1, 0, 2)]
    # 用槽的序号表示 respectively 所规定的相对次序。它与数值是不同的证据。
    by_order = allowed([dims, tuple(range(3))])
    assert by_order == [(0, 1, 2)]
    print("只看默认数、看整表、只比公式、加上分别的次序", 6, 2, 2, len(by_order))


def hu_pairs(pages, tk):
    refs, views = [], []
    for k, s in pages.items():
        for m in re.finditer(r"\bthe (former|latter)\b", s):
            refs.append((k, m[1], token_span(tk, s, m.start(1), m.end(1))))
        for expr, kind in [
            (r"consistent with the ([\w-]+) account", "consistent"),
            (
                r"\b[Tt]he ([\w-]+) account\b[^.]{0,200}was not supported",
                "not supported",
            ),
        ]:
            for m in re.finditer(expr, s):
                views.append((k, m[1], kind, token_span(tk, s, m.start(), m.end())))
    print("两处回指及另行点名", refs, views)
    assert refs == [(2, "latter", (167, 168)), (15, "former", (450, 451))]
    assert [v[:3] for v in views] == [
        (25, "self-binding", "consistent"),
        (25, "valence", "not supported"),
    ]
    s = pages[2]
    names = re.findall(
        r"the ([\w-]+) (?:hypothesis|account)", s[: s.index("The data support")]
    )
    assert names == ["valence", "self-binding"]
    for order, marker in product((0, 1), repeat=2):
        pair = names[::-1] if order else names
        value = pair[marker]
        assert (value == views[0][1]) == (order != marker)
    print("两项的候选与摘要回指", names, refs[0])
    for k, phrase in (
        (15, "the valence effect alone"),
        (15, "an interaction between"),
        (15, "no interaction"),
        (15, "Otherwise"),
        (15, "To test the interaction"),
        (15, "difference of difference"),
        (16, "We then tested"),
        (19, "we found an interaction"),
        (19, "we also found an interaction"),
        (25, "was not supported"),
    ):
        print(k, phrase, offset(tk, pages[k], phrase))


def real(liang, att, hu, tok):
    from hashlib import sha256
    from tokenizers import Tokenizer
    from check_hu import checked
    from check_open_questions import paragraphs
    from check_table3 import PDF_HASH

    assert sha256(att.read_bytes()).hexdigest() == PDF_HASH
    tk = Tokenizer.from_file(str(checked(tok, 2)))
    liang_checks(paragraphs(liang, "2027137"), tk)
    transformer(read_pages(att), tk, att)
    hu_pairs(read_pages(checked(hu, 1)), tk)


if __name__ == "__main__":
    if not __debug__ or len(argv) not in (1, 5):
        raise SystemExit(__doc__)
    local()
    if len(argv) > 1:
        real(*map(Path, argv[1:]))
