"""从两篇中文定版原文寻找平行表述和竞争填词，核对可分别修改的范围。
python -B -X utf8 check_ellipsis_roles.py 拿来主义.html 中国人失掉自信力了吗.html tokenizer.json
只供核对开发例。不读模型参数，不把程序的填词试验当成语义金标。
"""

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from itertools import combinations, product
from pathlib import Path
import re
from sys import argv

from tokenizers import Tokenizer
from check_hu import checked
from check_luxun import article

NALAI = "01b0d46ff0db479c874807672104fe08b5e6ace8f0478eb5c5006e59e18f6efb"
ZIXIN = "843fc1e0b0897bef4de47ea305d16ef62fcc03d25315c60f51677aa77763b5aa"
RUN = re.compile("[一-鿿]+")
SENT = re.compile("[^。！？\n]+")


@dataclass(frozen=True, order=True)
class Match:
    i: int
    j: int
    left: str | tuple
    right: str | tuple
    core: str | tuple
    cross: bool


def frames(chunks):
    """在段内试拆 X G Y，再按 (G,X,Y) 查同序或错接配对。未指定长度和对象。"""
    index = defaultdict(list)
    for i, row in enumerate(chunks):
        for k in range(1, len(row) - 1):
            for r in range(k + 1, len(row)):
                x, g, y = row[:k], row[k:r], row[r:]
                index[g, x, y].append(i)
    same = defaultdict(list)
    out = []
    for (g, x, y), loc in index.items():
        if x == y:
            same[g].extend((i, x) for i in loc)
        else:
            for i, j in product(loc, index.get((g, y, x), ())):
                if i < j:
                    out.append(Match(i, j, x, y, g, True))
    for g, rows in same.items():
        for (i, x), (j, y) in combinations(sorted(rows), 2):
            if i != j and x != y:
                out.append(Match(i, j, x, y, g, False))
    return sorted(out)


def propose(text, quote=True):
    """先隔开含通用对比标志的句子。定位时不把隔开的两侧拼成新串。"""
    visible = "".join(
        " " * len(m[0]) if "而不" in m[0] else m[0]
        for m in re.finditer(r"[^。！？\n]+|[。！？\n]", text)
    )
    assert len(text) == len(visible)
    parts = list(RUN.finditer(visible))
    for pair in frames([m[0] for m in parts]):
        i, j = pair.i, pair.j
        if not i or not j:
            continue
        prev = parts[i - 1], parts[j - 1]
        if prev[0][0] != prev[1][0] or j == i + 1:
            continue
        prefix = visible[: prev[0].start()]
        if quote:
            pool = Counter(re.findall("「([一-鿿]{2,})」", prefix))
        else:
            pool = Counter(
                s[k : k + n]
                for s in RUN.findall(prefix)
                for n in range(2, len(prev[0][0]) + 1)
                for k in range(len(s) - n + 1)
            )
        repeated = sorted(w for w in pool if pool[w] >= 2)
        for a, b in product((w for w in repeated if w in prev[0][0]), repeated):
            if len(a) != len(b):
                continue
            if sum(u != v for u, v in zip(a, b, strict=True)) != 1:
                continue
            for start in range(len(prev[0][0]) - len(a) + 1):
                if prev[0][0][start : start + len(a)] == a:
                    yield (
                        pair,
                        prev[0][0],
                        a,
                        b,
                        pool[a],
                        pool[b],
                        tuple(m.start() + start for m in prev),
                        tuple(m.span() for m in (prev[0], parts[i], prev[1], parts[j])),
                    )


def raw_tokens(text, tk):
    """从整文分词结果提取汉字段，分词跨汉字段边界时拒绝截取。"""
    e = tk.encode(text, add_special_tokens=False)
    chunks = []
    seam = []
    for j, m in enumerate(RUN.finditer(text)):
        ids = [i for i, (s, t) in enumerate(e.offsets) if s < m.end() and t > m.start()]
        assert ids == list(range(ids[0], ids[-1] + 1))
        sub = tuple(e.ids[ids[0] : ids[-1] + 1])
        if tk.decode(list(sub)) != m[0]:
            seam.append(j)
            sub = ()
        chunks.append(sub)
    return e, chunks, seam


def loc(e, s, t):
    ids = [i for i, (u, v) in enumerate(e.offsets) if v > s and u < t]
    return ids[0], ids[-1] + 1


def replace_two(text, cuts, new):
    for (s, t), sub in sorted(zip(cuts, new, strict=True), reverse=True):
        text = text[:s] + sub + text[t:]
    return text


def relaxed_pairs(text):
    """放宽到 X G X 对 Y H Y，保留 G 与 H 的原样，暂不解释其关系。"""
    rows = []
    for i, m in enumerate(RUN.finditer(text)):
        s = m[0]
        for k in range(1, (len(s) + 1) // 2):
            if s[:k] == s[-k:]:
                rows.append((i, s[:k], s[k:-k]))
    return rows, [
        (u, v) for u, v in combinations(rows, 2) if u[0] != v[0] and u[1] != v[1]
    ]


def repair(text):
    """只检验字面结构能否找回。两边读最近的候选前件，再保留上一处共管的备选。
    返回每个命中前件的位置与所嵌前文引词，不据此授予作用域。
    """
    runs = list(RUN.finditer(text))
    for left, right in relaxed_pairs(text)[1]:
        i, j = left[0], right[0]
        pool = Counter(re.findall("「([一-鿿]{2,})」", text[: runs[i].start()]))
        words = {w for w, n in pool.items() if n >= 2}

        def mentions(m):
            return [
                (m.start() + a, w)
                for w in sorted(words)
                for a in range(len(m[0]) - len(w) + 1)
                if m[0][a : a + len(w)] == w
            ]

        # 各向前限两段，第二处不超过上一主句。这里只记候选，不保证句界和辖域。
        before = [row for m in runs[max(0, i - 2) : i] for row in mentions(m)]
        inside = [row for m in runs[max(i + 1, j - 2) : j] for row in mentions(m)]
        if before:
            yield (left, right, tuple(before), tuple(inside))


def local_record(sentence):
    """按两段“含格、主句”的普通分组，取原句字面记录。只核局部排列。"""
    blocks = sentence.removesuffix("。").split("，")
    if len(blocks) != 4:
        return None
    out = {}
    for first, last in zip(blocks[::2], blocks[1::2], strict=True):
        c = re.fullmatch("沒有(.+)的", first)
        z = re.fullmatch("(.+?)(?:不能|無法)自成為新(.+)", last)
        if not c or not z or z[1] in out:
            return None
        out[z[1]] = (c[1], z[2])
    return out


def changes(nalai, guard, head, tail, a, b):
    rows, pairs = relaxed_pairs(nalai)
    print("放开谓语", rows, "成对数", len(pairs))
    assert [(i, w) for i, w, _ in rows] == [
        (177, "主人"),
        (178, "宅子"),
        (184, "人"),
        (186, "文藝"),
    ]

    def original(body):
        start = nalai.index(guard + "，" + head)
        end = nalai.index("。", start) + 1
        return nalai[:start] + body + nalai[end:]

    def aligned(s):
        print("放宽规则", list(repair(s)))
        return [
            (lhs[1], rhs[1], tuple(y for _, y in before), tuple(y for _, y in inside))
            for lhs, rhs, before, inside in repair(s)
        ]

    assert ("人", "文藝", (a,), (a,)) in aligned(nalai)
    values = []
    for u, v in product((a, b), repeat=2):
        g, h = guard.replace(a, u), guard.replace(a, v)
        s = "，".join([g, head, h, tail]) + "。"
        r = local_record(s)
        assert r == {"人": (u, "人"), "文藝": (v, "文藝")}
        values.append(r)
        assert r == local_record("，".join([h, tail, g, head]) + "。")
        assert ("人", "文藝", (u,), (v,)) in aligned(original(s))
    shared = "，".join([guard, head, tail]) + "。"
    assert local_record(shared) is None
    assert ("人", "文藝", (a,), ()) in aligned(original(shared))
    switch = nalai.replace(head, head.replace("不能", "無法"))
    assert ("人", "文藝", (a,), (a,)) in aligned(switch)
    for label, alt, strict, wide in [
        ("共用", "缺了拿來這一步，人不能自成為新人，文藝也不能自成為新文藝。", 0, 1),
        (
            "插入关联词",
            "若沒有拿來，那麼人不能自成為新人，文藝不能自成為新文藝。",
            0,
            0,
        ),
        ("转述", guard + "，" + head + "，據說，" + guard + "，" + tail + "。", 1, 1),
        (
            "否定移位",
            guard
            + "，"
            + head
            + "，"
            + guard
            + "，"
            + tail.replace("不能", "未必能")
            + "。",
            0,
            1,
        ),
        (
            "另换语气",
            guard
            + "，"
            + head
            + "，"
            + guard
            + "，"
            + tail.replace("不能", "不難")
            + "。",
            0,
            1,
        ),
        (
            "跨句",
            guard
            + "，"
            + head
            + "。先看宅子，也看鴉片，然後再論文藝。"
            + guard
            + "，"
            + tail
            + "。",
            1,
            1,
        ),
    ]:
        t = original(alt)
        assert (len(list(propose(t))), len(list(repair(t)))) == (strict, wide)
        print(label, alt, strict, wide)
    # 将两处条件的写法锁在一起，只剩两份。答“末项一处的条件”并不需要锁死本处。
    for p, domain in [("两处各自可改", values), ("只准同步", values[::3])]:
        for subject in ("人", "文藝"):
            possible = [
                k
                for k in ("人", "文藝")
                if all(r[k][0] != a or r[subject][0] == a for r in domain)
            ]
            assert possible == ([subject] if len(domain) == 4 else ["人", "文藝"])
            print(p, subject, "单独取任一位置可答", possible)
    # 对于“至少一处明说拿来”，除两处同为送来之外都能通过。
    assert [any(u == a for u, w in r.values()) for r in values] == [
        True,
        True,
        True,
        False,
    ]
    # 真的把同一条缩写展开为一处共同前件时，两种分别单改的局部记录都不可得。
    assert [r["人"][0] == r["文藝"][0] for r in values] == [True, False, False, True]
    print("移除文艺这一处明说的条件，只能确认另一处仍在，保留辖域歧义。")


def real(nalai, zixin, tk):
    for s in [zixin, nalai]:
        raw = RUN.findall(s)
        e, chunks, seam = raw_tokens(s, tk)
        exact = [tuple(tk.encode(st, add_special_tokens=False).ids) for st in raw]
        print(
            "汉字段、字级候选、跨边界数、整篇词位候选、分段重切候选",
            len(raw),
            frames(raw),
            len(seam),
            frames(chunks),
            frames(exact),
        )
        assert not frames(exact) and not frames(chunks)
    assert not frames(RUN.findall(zixin))
    assert not list(propose(zixin))
    (original,) = frames(RUN.findall(nalai))
    (offer,) = propose(nalai)
    (hit, guard, a, b, na, nb, starts, spans) = offer
    assert original == Match(184, 186, "人", "文藝", "不能自成為新", False)
    assert hit == replace(original, i=177, j=179)
    assert [
        m.span()
        for j, m in enumerate(RUN.finditer(nalai))
        if j in (original.i, original.j)
    ] == list(spans[1::2])
    assert (guard, a, b, na, nb) == ("沒有拿來的", "拿來", "送來", 2, 2)
    bare = list(propose(nalai, False))
    assert len(bare) == 7 and {r[2] for r in bare} == {"拿來", "來的"}
    held = [m[0] for m in SENT.finditer(nalai) if "而不" in m[0]]
    print("前文候选", offer, [(row[2], row[3]) for row in bare], "隔开", held)
    assert len(held) == 1
    assert "是「" + b + "」的，而不是「" + a + "」的" in held[0]
    assert starts == (1258, 1273)
    assert len(e.ids) == 953
    assert [loc(e, s, s + len(a)) for s in starts] == [(926, 928), (936, 938)]
    assert [loc(e, *p) for p in spans] == [
        (925, 928),
        (929, 934),
        (935, 938),
        (939, 947),
    ]
    for j in (926, 936):
        assert tk.decode(e.ids[j : j + 2]) == "拿來的"
    print("两种末项", [(i, tk.decode([e.ids[i]])) for i in range(929, 947)])
    assert tk.decode([e.ids[933]]) == "新人"
    assert tk.decode(e.ids[944:947]) == "新文藝"
    cuts = [(s, s + len(a)) for s in starts]
    substitutions = {}
    for row in product((a, b), repeat=2):
        alt = replace_two(nalai, cuts, row)
        enc = tk.encode(alt, add_special_tokens=False)
        diff = [
            i for i, (u, v) in enumerate(zip(e.ids, enc.ids, strict=True)) if u != v
        ]
        assert diff == [k for k, z in zip((926, 936), row, strict=True) if z == b]
        assert frames(RUN.findall(alt)) == [original]
        assert bool(list(propose(alt))) == (row[0] == row[1])
        substitutions[row] = diff
    print("重新分词后逐版差异", substitutions)
    # 先提议再冻结两处。不准在不再同词时重新要求候选仍有重复。
    left, head, right, tail = (nalai[s:t] for s, t in spans)
    x, y, g = hit.left, hit.right, hit.core
    assert left == right and head == x + g + x and tail == y + g + y
    changes(nalai, guard, head, tail, a, b)
    for label, pieces in [
        ("互换整项", (left, tail, right, head)),
        ("单改一处条件", (left, head, right.replace(a, b), tail)),
        ("插入别句", (left, head + "。下文另說", right, tail)),
        ("只交换末项", (left, x + g + y, right, y + g + x)),
        ("删去第二次条件", (left, head, "", tail)),
        ("并列合写", (left + "，以下兩項均如此", head, "", tail)),
        ("谓语换词", (left, head.replace("不能", "無法"), right, tail)),
    ]:
        p = (
            nalai[: spans[0][0]]
            + "，".join(w for w in pieces if w)
            + nalai[spans[-1][1] :]
        )
        pairs = frames(RUN.findall(p))
        print(label, pairs, "含同前件的提议数", len(list(propose(p))))
        assert len(pairs) == (label != "谓语换词")
        if pairs:
            assert pairs[0].cross == (label == "只交换末项")
    alt = replace_two(nalai, cuts, ("取捨", a))
    other = tk.encode(alt, add_special_tokens=False)
    assert loc(other, starts[1], starts[1] + 2) == (937, 939)
    print(
        "将第一处改为取捨，第二处的原文字符没动，词位改为",
        loc(other, starts[1], starts[1] + 2),
    )


if __name__ == "__main__":
    if len(argv) != 4 or not __debug__:
        raise SystemExit(__doc__)
    real(
        article(Path(argv[1]), NALAI),
        article(Path(argv[2]), ZIXIN),
        Tokenizer.from_file(str(checked(Path(argv[3]), 2))),
    )
