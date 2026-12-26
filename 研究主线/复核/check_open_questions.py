"""第 4.50 节。两篇已看过的演讲稿。不作模型前向或人工评分。
python -B -X utf8 check_open_questions.py --liang FILE --lu FILE [--tokenizer JSON]
正文先独立提出候选。具体例子只在后续检查中使用，仍属开发资料。
不指定材料时只检查两个构造的问答。--all 输出未经截断的候选。
"""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path
import re
from typing import NamedTuple

DIGESTS = {
    "2027137": "c9694fd26ea9756e48783896651f654743370ac2ca393fffd7ec99264853f84e",
    "1953586": "7a287e16c9eadf40f98a4ba87c5719603ade1dd121b73d89f00fbc77e80743e1",
}
HAN = re.compile("[一-鿿]+")


def paragraphs(path, rev):
    from bs4 import BeautifulSoup
    root = BeautifulSoup(path.read_text(encoding="utf-8"), "html.parser")
    text = max(root.select(".mw-parser-output"), key=lambda e: len(e.select("p")))
    for node in text.select("sup,.reference,.mw-editsection,.licenseContainer"):
        node.decompose()
    ps = [node.get_text().strip() for node in text.find_all("p") if node.get_text().strip()]
    if sha256("\n".join(ps).encode()).hexdigest() != DIGESTS[rev]:
        raise ValueError("正文不同 "+rev)
    return ps


class Piece(NamedTuple):
    p: int
    x: int
    text: str

    @property
    def at(self):
        return self.p, self.x

    def sub(self, i, w):
        return Piece(self.p, self.x+i, self.text[i:i+w])


def pieces(ps, narrow):
    stop = "。！？" + "；"*narrow
    return [Piece(j, m.start(), m[0]) for j, p in enumerate(ps)
            for m in re.finditer(f"[^{stop}]+[{stop}]?", p)]


def headers(ps):
    # 只认问号。问号后到第一个分隔符，若又是一个问句先不算作答句。
    for q in pieces(ps, True):
        if not q.text.endswith("？"):
            continue
        start = q.x + len(q.text)
        m = re.match(r"[」—]*([^，。；！？：]+)([，。；！？：]|$)", ps[q.p][start:])
        if m and m[2] != "？" and HAN.search(m[1]):
            yield q, Piece(q.p, start+m.start(1), m[1])


class Trace(NamedTuple):
    a: Piece
    b: Piece


def link(pieces):
    """双字索引，仅向两端扩展在两段均连续的实际出现。相同字串保留各次身份。"""
    edges = defaultdict(set)
    ix = defaultdict(list)
    for u in pieces:
        groups = list(HAN.finditer(u.text))
        for match in groups:
            s = match[0]
            for i in range(len(s)-1):
                for v, a, t, j in ix[s[i:i+2]]:
                    if i and j and s[i-1] == t[j-1]:
                        continue
                    k = 2
                    while i+k < len(s) and j+k < len(t) and s[i+k] == t[j+k]:
                        k += 1
                    x, y = u.sub(match.start()+i, k), v.sub(a+j, k)
                    edges[u, v].add(Trace(x, y))
                    edges[v, u].add(Trace(y, x))
        for match in groups:
            s = match[0]
            for i in range(len(s)-1):
                ix[s[i:i+2]].append((u, match.start(), s, i))
    return edges


def apart(x, y):
    return x.x + len(x.text) < y.x or y.x + len(y.text) < x.x


def double(edges, ordered):
    for a, b in combinations(sorted(edges), 2):
        if a.a.text == b.a.text or not apart(a.a, b.a) or not apart(a.b, b.b):
            continue
        if ordered and (a.a.x < b.a.x) != (a.b.x < b.b.x):
            continue
        yield a, b


def proposals(ps, ordered=False, separate=False):
    # 两个问后开头复现两处成分。
    h = dict((a, q) for q, a in headers(ps))
    same = [(h[u], h[v], a, b) for (u, v), ed in link(h).items() if u < v
            for a, b in double(ed, ordered)]
    # 问号两端不强制先后。收同句内所有成对的分散重现。
    match = [(u, v, a, b) for (u, v), ed in link(pieces(ps, True)).items()
             if u.text.endswith("？") and not v.text.endswith("？") for a, b in double(ed, ordered)]
    # 一句话同时接到一个问题和另一处两项。先让分号两边有机会合起来。
    book = defaultdict(lambda: ([], []))
    for (u, v), ed in link(pieces(ps, False)).items():
        if v.text.endswith("？"):
            continue
        if u.text.endswith("？"):
            book[v][0].extend((u, e) for e in ed if len(e.a.text) >= 3)
        else:
            book[v][1].extend((u, a, b) for a, b in double(ed, ordered))
    joins = []
    for v, (q, branches) in book.items():
        for (u, c), (w, a, b) in product(q, branches):
            if separate and len({u.p, v.p, w.p}) < 3:
                continue
            if any(e.a.text in c.a.text or c.a.text in e.a.text for e in (a, b)):
                continue
            if any(not (e.b.x+len(e.b.text) <= c.b.x or c.b.x+len(c.b.text) <= e.b.x) for e in (a, b)):
                continue
            joins.append((u, w, v, c, a, b))
    return same, match, sorted(joins)


def observation(result):
    """只交出命中串和各次坐标，不把本来可回读的整句偷偷交出去。保留重数。"""
    return tuple(tuple(sorted(tuple(x.at if isinstance(x, Piece)
                                    else (x.a.text, x.a.at, x.b.at) for x in row)
                              for row in records)) for records in result)


def show(result, limit):
    for name, records in zip(["回答之间", "问与陈述", "三处"], result):
        print(name, len(records))
        for row in records[:limit]:
            print(" ", [x.at if isinstance(x, Piece) else (x.a.text, x.a.at, x.b.at) for x in row])


def edit(ps, p, old, new):
    assert ps[p].count(old) == 1
    cp = ps.copy()
    cp[p] = cp[p].replace(old, new)
    return cp


def gap(trace1, trace2, side, ps):
    """两个复现片段之间，原先未交出的原文。两端位置可独立换序。"""
    a, b = sorted((trace1[side], trace2[side]))
    assert a.p == b.p and apart(a, b)
    return Piece(a.p, a.x + len(a.text), ps[a.p][a.x + len(a.text):b.x])


def slots(ps, records):
    for q, s, a, b in records:
        yield q.at, s.at, a.a.text, b.a.text, gap(a, b, 0, ps), gap(a, b, 1, ps)


def liang_edits(ps, ref, tk):
    base = observation(ref)
    qs = "百行什麼為先？萬惡什麼為首"
    ans = "百行業為先；萬惡懶為首"
    # 四种相对位置，不把两边的顺序共享。按原词核两处空位和相应的回答。
    for q, a in product([False, True], repeat=2):
        cp = edit(ps, 4, qs, "？".join(qs.split("？")[::-1]) if q else qs)
        cp = edit(cp, 4, ans, "；".join(ans.split("；")[::-1]) if a else ans)
        rows = [r for r in slots(cp, proposals(cp)[1]) if r[0][0] == 4]
        assert len(rows) == 2
        assert {(u, v, x.text, y.text) for _, _, u, v, x, y in rows} == {
            ("百行", "為先", "什麼", "業"), ("萬惡", "為首", "什麼", "懶")}
        assert sum((i[1] == 37) == (j[1] == 59) for i, j, *_ in rows) == 2*(q == a)
    print("梁，两问两答各自换序，四版同框取回相同填词")
    for left, right in product(("業", "懶"), repeat=2):
        cp = edit(ps, 4, ans, f"百行{left}為先；萬惡{right}為首")
        obs = proposals(cp)
        assert observation(obs) == base
        hits = {s: y for i, j, s, t, x, y in slots(cp, obs[1]) if i[0] == 4}
        assert hits == {"百行": Piece(4, 73, left), "萬惡": Piece(4, 79, right)}
    print("梁，四种构造填法，全部命中串与坐标都相同，间隙各自变")
    alt = edit(ps, 6, "怎樣才能", "如何方能")
    changed = proposals(alt)
    diff = set(base[1]) - set(observation(changed)[1])
    assert len(diff) == 1 and next(iter(diff))[:2] == ((6, 0), (5, 476))
    assert not any(r[0].p == 6 and r[1].p == 5 for r in changed[1])
    # 另一路仍能找到共同对象，不能声称所有提议都丢失。
    assert any(r[0].at == (6, 0) and r[2].at == (5, 476) and r[3].a.text == "一種勞作做到圓滿"
               for r in changed[2])
    assert observation(proposals(edit(ps, 6, "但很可以", "但不可以"))) == base
    print("梁，如何方能只让第二类少一项，第三类仍找回共同对象。改示例许可，命中记录不变")
    if tk:
        a = tk.encode(ps[4], add_special_tokens=False)
        b = tk.encode(edit(ps, 4, ans, "百行孝為先；萬惡懶為首")[4], add_special_tokens=False)
        assert a.offsets[54] == (72, 74) and a.ids[54] == 112294
        assert b.offsets[54:56] == [(72, 73), (73, 74)]
        assert (len(a.ids), len(b.ids)) == (227, 228)
        print("梁，原段 token 54 同时覆盖行和業。以孝替業后为两个 token")


def lu_edits(ps, ref, tk):
    base = observation(ref)
    assert base[0] == (((3, 0), (4, 10), ("伊孛生", (3, 13), (4, 17)),
                       ("解答", (3, 19), (4, 22))),)
    q0, q1, t1, t2 = ref[0][0]
    h = dict(headers(ps))
    assert not any(link([q, h[r]]) for q, r in product((q0, q1), repeat=2))
    assert "走了" in ps[3][174:179] and "走了" in q1.text
    assert observation(proposals(edit(ps, 4, "不負解答的責任", "應負解答的責任"))) == base
    assert observation(proposals(edit(ps, 5, "只有兩條路", "尚有兩條路"))) == base
    print("鲁，问句和两个回答开头四对都没有连续双字。改责任或改限制，命中记录不变")

    def chosen(rows):
        return [r for r in rows if tuple(t.a.text for t in r[3:]) == ("走了以後", "墮落", "回來")]

    assert len([r for r in ref[2] if r[0].at == (4, 10) and r[2].at == (8, 0)]) == 7
    r, = chosen(ref[2])
    assert tuple(x.at for x in r[:3]) == ((4, 10), (5, 144), (8, 0))
    assert gap(*r[-2:], 0, ps) == Piece(5, 171, "，就是")
    assert gap(*r[-2:], 1, ps) == Piece(8, 42, "或")
    assert ps[8][r[3].b.x + len(r[3].b.text):r[4].b.x] == "，有時卻也免不掉"
    for fq, conj in product(("有時", "總是"), ("或", "再")):
        cp = edit(ps, 8, "有時卻也免不掉墮落或回來", f"{fq}卻也免不掉墮落{conj}回來")
        z = proposals(cp)
        assert observation(z) == base
        s, = chosen(z[2])
        assert gap(*s[-2:], 1, cp).text == conj
        if tk:
            x = tk.encode(ps[8], add_special_tokens=False)
            y = tk.encode(cp[8], add_special_tokens=False)
            assert len(x.ids) == len(y.ids) == 103 and x.offsets == y.offsets
            assert x.offsets[25] == x.offsets[26] == (40, 41)
            diff = [k for k, (a, b) in enumerate(zip(x.ids, y.ids)) if a != b]
            assert diff == [k for k, flag in [(20, fq != "有時"), (28, conj != "或")] if flag]
            print("鲁，限定与接法", fq, conj, "全部 token 差异", diff)
    rev = edit(ps, 8, "墮落或回來", "回來或墮落")
    fused = ps[:4] + ["".join(ps[4:9])] + ps[9:]
    assert "".join(fused) == "".join(ps)
    assert [len(chosen(proposals(v, True, True)[2])) for v in [ps, rev, fused]] == [1, 0, 0]
    assert [len(chosen(proposals(v)[2])) for v in [ps, rev, fused]] == [1, 1, 1]
    assert chosen(proposals(fused)[2])[0][2].at == (4, 915)
    print("鲁，原稿、换序、连段，严格提议 1 0 0，宽松提议 1 1 1")


def tiny():
    x = ["百行什麼為先？萬惡什麼為首？百行業為先；萬惡懶為首。"]
    y = [x[0].replace("業", "孝")]
    assert observation(proposals(x)) == observation(proposals(y))
    assert [r[-1].text for r in slots(x, proposals(x)[1])] == ["業", "懶"]
    assert [r[-1].text for r in slots(y, proposals(y)[1])] == ["孝", "懶"]
    print("两句构造核对通过。定版原文另给 --liang 和 --lu")


def token_ranges(ps, tk, wanted):
    if tk is None:
        return
    for j, anchors in wanted.items():
        enc = tk.encode(ps[j], add_special_tokens=False)
        for phrase in anchors:
            locs = []
            for m in re.finditer(re.escape(phrase), ps[j]):
                ix = [i for i, (a, b) in enumerate(enc.offsets) if b>m.start() and a<m.end()]
                locs.append((m.start(), m.end(), ix[0], ix[-1]+1))
            assert locs
            print(j, phrase, locs)


def liang(ps, tk):
    token_ranges(ps, tk, {
        4: ["百行什麼為先", "萬惡什麼為首", "我便一點不遲疑答道", "百行業為先", "萬惡懶為首"],
        5: ["因自己的才能", "一種勞作做到圓滿"],
        6: ["怎樣才能", "一種勞作做到圓滿", "惟一的祕訣就是忠實", "是否確切", "姑且不論",
            "但很可以為敬業兩個字下注腳", "若果如他所說", "英國人便是敬", "法國人便是不敬"],
    })


def lu(ps, tk):
    token_ranges(ps, tk, {
        3: ["娜拉要怎樣才不走呢", "或者說", "伊孛生自己有解答", "她就不走了", "倘也", "或者也便可以安住"],
        4: ["走了以後怎樣", "伊孛生并無解答", "不負解答的責任"],
        5: ["從事理上推想起來", "或者也實在只有兩條路", "不是墮落，就是回來", "但餓死已經離開了生活"],
        8: ["走了以後", "有時卻也免不掉", "墮落或回來", "還帶了什麼去", "就是要有錢"],
        14: ["說是經濟制度就要改變了"],
        17: ["如果經濟制度竟改革了"],
    })


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("--liang", type=Path)
    ap.add_argument("--lu", type=Path)
    ap.add_argument("--tokenizer", type=Path)
    ap.add_argument("--all", action="store_true")
    arg = ap.parse_args()
    if not (arg.liang or arg.lu):
        if arg.tokenizer or arg.all:
            ap.error("请至少给出一种正文")
        tiny()
        raise SystemExit
    tk = None
    if arg.tokenizer:
        from check_hu import checked
        from tokenizers import Tokenizer
        tk = Tokenizer.from_file(str(checked(arg.tokenizer, 2)))
    for check, edits, path, rev, dims, counts in [
        (liang, liang_edits, arg.liang, "2027137", (10, 2621, 12),
         [(0, 7, 32), (0, 7, 4), (0, 7, 14), (0, 7, 2)]),
        (lu, lu_edits, arg.lu, "1953586", (23, 3630, 11),
         [(1, 19, 26), (1, 19, 12), (1, 5, 12), (1, 5, 7)])]:
        if not path:
            continue
        ps = paragraphs(path, rev)
        assert (len(ps), sum(map(len, ps)), sum(p.count("？") for p in ps)) == dims
        print(rev, dims)
        ref = proposals(ps)
        show(ref, None if arg.all else 3)
        actual = [tuple(map(len, proposals(ps, o, d))) for o, d in product((False, True), repeat=2)]
        assert actual == counts
        print("原始、异段、同序、两项兼限", actual)
        edits(ps, ref, tk)
        check(ps, tk)
