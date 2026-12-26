"""两篇定版原文上的定位与分词核对。只读本地 HTML 和可选 tokenizer.json。
python -B check_luxun.py zixinli.html nalai.html [tokenizer.json]
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import re

from bs4 import BeautifulSoup


def article(file, digest):
    page = BeautifulSoup(file.read_text(encoding="utf-8"), "html.parser")
    body = page.select_one(".mw-parser-output")
    for el in body.select("sup,.reference,.mw-editsection"):
        el.decompose()
    paragraphs = (p.get_text().strip() for p in body.find_all("p", recursive=False))
    text = "\n".join(p for p in paragraphs if p)
    assert sha256(text.encode()).hexdigest() == digest, "请核原文版本与清理方式"
    return text


def words(x, n):
    return Counter(t[i:i+n] for t in re.findall(r"[\u4e00-\u9fff]+", x)
                   for i in range(len(t)-n+1))


def paths(w):
    """取三项。相邻两项分别只换一个字，两次换字位置递增。"""
    index = defaultdict(list)
    for z in sorted(w):
        for i in range(len(z)):
            index[i, z[:i], z[i+1:]].append(z)
    for z in sorted(w):
        for i, j in combinations(range(len(z)), 2):
            for h in index[i, z[:i], z[i+1:]]:
                for l in index[j, z[:j], z[j+1:]]:
                    if h != z and l != z:
                        yield h, z, l, i, j


def propose(x, n):
    w = words(x, n)
    repeated = {s for s in w if w[s] > 1}
    quoted = repeated | {s for s in w if "「"+s+"」" in x}
    return [(len(ws), list(paths(ws))) for ws in (w, repeated, quoted)]


def relaxed(x, n):
    w = words(x, n)
    short = words(x, n-1)

    def supported(y, k):
        return w[y] > 1 or any(s <= k < s+n-1 and short[y[s:s+n-1]] > 1 for s in (0, 1))

    return [(h, z, l, i, j) for h, z, l, i, j in paths(w)
            if w[z] > 1 and max(w[h], w[l]) > 1 and supported(h, i) and supported(l, j)]


def reverse_pairs(lines):
    loc = defaultdict(list)
    for n, line in enumerate(lines):
        for i, k in enumerate(line):
            if "\u4e00" <= k <= "\u9fff":
                loc[k].append((n, i))
    for (j, a), (k, b) in combinations([(j, l) for j, l in loc.items() if len(l) == 2], 2):
        if (a[0] < b[0] < b[1] < a[1] and
                {b[0][0]-a[0][0], a[1][0]-b[1][0]} == {0, 1}):
            yield j, k, a, b


def matches(s, t):
    """仅用于短块。每边各自不得复用字位，允许次序不同。"""
    pairs = [(m.start(), n.start(), m[1]) for m in re.finditer(r"(?=([\u4e00-\u9fff]{2}))", s)
             for n in re.finditer("(?=("+m[1]+"))", t)]

    def best(start, picked):
        result = picked
        for k in range(start, len(pairs)):
            i, j, _ = pairs[k]
            if all(abs(i-u) >= 2 and abs(j-v) >= 2 for u, v, _ in picked):
                maybe = best(k+1, picked+[pairs[k]])
                if len(maybe) > len(result):
                    result = maybe
        return result

    return best(0, [])


def check(a, b):
    first = propose(a, 3)
    second = propose(b, 2)
    for result in (first, second):
        print("串数与三项数", [(k, len(r)) for k, r in result])
    assert [(k, len(v)) for k, v in first] == [(398, 22), (19, 0), (20, 1)]
    assert [(k, len(v)) for k, v in second] == [(734, 11286), (93, 56), (97, 60)]
    triple = [("他信力", "自信力", "自欺力", 0, 1)]
    drop = str.maketrans("", "", "「」")
    assert first[-1][1] == relaxed(a, 3) == relaxed(a.translate(drop), 3) == triple
    assert [p for p in second[1][1] if p[1] == "送來"] == [
        ("拿來", "送來", "送一", 0, 1), ("拿來", "送來", "送去", 0, 1)]
    assert len(relaxed(b, 2)) == 476
    assert propose(b.translate(drop), 3)[1][1] == [("送來的", "拿來的", "拿來主", 0, 2)]
    parts = re.findall(r"[^。；！？\n]+", a)
    assert len(parts) == 21
    reverse = list(reverse_pairs(parts))
    print("两次各一对，次序反转", reverse)
    assert len(reverse) == 5 and reverse[0][:2] == ("據", "論")
    top = sorted(((len(m), i, j, m) for i, j in combinations(range(len(parts)), 2)
                  for m in [matches(parts[i], parts[j])]), reverse=True)
    print("最高与次高", top[:2])
    assert top[0][:3] == (4, 6, 17) and top[1][0] == 3
    assert len(matches(parts[3], parts[17])) == 3


def subpaths(tokenizer, text, variants):
    """候选由本节指定，只核分词。逐一放回全文，再找覆盖末字的最短共同右边界。"""
    encode = lambda s: tokenizer.encode(s, add_special_tokens=False)
    source = encode(text)
    for m in re.finditer("|".join(map(re.escape, variants)), text):
        p = m.start()
        ys = [text[:p]+s+text[m.end():] for s in variants]
        es = [encode(y) for y in ys]
        offsets = [{b: i+1 for i, (_, b) in enumerate(e.offsets)} for e in es]
        start = 0
        while start < min(len(e.ids) for e in es) and len({e.ids[start] for e in es}) == 1:
            start += 1
        # 以下例子分岔恰在字面位置上。遇到跨左边界的别例应退回共同 token 前缀。
        assert all(e.offsets[start][0] == p for e in es)
        stop = min(k for k in set.intersection(*(set(o) for o in offsets)) if k >= m.end())
        paths = [tuple(e.ids[start:o[stop]]) for e, o in zip(es, offsets)]
        for y, path in zip(ys, paths):
            assert tokenizer.decode(source.ids[:start]+list(path)) == y[:stop]
        assert not any(x == z[:len(x)] for x in paths for z in paths if x != z)
        assert len(set(paths)) == len(paths)
        # 用不同完整前缀数计分支，非批次数、运行时间或实测概率。
        nodes = {z[:i] for z in paths for i in range(len(z))}
        actual = paths[variants.index(m[0])]
        missing = nodes - {actual[:i] for i in range(len(actual))}
        yield p, start, stop, m[0], paths, len(missing)


def check_tokenizer(file, a, b):
    from tokenizers import Tokenizer
    assert sha256(file.read_bytes()).hexdigest() == "fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927"
    tok = Tokenizer.from_file(str(file))
    for text, terms, length, count in [
        (a, ("他信力", "自信力", "自欺力"), 522, 8),
        (b, ("拿來", "送來", "送去"), 953, 16),
    ]:
        e = tok.encode(text, add_special_tokens=False)
        assert len(e.ids) == length and tok.decode(e.ids) == text
        rows = list(subpaths(tok, text, terms))
        assert len(rows) == count
        for row in rows:
            print(*row)
        print("原文长度、出现次数、缺少前缀数的频次和合计", length, count,
              Counter(r[-1] for r in rows), sum(r[-1] for r in rows))
        if text == a:
            assert [r[0] for r in rows if r[2]-r[0] == 4] == [427, 664]
            assert all([w[0] for w in r[4]] == [95948, 100097, 95845] for r in rows)
            assert Counter(r[-1] for r in rows) == Counter({4: 4, 3: 4})
            for i, j in [(0, 6), (68, 75), (75, 83), (84, 92), (92, 99), (99, 123),
                         (141, 144), (156, 159), (166, 169), (273, 276), (308, 318),
                         (385, 406), (430, 437), (437, 445), (445, 451), (452, 464),
                         (501, 511), (511, 517)]:
                print(i, j, tok.decode(e.ids[i:j]))
        else:
            assert [r[0] for r in rows[-2:]] == [1258, 1273]
            assert all(r[4] == [(97048, 100859), (96584, 100859), (96584, 109930)] for r in rows[-2:])
            assert all(r[4] == [(144092,), (96584, 96596), (116507,)] for r in rows[:-2])
            assert Counter(r[-1] for r in rows) == Counter({0: 3, 1: 13})


if __name__ == "__main__":
    arg = ArgumentParser(description=__doc__)
    arg.add_argument("zixinli", type=Path)
    arg.add_argument("nalai", type=Path)
    arg.add_argument("tokenizer", type=Path, nargs="?")
    args = arg.parse_args()
    a = article(args.zixinli, "843fc1e0b0897bef4de47ea305d16ef62fcc03d25315c60f51677aa77763b5aa")
    b = article(args.nalai, "01b0d46ff0db479c874807672104fe08b5e6ace8f0478eb5c5006e59e18f6efb")
    check(a, b)
    if args.tokenizer:
        check_tokenizer(args.tokenizer, a, b)
