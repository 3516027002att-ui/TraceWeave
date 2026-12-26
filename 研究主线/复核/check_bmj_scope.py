"""对同一份 BMJ 第 86 段解析做一次交叉回查。只需标准库与同目录的 check_bmj_mentions.py。
python -B check_bmj_scope.py pmc.json paragraph.conllu
"""
from collections import defaultdict
from itertools import permutations
import json
from pathlib import Path
import re
from sys import argv

from check_bmj_mentions import verified, parse, child, objheads

CONTENT = {"NOUN", "PROPN", "VERB", "ADJ", "ADV", "NUM"}


def frames(sents):
    for i, sent in enumerate(sents):
        for r in sent:
            if r[3] not in CONTENT:
                continue
            for c in child(sent, r[0]):
                if c[3] in CONTENT:
                    yield (r[2], r[7], c[7]), (i, int(r[0]), int(c[0]), c[2])


def repeats(sents):
    idx = defaultdict(list)
    for f, a in frames(sents):
        idx[f].append(a)
    for f, items in idx.items():
        for p, q in permutations(items, 2):
            if p[0] != q[0] and p[-1] != q[-1]:
                yield f, p, q


def joins(sents):
    words = [{r[2] for r in s if r[3] in CONTENT} for s in sents]
    for f, p, q in repeats(sents):
        i, j = p[0], q[0]
        for k, wk in enumerate(words):
            if q[-1] not in wk - words[i] or k in (i, j):
                continue
            for x in sorted(wk & (words[i] - words[j])):
                yield f, p, q, k, x


def between(sent, a, b):
    """依存树上从 a 到 b 的无向路径，词号从 1 计。"""
    def trace(v):
        path = []
        while v:
            if v in path:
                raise ValueError("依存环")
            path.append(v)
            v = int(sent[v-1][6])
        return path
    left, right = trace(a), trace(b)
    h = next(i for i in left if i in right)
    return left[:left.index(h)+1] + right[:right.index(h)][::-1]


def prev_text(sents, older):
    # 左端取动词词元，右端取名词词元。在旧段中只匹配原形。
    for t, r, v in objheads(sents):
        for n, para in enumerate(older):
            w = re.findall("[a-z]+", para["text"].lower())
            for i, word in enumerate(w):
                if word == v[2]:
                    for j in range(i+1, min(len(w), i+5)):
                        if w[j] == r[2]:
                            yield t, n, i, j, word, w[j]


def path_candidates(sents):
    for f, p, q, k, x in joins(sents):
        s = sents[k]
        for a in s:
            for b in s:
                if (a[2], b[2]) == (x, q[-1]) and a[3] in CONTENT and b[3] in CONTENT:
                    yield (p[0], q[0], k), x, between(s, int(a[0]), int(b[0]))


def main():
    f, dep = map(Path, argv[1:])
    raw = verified(f, "7b2d271ad0a9fcd4c2ef7e3c77b9d7bf3b55d66c073bc03999cb4d1be59b416c")
    ps = json.loads(raw)[0]["documents"][0]["passages"]
    t = 86
    s, offsets = parse(ps[t]["text"], dep)
    print("模板出现、有向候选、交叉位置", len(list(frames(s))), len(list(repeats(s))), len(list(joins(s))))
    for row in path_candidates(s):
        print(row, [s[row[0][2]][j-1][1] for j in row[2]])
    print("仅本地回指入口与相邻前句", [(i, i-1) for i, _, _ in objheads(s)])
    print("回至较早段落", list(prev_text(s, ps[:t])))
    assert len(list(frames(s))) == 180 and len(list(repeats(s))) == 10
    assert list(prev_text(s, ps[:t])) == [(11, 79, 22, 24, "play", "role")]
    assert [x for x in path_candidates(s)] == [
        ((5, 10, 9), "have", [16, 13, 11]),
        ((9, 11, 10), "barriers", [7, 5, 3, 9, 14, 17, 16]),
        ((9, 11, 10), "large", [13, 14, 17, 16]),
        ((9, 11, 10), "preventive", [22, 24, 14, 17, 16])]
    assert [(i, int(r[0]), v[2]) for i, r, v in objheads(s)] == [
        (2, 8, "achieve"), (8, 8, "overcome"), (11, 23, "play")]
    # 依存与词号固定，只改词元供诊断。没有生成语句或重新解析。
    base = list(joins(s))
    for i, j in ((11, 23), (11, 9), (10, 8), (11, 15), (11, 19)):
        original = s[i][j-1][2]
        s[i][j-1][2] = "__masked__"
        assert list(joins(s)) == base
        s[i][j-1][2] = original
    for i, j in ((11, 5), (10, 16), (11, 3)):
        original = s[i][j-1][2]
        s[i][j-1][2] = "__masked__"
        assert len(list(joins(s))) == 1
        s[i][j-1][2] = original
    rev = list(joins(s[::-1]))
    assert sorted((11-p[0], 11-q[0], 11-k, x) for _, p, q, k, x in rev) == sorted(
        (p[0], q[0], k, x) for _, p, q, k, x in base)
    for i, ids in [(9, [5,8,11]), (10, [5,7,8,14,16,19,22,24]), (11, [3,5,8,9,12,15,19,23])]:
        print(i, [(s[i][j-1][1], offsets[i,j]) for j in ids])


if __name__ == "__main__":
    main()
