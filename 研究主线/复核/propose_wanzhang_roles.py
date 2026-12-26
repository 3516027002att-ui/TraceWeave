"""只给《万章上》正文。从两套重复格式提出可能的角色换位。
python -B -X utf8 propose_wanzhang_roles.py 万章上.html
缓存一个字串为候选键，不接收人物、篇内段号、先后限制、正负关系或他书。
"""

from collections import defaultdict
from itertools import combinations, permutations
from pathlib import Path
import sys

from propose_wanzhang import text, HAN


def paired(t, cap=4, repeat=3):
    d = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    # a U X b U Y，两标记 a,b 各一字且不同，X,Y 不等长也可。
    for i in range(len(t) - 5):
        for n in range(1, cap + 1):
            for k in range(1, repeat + 1):
                j = i + 1 + k + n
                e = j + 1 + k
                if e >= len(t) or t[i] == t[j]:
                    continue
                u = t[i + 1 : i + 1 + k]
                if u != t[j + 1 : e]:
                    continue
                x = t[i + 1 + k : j]
                for m in range(1, min(cap, len(t) - e) + 1):
                    y = t[e : e + m]
                    if x != y:
                        d[(t[i], t[j])][(x, y)][u].append(i)
    return d


def squares(d):
    for cd, p in d.items():
        pairs = [k for k in p if len(p[k]) > 1]
        for h, q in combinations(pairs, 2):
            if h[0] != q[0] and h[1] != q[1] and len(p[h].keys() & p[q].keys()) >= 2:
                yield (
                    cd,
                    h,
                    q,
                    {k: (p[h][k], p[q][k]) for k in sorted(p[h].keys() & p[q].keys())},
                )


def snippets(t, stem=3, cap=4):
    # H P c Q e，H 固定宽，c、e 为两个不同字，P、Q 各枚举长度。
    out = defaultdict(lambda: defaultdict(list))
    for i in range(stem, len(t) - 3):
        for a in range(1, cap + 1):
            for b in range(1, cap + 1):
                j = i + a + b + 1
                if j >= len(t):
                    continue
                x, c, y, e = t[i : i + a], t[i + a], t[i + a + 1 : j], t[j]
                if c == e or x == y:
                    continue
                out[t[i - stem : i], c, e][(x, y)].append(i)
    for z, g in out.items():
        if len({a for a, b in g}) >= 2 and len({b for a, b in g}) >= 2:
            yield z, dict(g)


def relay(ss, groups):
    # 仅凭重合提议，保留多义边界。不能把未相同的词对自动当成别名。
    for cd, p, q, d in ss:
        for z, g in groups:
            for i, j in permutations(g, 2):
                if i[0] == j[0] or i[1] == j[1]:
                    continue
                if i[0] in p and j[0] in q and (i[1] in p or j[1] in q):
                    yield cd, p, q, d, z, i, j, g, (p.index(i[0]), q.index(j[0]))


def propose(t, cap=4, repeat=3, stem=3):
    d = paired(t, cap, repeat)
    ss = list(squares(d))
    groups = list(snippets(t, stem, cap))
    result = list(relay(ss, groups))
    counts = (
        len(d),
        sum(map(len, d.values())),
        sum(len(v) for p in d.values() for o in p.values() for v in o.values()),
        len(ss),
        len(groups),
        len(result),
    )
    return counts, result


def run(f):
    t = "".join(HAN.findall("".join(text(f))))
    counts, result = propose(t)
    print("双标记数、带两个对象的键数、出现总数、交叉组、另一格式组、相接", counts)
    for r in result:
        print(r)


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 2:
        raise SystemExit(__doc__)
    run(Path(sys.argv[1]))
