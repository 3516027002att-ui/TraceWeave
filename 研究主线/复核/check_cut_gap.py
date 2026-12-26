"""只据合法版本提议短窗遗漏的接法，另用两份原典核查。无模型前向。
python -B -X utf8 check_cut_gap.py [梁文.html 阳货.html 卫灵公.html tokenizer.json]
不传参只核有限构造。写作与程序都已接触过材料，非盲测。
"""

from collections import defaultdict
from fractions import Fraction as Q
from hashlib import sha256
from itertools import product
from pathlib import Path
import re
import sys

from check_interval_use import residual, variables, dot
from check_quote_switches import grams, walks, load_sources


def pivot(rows):
    """一行一个候选函数。忽略重复列，返回约化基。"""
    keep = {}
    for row in sorted(set(map(tuple, rows))):
        v = list(map(Q, row))
        for k, b in sorted(keep.items()):
            if v[k]:
                v = [x - v[k] * y for x, y in zip(v, b, strict=True)]
        if not any(v):
            continue
        k = next(i for i, t in enumerate(v) if t)
        v = [x / v[k] for x in v]
        for j, b in keep.items():
            if b[k]:
                keep[j] = [x - b[k] * y for x, y in zip(b, v, strict=True)]
        keep[k] = v
    return keep


def null(rows, n):
    bases = pivot(rows)
    for i in sorted(set(range(n)) - bases.keys()):
        v = [Q(0)] * n
        v[i] = Q(1)
        for k, b in bases.items():
            v[k] = -b[i]
        yield tuple(v)


def rank(rows):
    return len(pivot(rows))


def ind(labels):
    return {tuple(int(v == t) for v in labels) for t in set(labels)}


def common(left, right):
    # 每份合法文字是一条边。沿任一端点相同的边合并。
    groups = list(range(len(left)))
    for part in (left, right):
        first = {}
        for i, key in enumerate(part):
            u = first.setdefault(key, i)
            a, b = groups[i], groups[u]
            if a != b:
                groups = [b if j == a else j for j in groups]
    return ind(groups)


def cut_profile(rows, k):
    n, d = len(rows[0]), len(rows)
    assert all(len(w) == n for w in rows) and 1 <= k <= n
    local, enlarged, split, gaps = set(), set(), set(), []
    prev = None
    dim = 0
    for i in range(n - k + 1):
        pre, post = [x[: i + k] for x in rows], [x[i:] for x in rows]
        f = ind([x[i : i + k] for x in rows])
        c = common(pre, post)
        assert rank(c | f) == len(c)
        local.update(f)
        enlarged.update(c)
        dim += len(c)
        if prev is not None:
            dim -= len(common(prev, post))
            split.update(null(ind(prev) | ind(post), d))
        prev = pre
        gaps.append((i, len(c), len(f)))
    assert dim == rank(enlarged) == d - rank(split)
    assert all(
        sum(x * y for x, y in zip(a, b, strict=True)) == 0
        for a in split
        for b in enlarged
    )
    return local, enlarged, split, gaps


def proposals(rows, style, k):
    """不知道哪版正确。找在同一内容上换排版计数不变、仍击中配平差的短语。"""
    n = len(rows)
    assert len(style) == n
    h, enlarged, split, _ = cut_profile(rows, k)
    vs = list(null(h, n))
    counts = [grams(x, k + 1) for x in rows]
    out = defaultdict(list)
    for a in sorted(set().union(*[set(t) for t in counts])):
        v = tuple(t[a] for t in counts)
        if len(set(zip(style, v, strict=True))) != len(set(style)):
            continue
        if any(sum(x * y for x, y in zip(v, w, strict=True)) for w in vs):
            out[v].append(a)
    return h, enlarged, split, vs, dict(out)


def examples():
    # 前后可见同一个比特两遍，每切一次，总有一边能看见全部。单点相加漏异或。
    r = [(a, b, a) for a, b in product((0, 1), repeat=2)]
    h, e, s, gaps = cut_profile(r, 1)
    assert (rank(h), rank(e), rank(s)) == (3, 4, 0)
    assert gaps == [(0, 2, 2), (1, 4, 2), (2, 2, 2)]
    assert rank(h | {(0, 1, 1, 0)}) == 4
    # 有共同的隐藏区别而没有漏失，故逐窗连通只充分。
    h, e, s, _ = cut_profile([(0, 3, 0), (1, 3, 1)], 1)
    assert rank(h) == rank(e) == 2
    # 连接而非完全二部，只有六格共同成环才看得见。
    rows = [(a, 0, b) for a in range(3) for b in (a, (a + 1) % 3)]
    h, e, s, gaps = cut_profile(rows, 1)
    assert (rank(h), rank(e), rank(s)) == (5, 5, 1)
    assert all(a == b for _, a, b in gaps)
    assert rank(h | {(1, 0, 1, 0, 1, 0)}) == 6
    # 两端相关时，即使四份文字都在，也不能自动套用正交分解。
    w = [Q(2, 6), Q(1, 6), Q(1, 6), Q(2, 6)]
    y = list(map(Q, [1, 0, 0, 1]))
    r = list(product((0, 1), repeat=2))
    assert residual(variables(r, 1), y, w) == Q(2, 9)
    # 换成只看第一项，真实损失为 0。无状态的双差却有 1/36。
    from check_interval_use import effects

    f = [Q(x) for x, _ in r]
    mixed = effects(r, f, w, lambda x, j: 0)[0, 1]
    assert dot(mixed, mixed, w) == Q(1, 36)
    assert residual(variables(r, 1), f, w) == 0
    print("三处复写、同步副本、六格及不均权，核对通过")


def quotes(x):
    start = [m.end() for m in re.finditer("「", x)]
    end = [m.end() for m in re.finditer("」", x)]
    assert len(start) == len(end) == 3 and start[0] < end[0] < start[1] < end[1]
    return tuple(x[a : b - 1] for a, b in zip(start, end, strict=True))[:2], end[:2]


def layouts(path, tok):
    from check_open_questions import paragraphs
    from tokenizers import Tokenizer

    assert (
        sha256(tok.read_bytes()).hexdigest()
        == "fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927"
    )
    tk = Tokenizer.from_file(str(tok))
    words = paragraphs(path, "2027137")

    def enc(s):
        return tuple(tk.encode(s, add_special_tokens=False).ids)

    # 旧例已知段。保留外层引号及同段其余全文，不指定哪一半正确。
    original = enc(words[2])
    raw = list(walks(original, 4))
    assert len(raw) == 4 and len(original) == 97
    raw.sort(key=lambda r: (r != original, tk.decode(r)))
    pad = "\n　　\n　　"
    rows = []
    for j in range(2):
        for r in raw:
            t = tk.decode(r)
            assert enc(t) == r
            qs, ends = quotes(t)
            i = ends[j]
            y = t[:i] + pad + t[i:]
            b = enc(y)
            assert tk.decode(b) == y and quotes(y)[0] == qs
            assert re.sub(r"\s+", "", y) == t and len(b) == 102
            rows.append(b)
    return tk, raw, rows


def audit(tk, rows, docs):
    q = {rev: [p for r, _, p in docs if r == rev] for rev in [1075085, 12969985]}
    assert list(map(len, q.values())) == [26, 41]
    labels = []
    for w in rows:
        a = [sum(t in p for _, _, p in docs) for t in quotes(tk.decode(w))[0]]
        assert a in [[1, 1], [0, 0]]
        labels.append(a[0])
    return labels


def run(path, first, second, tok):
    tk, raw, rows = layouts(path, tok)
    style = list(range(4)) * 2
    h, enlarged, split, vs, out = proposals(rows, style, 4)
    assert (rank(h), rank(enlarged), rank(split), len(vs)) == (7, 8, 0, 1)
    v = list(map(int, vs[0]))
    assert sorted(v) == [-1, -1, 0, 0, 0, 0, 1, 1]
    active = [w for w, b in zip(rows, v, strict=True) if b]
    assert len(active) == 4
    assert len({quotes(tk.decode(w))[0] for w in active}) == 4
    assert all("無所用心，難矣哉！」\n" in tk.decode(w) for w in active)
    print("8 版的唯一配平方向，先按排版，再按本程序词序", v)
    for u, ws in out.items():
        print("原典未打开。各版计数和候选", u, [tk.decode(t) for t in ws])
    assert len(out) == 2 and all(len(g) == 2 for g in out.values())
    blocks = []
    for i in range(len(rows[0]) - 4):
        if rank(h | ind([x[i : i + 5] for x in rows])) > 7:
            blocks.append(i)
    assert blocks == [5, 27]
    print("会增秩的五词窗起点", blocks)
    # 逐版冻结内容。只把每种断句次序的排版互换视作不改字。
    assert len({word for entries in out.values() for word in entries}) == 4
    docs = load_sources(first, second)
    y = audit(tk, rows, docs)
    assert y[:4] == y[4:] == audit(tk, raw, docs)
    g = {tuple(y), tuple(1 - t for t in y)}
    assert set(out) == g
    for u, words in out.items():
        for s in words:
            match = [(rev, i) for rev, i, t in docs if tk.decode(s) in t]
            assert len(match) == int(list(u) == y)
            print("短语在另两份定版中的命中", tk.decode(s), match)
    assert abs(dot(v, y, [1] * 8)) == 2
    for name, rr, yy in [
        ("原排", raw, y[:4]),
        ("第一句后", rows[:4], y[:4]),
        ("第二句后", rows[4:], y[:4]),
        ("短句后", active, audit(tk, active, docs)),
        ("全体", rows, y),
    ]:
        errors = []
        for k in range(1, 6):
            local, e, _, _ = cut_profile(rr, k)
            assert rank(e) == len(rr)
            err = residual(local, list(map(Q, yy)), [Q(1, len(rr))] * len(rr))
            errors.append(err)
        high = {"短句后": Q(1, 4), "全体": Q(1, 8)}.get(name, 0)
        assert errors == [high] * 4 + [0]
        print(name, *errors)
    # 原排 4 版共用一枚固定位置仍不够。两枚位置各自计分再相加可以。
    assert all(
        rank(ind([r[i] for r in raw]) | {tuple(y[:4])}) > len(ind([r[i] for r in raw]))
        for i in range(97)
    )
    assert y[:4] == [
        int(tk.decode([r[21]]) == "群") + int(tk.decode([r[26]]) == "飽") for r in raw
    ]
    return tk, rows, y


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) not in (1, 5):
        raise SystemExit(__doc__)
    examples()
    if len(sys.argv) == 5:
        run(*map(Path, sys.argv[1:]))
    print("OK")
