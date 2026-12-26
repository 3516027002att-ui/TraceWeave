"""从同一组词的两处用法提出交叉版本，复核可加的局部解释及其边界。
python -B -X utf8 check_balanced_readings.py 小取.html tokenizer.json
不加参数时只复核限制拼接的六格。无模型前向。
"""

from collections import Counter
from fractions import Fraction as Q
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path
import sys


def rank(matrix):
    basis = {}
    for row in matrix:
        r = list(map(Q, row))
        for i in range(len(r)):
            v = r[i]
            if not v:
                continue
            if i not in basis:
                basis[i] = [a / v for a in r]
                break
            r = [a - b * v for a, b in zip(r, basis[i], strict=True)]
    return len(basis)


def features(words, k):
    # 用同长度、同一绝对位置的窗口。只需建不同取值的列。
    n = len(words[0])
    assert 0 < k <= n and all(len(w) == n for w in words)
    cols = [[1] * len(words)]
    for i in range(n - k + 1):
        v = [w[i : i + k] for w in words]
        for u in sorted(set(v))[1:]:
            cols.append([int(a == u) for a in v])
    return cols


def balance(words, k):
    a, b, c, d = words
    return all(
        Counter([a[i : i + k], d[i : i + k]]) == Counter([b[i : i + k], c[i : i + k]])
        for i in range(len(a) - k + 1)
    )


def six():
    # 三类可用原料，三种后用，每种仅准连两处。
    words = [(i, j) for i in range(3) for j in [i, (i + 1) % 3]]
    y = [int(i == j) for i, j in words]
    f = features(words, 1)
    assert (rank(f), rank(f + [y])) == (5, 6)
    assert all(sum(v[::2]) == sum(v[1::2]) for v in f)
    assert all(
        not any(
            balance((u, v, w, z), 1) for v, w, z in [(b, c, d), (b, d, c), (c, d, b)]
        )
        for u, b, c, d in combinations(words, 4)
    )
    print("六格内任何四格都不能配平。局部秩、加入目标后", rank(f), rank(f + [y]))


def locate(ps):
    """接收整篇分段文字。两路先分别提议，仅按共同词表、前缀变化和段号取回。"""
    from check_xiao import adjacent, first, remaining, covers, frames, HAN, partition

    for rec in first(adjacent(ps)):
        d, h, b, z, roots, left, right = rec
        rows = sorted(left + right, key=lambda a: a[1])
        names = [u for u, i, j in rows]
        used = {(d, j) for _, i, t in rows for j in (i, t)}
        if len(used) != 8 or len(rows) != len(set(names)) or len(rows) != 4:
            continue
        locs = [i for i in range(len(HAN.findall(ps[d]))) if (d, i) not in used]
        aux = list(covers(frames(remaining(ps, used))))
        for v in aux:
            if d != v[0] or (z, roots) != v[3:5]:
                continue
            slots = sorted(
                (locs[t], a, b, item)
                for (a, b), side in zip(v[1:3], v[5:], strict=True)
                for item, t in side
            )
            if set(names) != {u for _, _, _, u in slots}:
                continue
            yield dict(
                d=d,
                rows=rows,
                slots=slots,
                left={u: h for u, _, _ in left} | {u: b for u, _, _ in right},
                right={u: (a, b) for _, a, b, u in slots},
                partition=partition(rec[-2:]) == partition(v[5:]),
                aux=len(aux),
            )


def versions(ps, info, i, j, u, v):
    from check_xiao import edit

    d = info["d"]
    rows, slots = info["rows"], info["slots"]
    left, right = {}, {}
    for a, b in ((i, j), (j, i)):
        key, _, pos = rows[a]
        left[pos] = info["left"][rows[b][0]] + key
    for a, b in ((u, v), (v, u)):
        pos, start, tail, _ = slots[a]
        right[pos] = start + slots[b][-1] + tail
    assert not left.keys() & right.keys()
    return [edit(ps, d, changes) for changes in ({}, left, right, left | right)]


def gap(words):
    a, b, c, d = words
    assert len(set(map(len, words))) == 1
    lft = [i for i in range(len(a)) if a[i] != b[i] or c[i] != d[i]]
    rgt = [i for i in range(len(a)) if a[i] != c[i] or b[i] != d[i]]
    return min(abs(i - j) for i in lft for j in rgt), lft, rgt


def choose(ps, tk):
    (info,) = locate(ps)
    # 从两个不同框架各取一处互换。按分组是否可在双换时恢复，再按两侧位置的间隔挑出诊断。
    d = info["d"]
    tests = []
    for a, b in combinations(range(4), 2):
        if len({info["left"][info["rows"][i][0]] for i in (a, b)}) < 2:
            continue
        for u, v in combinations(range(4), 2):
            if len({info["right"][info["slots"][i][-1]] for i in (u, v)}) < 2:
                continue
            four = versions(ps, info, a, b, u, v)
            rows = []
            for pp in four:
                (row,) = locate(pp)
                rows.append(row)
            if [r["partition"] for r in rows] != [True, False, False, True]:
                continue
            ids = [tuple(tk.encode(q[d], add_special_tokens=False).ids) for q in four]
            tests.append((gap(ids)[0], (a, b, u, v), four, rows, ids))
    print("交叉可翻转", len(tests), "间隔", sorted(r[0] for r in tests))
    assert len(tests) == 8 and sorted(r[0] for r in tests) == [0] * 6 + [8, 38]
    return max(tests, key=lambda r: r[0])


def read_four(path, tok):
    from check_xiao import read
    from tokenizers import Tokenizer

    assert (
        sha256(tok.read_bytes()).hexdigest()
        == "fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927"
    )
    tk = Tokenizer.from_file(str(tok))
    ps = read(path)
    distance, keys, four, rows, words = choose(ps, tk)
    assert (distance, keys) == (38, (0, 1, 2, 3))
    assert [r["aux"] for r in rows] == [1, 1, 4, 4]
    assert all(r["d"] == 16 for r in rows)
    for p, x in zip(four, words, strict=True):
        assert tk.decode(x) == p[16] and len(x) == 87
        full = tk.encode("\n".join(p), add_special_tokens=False)
        assert len(full.ids) == 1084 and tuple(full.ids[799:886]) == x
    return words, rows, tk


def real(path, tok):
    from check_quote_switches import grams

    words, rows, tk = read_four(path, tok)
    assert gap(words) == (38, list(range(3, 19)), list(range(56, 76)))
    a, b, c, d = words
    assert all(balance(words, k) for k in range(1, 39))
    assert not balance(words, 39)
    y = [int(r["partition"]) for r in rows]
    mapping = []
    for q in rows:
        print(q["left"], q["right"], q["partition"], q["aux"])
        pairing = {(q["left"][u], q["right"][u]) for u in q["left"]}
        mapping.append(pairing)
    assert [len(m) for m in mapping] == [2, 4, 4, 2] and not mapping[0] & mapping[3]
    for k in (1, 2, 3, 4, 38, 39):
        f = features(words, k)
        assert (rank(f), rank(f + [y])) == ((3, 4) if k < 39 else (4, 4))
        sets = [grams(w, k) for w in words]
        unique = len({frozenset(cn.items()) for cn in sets})
        mass = sum((sets[0] + sets[3] - sets[1] - sets[2]).values())
        print(
            "宽度、词袋数、对角单侧差、局部秩、含判据",
            k,
            unique,
            mass,
            rank(f),
            rank(f + [y]),
        )
        assert unique == {1: 1, 2: 2, 3: 2}.get(k, 4) and mass == (2 if k == 39 else 0)
    for i in (3, 18, 56, 75):
        print(i, [tk.decode([x[i]]) for x in words])
    assert [sum(v[3] == a[3] and v[56] == a[56] for v in words)] == [1]
    assert [i for i in range(len(a)) if a[i] != b[i]] == list(range(3, 19))
    assert [i for i in range(len(a)) if a[i] != c[i]] == list(range(56, 76))
    minimal = [
        (i, j)
        for i, j in combinations(range(len(a)), 2)
        if all(
            y[r] == y[s] or (words[r][i], words[r][j]) != (words[s][i], words[s][j])
            for r, s in combinations(range(4), 2)
        )
    ]
    assert minimal == list(product(range(3, 19), range(56, 76)))
    assert min((j - i + 1, i, j) for i, j in minimal) == (39, 18, 56)
    print("两侧各取一枚的极小固定地址组", len(minimal))

    # 两处局部二值词袋加一次非线性即可识别。
    def has(v, s):
        return int(tuple(tk.encode(s, add_special_tokens=False).ids) in grams(v, 4))

    assert [int(has(x, "不待周愛") == has(x, "因爲不乘馬")) for x in words] == y


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) not in (1, 3):
        raise SystemExit(__doc__)
    six()
    if len(sys.argv) == 3:
        real(*map(Path, sys.argv[1:]))
    print("OK")
