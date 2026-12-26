"""caret 的已知句法、第一轮原词与样本标准差对照。无外部代码执行。
python -B -X utf8 check_caret_transfer.py paper.pdf roles.conllu [--tok tokenizer.json]
"""

from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations, combinations_with_replacement, product
from pathlib import Path
import re

import propose_caret_roles as roles
from check_caret_alignment import TOKEN, pages

CACHE = "9b4d75d228c319928b121b59ec076c84e2de38eb41afc219cc90ae8cb768eae2"
PROG = "fd188d22c0b1a56a2ecb3a85321e733f38c2800ba8e5c70b3959374559414e56"


def parse_cached(pdf, path):
    assert sha256(path.read_bytes()).hexdigest() == CACHE
    assert sha256(Path(roles.__file__).read_bytes()).hexdigest() == PROG
    parts = roles.view(pdf)
    variants = roles.versions(parts[89][1])
    out = []
    for rec in path.read_bytes().decode().split("# entry = ")[1:]:
        header, *ls = rec.splitlines()
        i, k, j = map(int, header.split())
        assert i == 89
        v = variants[k][1][j].replace("□", "given")
        assert "# text = " + v in ls
        r = [
            u.split("\t")
            for u in ls
            if u and u[0].isdigit() and u.split("\t")[0].isdigit()
        ]
        d = {int(t[0]): (t[1], t[2], int(t[6]), t[7]) for t in r}
        for z, (w, lemma, par, rel) in d.items():
            if lemma != "apply":
                continue
            neg = [
                t
                for t, (word, _, p, _) in d.items()
                if word.lower() in {"not", "never"} and p == z
            ]
            mod = [
                t
                for t, (word, _, p, _) in d.items()
                if word.lower() in {"can", "may", "could"} and p == z
            ]
            dest = [t for t, (word, _, p, r) in d.items() if p == z and r == "obl"]
            conj = [t for t, (word, _, p, r) in d.items() if p in dest and r == "conj"]
            other = [t for t, (word, _, p, r) in d.items() if word == "or" and t > z]
            # 开发用局部词面备选。分别留后段词和作用谓词，此处不认定所有 or 都可拆。
            alt = re.findall(
                r"\bapplied to the ([a-z]+ [a-z]+) or ([a-z]+ [a-z]+)\b", v
            )
            out.append(
                (
                    k,
                    bool(mod),
                    bool(neg),
                    [d[t][0] for t in dest + conj],
                    bool(other),
                    alt,
                )
            )
    assert [x[0] for x in out] == list(range(9))
    print("版本、直接情态、直接否定、直接目标及其并列、后续或、表面两段")
    for x in out:
        print(*x)
    assert [k for k, m, b, d, c, a in out if b] == [4]
    assert [k for k, m, b, d, c, a in out if len(d) == 2] == [2, 7]
    assert [k for k, m, b, d, c, a in out if not c] == [6]
    return parts


def token_sites(pdf, path):
    assert sha256(path.read_bytes()).hexdigest() == TOKEN
    from tokenizers import Tokenizer

    tk = Tokenizer.from_file(str(path))
    text = pages(pdf)[4]

    def tokens(s):
        return tk.encode(s, add_special_tokens=False)

    enc = tokens(text)
    pat = r"us- ing the training set|can be applied to the test set or future samples|preProcess\(trainDescr\)|predict\(xTrans, [a-zA-Z]+\)"
    for m in sorted(
        [*re.finditer(pat, text), *re.finditer(r"\bxTrans\b", text)],
        key=lambda t: t.start(),
    ):
        xs = [
            k for k, (a, b) in enumerate(enc.offsets) if a < m.end() and b > m.start()
        ]
        print("页 5", m.start(), m[0], xs[0], xs[-1] + 1)
    for old, new, positions in [
        ("can be applied to the test set", "cannot be applied to the test set", [368]),
        ("determine values", "check values", [356]),
        ("the test set or future", "the training set or future", [373]),
        ("us- ing the training set", "us- ing the test set", [365]),
        (
            "training set and can be applied to the test set",
            "test set and can be applied to the training set",
            [365, 373],
        ),
    ]:
        assert text.count(old) == 1
        both = tokens(text.replace(old, new))
        changes = [
            (i, enc.ids[i], both.ids[i])
            for i in range(min(len(enc.ids), len(both.ids)))
            if enc.ids[i] != both.ids[i]
        ]
        assert (
            len(enc.ids) == len(both.ids) == 569
            and [k for k, *_ in changes] == positions
        )
        if len(positions) == 2:
            assert Counter(enc.ids) == Counter(both.ids)
        print("局部", new, len(enc.ids), len(both.ids), len(changes), changes[:2])


def moments(x):
    m = sum(x, F()) / len(x)
    return m, sum((t - m) ** 2 for t in x) / (len(x) - 1)


def copy_changes(x):
    n = len(x)
    m, s2 = moments(x)
    assert s2
    mean, scale = set(), set()
    for i, u in enumerate(x):
        d = u - m
        new_m, new_s2 = moments(x + (u,))
        assert new_m == m + d / (n + 1)
        assert new_s2 == s2 * (n - 1) / n + d**2 / (n + 1)
        if m != new_m:
            mean.add(i)
        if s2 != new_s2:
            scale.add(i)
        if n > 2:
            m1, s1 = moments(x[:i] + x[i + 1 :])
            assert m1 == m - d / (n - 1)
            assert s1 == ((n - 1) * s2 - n * d**2 / (n - 1)) / (n - 2)
    assert mean & scale and len(mean) >= 2 and len(scale) >= 2
    return mean, scale


def test_numeric():
    # 直接取有限小例，避免据枚举断言一般定理。
    for x in [
        (-1, 1),
        (-1, 0, 1),
        (-1, -1, 1, 1),
        (0, 0, 1),
        (0, 0, 0, 2),
        (1, 1, 1, -1, -1, -1),
    ]:
        u, v = copy_changes(x)
        print("列、均值与尺度共同变化的复制位置", x, sorted(u & v))
    w = (-1, -1, 1, 1)
    assert all(moments(w[:j] + w[j + 1 :])[1] == moments(w)[1] for j in range(4))
    # 由数值不同的两个旧行的输出可读出唯一中心和正尺度，直接比方差免开方误差。
    m, v = moments((-1, 0, 1))
    assert (m, v) == (0, 1)
    p, q = moments((-1, 0, 1, 1))
    assert (p, q) == (F(1, 4), F(11, 12))
    assert len(set(product([m, p], [v, q]))) == 4
    # 多列各自可复制一行，独立挑选的列表合并后会抵消。
    cols = [(-1, 1, 0, 0), (0, 0, -1, 1), (-1, 0, 1, 0)]

    def probe(rows):
        return [
            (moments(col + tuple(col[i] for i in rows)), moments(col)) for col in cols
        ]

    def all_change(r):
        return all(m != n and v != w for (m, v), (n, w) in probe(r))

    assert not any(all_change((j,)) for j in range(4))
    assert not all_change((0, 2))
    assert all_change((0, 3))
    print(
        "能共同分开的两次追加",
        [r for r in combinations_with_replacement(range(4), 2) if all_change(r)],
    )


def test_identity():
    # 园日相同。第一个字段为家长，第二个为孩子。
    base = (("P", "a"),)

    def report(rows):
        return len(rows), len(set(t for p, t in rows)), len(set(p for p, t in rows))

    for extra in [(("P", "a"),), (("P", "b"),), (("Q", "b"),)]:
        print("记录、孩子、家长数", extra, report(base + extra))
    assert len({report(base + (t,)) for t in [("P", "a"), ("P", "b"), ("Q", "b")]}) == 3
    # 两个有同伴的批次都含 P，交集没有另一位家长。
    ps = "PQR"

    masks = [frozenset(t) for t in combinations(ps, 2)]
    views = [mask - {"P"} for mask in masks if "P" in mask]
    assert all(views) and not frozenset.intersection(*views)
    print("两次都答有，实际证人", views)
    print("两两样本中各身份出现次数", Counter(p for a in masks for p in sorted(a)))


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("pdf", type=Path)
    ap.add_argument("cache", type=Path)
    ap.add_argument("--tok", type=Path)
    args = ap.parse_args()
    if not __debug__:
        raise SystemExit("保留断言")
    parse_cached(args.pdf, args.cache)
    if args.tok:
        token_sites(args.pdf, args.tok)
    test_numeric()
    test_identity()
