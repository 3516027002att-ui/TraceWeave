"""只检查构造文本、版面和合法改动域。无模型前向。
python -B -X utf8 check_file_aliases.py tokenizer.json
"""

from collections import Counter
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path
import argparse
import re
from tokenizers import Tokenizer

TOKEN = "fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927"
OPEN = "We fitted the same transformation twice on the original training set. Each fit was saved once, under a different name, A or B."
END = " The files were read without any further fitting."


def render(k, first):
    r, c, *files = k
    t = f" For the training set we used the fit listed in file {'WX'[r]} in the log."
    t += f" The audit also mentioned the fit listed in file {'WX'[c]} in the log."
    t += " The test set used the saved fit listed in file Y."
    refs = "".join(
        f" File {name} refers to the saved fit {'AB'[f]} in the log."
        for name, f in zip("WXYZ", files, strict=True)
    )
    return OPEN + (refs + t if first else t + refs) + END


def answer(k):
    r, c, w, x, y, z = k
    return int((w, x)[r] == y)


def paths(s):
    # 仅读这个微型语法中写明的操作和引用。允许理由后置。
    uses = re.findall(r"\bused the (?:saved )?fit listed in file (\w)\b", s)
    refs = re.findall(r"\bFile (\w) refers to the saved fit (\w)\b", s)
    assert len(uses) == 2 and len(refs) == len(dict(refs)) == 4
    return tuple((u, dict(refs)[u]) for u in uses)


def grams(x, h):
    return [tuple(x[max(0, t - h + 1) : t + 1]) for t in range(len(x))]


def minimal(base, versions, psi):
    # 固定一个实际读法，在变动位置上枚举极小取证组。不等同于真实文本独立改动的可行性。
    sets = []
    for t in range(len(base) + 1):
        for ix in combinations(range(len(base)), t):
            if any(s.issubset(ix) for s in sets):
                continue
            if all(
                psi(k) == psi(base) or any(base[i] != k[i] for i in ix)
                for k in versions
            ):
                sets.append(frozenset(ix))
    return set(sets)


def check(tok, first):
    n = (86, 100, 34, 46, 58, 70) if first else (38, 52, 76, 88, 100, 112)
    trials = {
        t: (r, 1 - r, a, 1 - a, b, 1 - b)
        for t in product(range(2), repeat=3)
        for r, a, b in [t]
    }
    origin = trials[0, 0, 0]
    texts = {k: render(k, first) for k in trials.values()}
    words = {k: tok.encode(s, add_special_tokens=False).ids for k, s in texts.items()}
    main = words[origin]
    assert len(set(map(len, words.values()))) == 1 and len(main) == 126
    for (r, a, b), k in trials.items():
        assert (answer(k) == 1) == ((r + a + b) % 2 == 0)
        p, q = paths(texts[k])
        assert p[0] == "WX"[r] and q[0] == "Y" and (p[1] == q[1]) == bool(answer(k))
        changes = {
            i for i, (v, w) in enumerate(zip(main, words[k], strict=True)) if v != w
        }
        assert changes == {n[i] for i in range(6) if k[i] != origin[i]}
    # 因果卷积补零在各版首三个位置相同，暂用短串表示。
    for h in range(1, 6):
        assert all(
            Counter(grams(x, h)) == Counter(grams(main, h)) for x in words.values()
        )
    assert any(Counter(grams(x, 6)) != Counter(grams(main, 6)) for x in words.values())
    g4 = {k: grams(x, 4) for k, x in words.items()}
    assert all(len({v[t] for v in g4.values()}) <= 2 for t in range(126))
    # 同一版中六处各影响四个窗口。任何四词窗口至多见一个改动。
    use = {t for i in n for t in range(i, i + 4)}
    assert len(use) == 24
    assert use == {i for i in range(126) if len({x[i] for x in g4.values()}) > 1}
    # 两组登记前后各写一次的次序会改变可见范围。末句固定。
    for a, b in product(range(2), repeat=2):
        win1, win2 = (g4[trials[r, a, b]] for r in range(2))
        if first:
            assert win1[:75] == win2[:75]
        else:
            assert win1[56:] == win2[56:]

    def locations(s):
        return sorted(tuple(sorted(n[i] for i in f)) for f in s)

    m0 = minimal(origin, trials.values(), answer)
    wide = list(product(range(2), repeat=6))
    m1 = minimal(origin, wide, answer)
    assert len(m0) == 8 and all(len(u) == 3 for u in m0)
    assert m1 == {frozenset((0, 2, 4))}
    same = (0, 1, 0, 0, 0, 1)
    m2 = minimal(same, wide, answer)

    def named(k):
        return (k[0], k[k[0] + 2], k[4])

    assert m2 == {frozenset((0, 2, 4)), frozenset((2, 3, 4))}
    assert minimal(same, wide, named) == m1
    print(
        "登记在前",
        first,
        "词数",
        len(main),
        "变动位",
        n,
        "长度 4 的不同窗口数",
        len(set(grams(main, 4))),
    )
    print("联动", locations(m0), "独立", locations(m1), "两处同名", locations(m2))
    print(
        "只给局部窗口多重集的多数答案",
        max(Counter(answer(k) for k in trials.values()).values()),
        "/",
        len(trials),
    )
    print(
        "明确回指的文本规则",
        sum(
            (p[1] == q[1]) == bool(answer(k))
            for k, t in texts.items()
            for p, q in [paths(t)]
        ),
        "/",
        len(trials),
    )
    return main


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("保留断言")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tok", type=Path)
    p = ap.parse_args().tok
    assert sha256(p.read_bytes()).hexdigest() == TOKEN
    tk = Tokenizer.from_file(str(p))
    after = check(tk, False)
    before = check(tk, True)
    print("前后两种次序相同的词频", Counter(after) == Counter(before))
