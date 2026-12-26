"""控制改写取自段 31 的两个命题。只检查原词对齐与按指定读法规约的可辨认性。"""

import argparse
from collections import Counter
from itertools import product
from pathlib import Path

from check_noise_data import original, anova
from check_noise_roles import edited, point
from check_pair_attempt import frozen, load, read
from prepare_pair_article import TOK

CONTEXT = "Given that both quadratic trends are negative, "
SIGNED = "the quadratic trend for Octel is greater than for standard filter types"
CURVE = "the downward curvature is more pronounced for standard filters than for Octel"


def examples():
    assert SIGNED in load("text.json")["text"][31]
    p = point(original())
    assert p["D"] and p["N"] and p["down"]
    cases = {}
    for first, link in product(("D", "C"), ("so", "because")):
        names = {"D": SIGNED, "C": CURVE}
        second = "C" if first == "D" else "D"
        sentence = f"{CONTEXT}{names[first]}, {link} {names[second]}."
        # 只定义给出的受控语法。共同条件不作为用法标签的一部分。
        edge = (first, second) if link == "so" else (second, first)
        cases[first, link] = (sentence, edge)
    assert len({s for s, _ in cases.values()}) == 4
    for i in (0, 1):
        for value in {k[i] for k in cases}:
            assert {edge for k, (_, edge) in cases.items() if k[i] == value} == {
                ("D", "C"),
                ("C", "D"),
            }
    return cases


def token_test(path, cases):
    from tokenizers import Tokenizer

    read(path, TOK)
    tokenizer = Tokenizer.from_file(str(path))
    seq = {}
    for k, (sentence, edge) in cases.items():
        enc = tokenizer.encode(sentence, add_special_tokens=False)
        ids = enc.ids
        assert len(ids) == 37 and tokenizer.decode(ids) == sentence
        assert ids[22] == {"so": 748, "because": 1521}[k[1]]
        assert sentence[slice(*enc.offsets[22])] == " " + k[1]
        assert ids[6] == 7968 and ids[21] == 11
        seq[k] = ids
        print(k, edge, len(ids), "连接词", ids[22])

    def changes(x, y):
        return frozenset(
            i for i, (a, b) in enumerate(zip(seq[x], seq[y], strict=True)) if a != b
        )

    order = frozenset(range(9, 21)) | frozenset(range(24, 36))
    for col in zip(*seq.values(), strict=True):
        # 固定地址的任一 ID 在两个方向下出现次数相同。
        assert Counter(
            code
            for code, (_, edge) in zip(col, cases.values(), strict=True)
            if edge[0] == "D"
        ) == Counter(
            code
            for code, (_, edge) in zip(col, cases.values(), strict=True)
            if edge[0] == "C"
        )
    for key, (_, label) in cases.items():
        same_word = ("D" if key[0] == "C" else "C", key[1])
        assert Counter(seq[same_word]) == Counter(seq[key])
        assert seq[same_word][8:21] == seq[key][23:36]
        bad = {changes(key, other) for other, (_, e) in cases.items() if e != label}
        assert bad == {frozenset((22,)), order}
        # 唯一两组异向差异分别是单字位与 24 个位置。按包含极小等于各取一项。
        supports = [frozenset((22, j)) for j in order]
        for pair in supports:
            assert all(pair & a for a in bad)
            assert all(any(not ((pair - {j}) & a) for a in bad) for j in pair)
        assert all(not ({6} & a) for a in bad)
    print("四版各有 24 组极小词位。均要求第 22 枚与一个能识别顺序的词位。")


def remove_qualifier():
    """只验算反例和实际语句的非空性。对任意实数的保证见专题推导。"""
    src = original()
    variants = [edited(src, swap=i, reflect=j) for i, j in product((0, 1), repeat=2)]
    assert all(anova(x) == anova(src) for x in variants)
    values = [point(r) for r in variants]
    for p in values:
        assert p["down"] == (p["D"] and p["A"] < 0)
        if p["N"]:
            assert p["D"] == p["down"] == p["absolute"]
    assert all(values[0][k] for k in ("D", "down", "absolute", "N", "P"))
    assert values[3]["D"] and not values[3]["down"] and not values[3]["absolute"]
    assert values[1]["absolute"] and not values[1]["D"]
    for target in ("down", "absolute"):
        for a, b in [("D", target), (target, "D")]:
            assert not any(p["N"] and p[a] and not p[b] for p in values)
            fails = [p for p in values if p[a] and not p[b]]
            assert bool(fails) == ((a, b) != ("down", "D"))
    print("撤去同负的条件，正向存在反例。改查绝对幅度，两个方向都有反例。")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("keep assertions")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tokenizer", type=Path)
    path = ap.parse_args().tokenizer
    frozen()
    data = examples()
    remove_qualifier()
    if path:
        token_test(path, data)
    else:
        print("仅检查两种顺序与两种连接的受控读法。未提供词表，跳过分词。")
