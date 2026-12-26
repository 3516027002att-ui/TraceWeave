"""单次报告中，地址、可保答案的理由、作者实际提出的理由。可选 --tokenizer 只核分词。"""

import argparse
from pathlib import Path
from itertools import product
from fractions import Fraction as F

from check_noise_data import original, GRID, anova
from check_noise_roles import point, edited
from check_pair_attempt import frozen, read, load
from propose_pair_readings import contrast


def check_edits(path):
    from tokenizers import Tokenizer
    from prepare_pair_article import TOK

    read(path, TOK)
    tokenizer = Tokenizer.from_file(str(path))
    text = "\n".join(load("text.json")["text"])
    expected = load("tokens.json.gz")["ids"]

    def ids(t):
        return tokenizer.encode(t, add_special_tokens=False).ids

    changes = [
        ("greater than for standard", "less than for standard", 1048),
        ("trends are negative", "trends are positive", 1060),
        (", so in fact", ", and in fact", 1062),
    ]
    assert ids(text) == expected
    seen = set()
    for bits in product((0, 1), repeat=3):
        alt = text
        for pick, (a, b, k) in zip(bits, changes, strict=True):
            assert text.count(a) == 1
            if pick:
                alt = alt.replace(a, b)
        now = ids(alt)
        delta = tuple(
            i for i, (x, y) in enumerate(zip(expected, now, strict=True)) if x != y
        )
        assert delta == tuple(e[-1] for e, w in zip(changes, bits, strict=True) if w)
        seen.add(delta)
    assert len(seen) == 8
    print("词位检查，未做前向。1048、1060、1062 可各自换词。只改词不保证整份论证成立。")


def reads():
    src = original()
    cases = {}
    for x, y in product((0, 1), repeat=2):
        rows = edited(src, swap=x, reflect=y)
        assert anova(rows) == anova(src)
        t = point(rows)
        assert t["N"] == t["P"] and t["N"] == bool(not y)
        assert t["D"] == bool(not (x ^ y))
        cases[t["D"], t["N"]] = t
    assert len(cases) == 4

    def table(k):
        return [[int(cases[a, b][k]) for b in [1, 0]] for a in [1, 0]]

    assert table("down") == [[1, 0], [0, 0]]
    assert table("absolute") == [[1, 0], [0, 1]]
    assert contrast(table("absolute")) == 2 and contrast(table("down")) == 1
    assert all(v["down"] == (v["D"] and v["P"]) for v in cases.values())
    # 保留方差表，把 S 和 M 的数据一并对调并换滤芯。
    flip_size = {"S": "M", "M": "S", "L": "L"}
    raw = edited(src, swap=True)
    fifth = {(s, t, z): raw[flip_size[s], t, z] for s, t, z in GRID}
    t = point(fifth)
    assert anova(src) == anova(fifth)
    assert t["N"] and t["D"] and not t["P"]
    assert t["down"] and t["absolute"]
    assert all(v["N"] or not v["P"] for v in [*cases.values(), t])
    assert [t[k] for k in ("A", "B")] == [F(-16, 3), F(-37, 12)]
    print(
        "保留方差表的 4 种排列中 P 与 N 同变。再对调两种尺寸及滤芯，P 失效而 N 成立。",
        t["A"],
        t["B"],
    )


def audit_link():
    obj = load("local.json.gz")
    fs = obj["frames"]
    tx = "\n".join(load("text.json")["text"])
    focus = [68, 69]
    assert obj["candidates"][133]["pair"] == focus
    # 方向、极性分别记录在不同字段，但原来源列表不允许以这两个字位作为中心。
    assert [5086, 5093] in fs[68]["fields"]["direction"]
    assert [5153, 5161] in fs[69]["fields"]["operation"]

    def show(k):
        return tx[slice(*fs[k]["span"])]

    assert (
        "greater than" in show(68)
        and "negative, so" in show(69)
        and "more pronounced" in show(69)
    )
    assert all(
        v["at"][0] == a for a, b in (focus, focus[::-1]) for v in obj["sources"][b][:2]
    )
    for a, b in (focus, focus[::-1]):
        k = next(
            n for n, c in enumerate(obj["candidates"]) if c["pair"] == sorted([a, b])
        )
        assert k == 133 and all(v[0] != a for v in obj["candidates"][k]["first"])
    print("两处逐侧名词提议互指。成组后不允许指向另一接收处。")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("keep assertions")
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--tokenizer", type=Path)
    opt = args.parse_args()
    frozen()
    reads()
    audit_link()
    if opt.tokenizer:
        check_edits(opt.tokenizer)
