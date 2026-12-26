"""纯文本生成 inputs.json；只使用标准库，不包含正确答案。"""

import json
from itertools import product
from pathlib import Path


TEMPLATE = (
    "The symbols are the {S1} and the {S2}. "
    "The groups are the {G1} and the {G2} groups. "
    "The {P1} link the first symbol to the {X} group and the second symbol to the {Y} group. "
    "The {P2} link the first symbol to the {Y} group and the second symbol to the {X} group."
)


def tail_suffix(f, e):
    if e == 0:
        a, b = "authors", "reviewers"
    elif e == 1:
        a, b = "reviewers", "authors"
    else:
        if f == 0:
            a, b = "authors", "reviewers"
        else:
            a, b = "reviewers", "authors"
        return (
            f" The key proposed by the {a} is rejected. "
            f"The key proposed by the {b} is rejected."
        )
    if f == 0:
        return (
            f" The key proposed by the {a} is adopted. "
            f"The key proposed by the {b} is rejected."
        )
    return (
        f" The key proposed by the {b} is rejected. "
        f"The key proposed by the {a} is adopted."
    )


def make_rows():
    rows = []
    for bits in product("01", repeat=4):
        a, b, c, d = bits
        s1, s2 = (
            ("diamonds", "crosses") if a == "0" else ("crosses", "diamonds")
        )
        g1, g2 = ("test", "control") if b == "0" else ("control", "test")
        p1, p2 = (
            ("authors", "reviewers") if c == "0" else ("reviewers", "authors")
        )
        x, y = ("first", "second") if d == "0" else ("second", "first")
        t = TEMPLATE.format(
            S1=s1, S2=s2, G1=g1, G2=g2, P1=p1, P2=p2, X=x, Y=y
        )
        tails = [
            t + tail_suffix(f, e)
            for f in (0, 1)
            for e in (0, 1, 2)
        ]
        items = []
        for pi, pval in enumerate(("authors", "reviewers")):
            for si, sval in enumerate(("diamonds", "crosses")):
                items.append(
                    [
                        f"p{pi}{si}",
                        t
                        + f" Under the proposal by the {pval}, the {sval} denote the",
                        [" test", " control"],
                    ]
                )
        for f in (0, 1):
            for e in (0, 1, 2):
                tail = tails[f * 3 + e]
                items.append(
                    [
                        f"{f}{e}s",
                        tail + " Official source:",
                        [" authors", " reviewers", " neither"],
                    ]
                )
                items.append(
                    [
                        f"{f}{e}0",
                        tail + " Official group for the diamonds:",
                        [" test", " control", " unknown"],
                    ]
                )
                items.append(
                    [
                        f"{f}{e}1",
                        tail + " Official group for the crosses:",
                        [" test", " control", " unknown"],
                    ]
                )
        rows.append(
            {
                "id": "".join(bits),
                "t": t,
                "tails": tails,
                "items": items,
            }
        )
    return rows


def main():
    rows = make_rows()
    assert len(rows) == 16
    assert all(len(row["tails"]) == 6 for row in rows)
    assert all(len(row["items"]) == 22 for row in rows)
    path = Path(__file__).with_name("inputs.json")
    data = (
        json.dumps(rows, ensure_ascii=False, indent=2) + "\n"
    ).encode("utf-8")
    with path.open("wb") as f:
        f.write(data)
    print(
        "已生成",
        path,
        "行数",
        len(rows),
        "题数",
        sum(len(row["items"]) for row in rows),
    )


if __name__ == "__main__":
    main()
