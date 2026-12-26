"""只用已封存数据。把可核算的方向和转述、原文依据、来源归属分开。"""

from fractions import Fraction as F
from itertools import combinations
from check_pair_attempt import frozen, load
from check_noise_data import GRID, anova, original, quantities


def edited(rows, shift=(0, 0, 0), swap=False, reflect=False):
    other = {"Std": "Octel", "Octel": "Std"}
    out = {}
    for x, t, z in GRID:
        v = rows[x, other[t] if swap else t, z]
        out[x, t, z] = tuple(
            (F(323, 2) - w if reflect else w) + shift["SML".index(x)] for w in v
        )
    assert all(
        F(76) <= y <= F(171, 2) and (2 * y).denominator == 1
        for values in out.values()
        for y in values
    )
    return out


def point(rows):
    cells, q, p, g = quantities(rows)
    a, b = q["Std"][-1], q["Octel"][-1]

    def positive(t):
        return max(t, 0)

    # P 被理解为同权总体数值峰，不把被转述解释本身当作观测。
    return dict(
        P=min(p[:2]) > 0,
        D=b > a,
        N=max(a, b) < 0,
        down=positive(-a) > positive(-b),
        absolute=abs(a) > abs(b),
        A=a,
        B=b,
        gap=g[-1],
        pooled=p[-1],
        cells=cells,
    )


def minimal(rows, fields, goal):
    """只对指定读数、固定原实例和显式列出的反例。全域充分性另用解析证明。"""
    ref = rows[0]
    wins = []
    for n in range(len(fields) + 1):
        for sub in combinations(fields, n):
            if any(set(r) <= set(sub) for r in wins):
                continue
            if all(
                v[goal] == ref[goal] or any(v[f] != ref[f] for f in sub) for v in rows
            ):
                wins.append("".join(sub))
    return wins


def verify():
    r = original()
    vals = {
        "base": r,
        "swap": edited(r, swap=True),
        "mirror": edited(r, swap=True, reflect=True),
        "L+5.5": edited(r, (0, 0, F(11, 2))),
        "S+1": edited(r, (1, 0, 0)),
        "M-4": edited(r, (0, -4, 0)),
        "M-5": edited(r, (0, -5, 0)),
    }
    rows = []
    st = anova(r)
    for label, edited_rows in vals.items():
        t = point(edited_rows)
        a, b = t["A"], t["B"]
        assert t["absolute"] == ((b - a) * (a + b) < 0)
        assert t["down"] == (b > a and a < 0)
        assert (a + b) / 2 == t["pooled"]
        if t["P"] and t["D"]:
            assert t["down"] and t["absolute"]
        if t["N"] and t["D"]:
            assert t["down"] and t["absolute"]
        if label in ("swap", "mirror"):
            assert st == anova(edited_rows)
        if label in ("mirror", "L+5.5", "S+1", "M-4", "M-5"):
            assert quantities(r)[-1] == quantities(edited_rows)[-1]
        if label in ("L+5.5", "S+1", "M-4", "M-5"):
            assert [k for k, v in anova(edited_rows).items() if st[k] != v] == ["size"]
        rows.append(t)
        print(
            label, *(str(t[k]) for k in ("A", "B", "P", "D", "N", "down", "absolute"))
        )
    assert rows[3]["P"] and not rows[3]["N"]
    assert not rows[4]["P"] and rows[4]["N"]
    assert rows[5]["down"] and not rows[5]["absolute"]
    assert rows[2]["D"] and not rows[2]["down"] and not rows[2]["absolute"]
    for goal in ("down", "absolute"):
        assert minimal(rows, "DNP", goal) == ["DN", "DP"]
        assert minimal(rows, "DN", goal) == ["DN"]
    assert minimal(rows, "DNP", "N") == ["N"]
    # 显示平方和已足，两个印刷值按正负半个末位放宽。
    stats = load("数值复算/tables.json")["13"]
    a, b = [
        F(
            next(
                line.split()[3]
                for line in stats.splitlines()
                if line.split()[1:2] == [name]
            )
        )
        for name in ("size", "size:type")
    ]
    err = F(1, 2000)
    assert (a, b) == (F("260.514"), F("8.042"))
    assert a - err > 4 * (b + err)
    exact = st["size"][1]
    interaction = st["size:type"][1]
    assert exact == F(18757, 72) and interaction == F(193, 24)
    # 总平均的二阶对比及其偏离。两种滤芯，各尺寸、各滤芯下均有 6 个观测。
    co, grp, pool, gap = quantities(r)
    x, y = pool[:2]
    assert exact == 8 * (x * x - x * y + y * y)
    assert pool[-1] == -x - y and (x + y) ** 2 > exact / 8
    assert (gap[-1] / 2) ** 2 <= interaction / 2
    # 取主效应三均值 (-1,0,-e)，组间半差 c*(1,-2,1)。
    # c=(1+2e)/6 使 Octel 的二次趋势为 +e，平方和比从下方逼近四。
    for e in [F(1, 10), F(1, 1000), F(1, 1000000)]:
        c = (1 + 2 * e) / 6
        mock = {
            (s, t, z): (
                F(80)
                + (-1, 0, -e)[i]
                + (1 if t == "Octel" else -1) * c * (1, -2, 1)[i],
            )
            * 3
            for s, t, z in GRID
            for i in ["SML".index(s)]
        }
        assert point(mock)["P"] and point(mock)["B"] == e
        ss = anova(mock)
        ratio = ss["size"][1] / ss["size:type"][1]
        assert ratio == 4 * (1 - e + e**2) / (1 + 2 * e) ** 2 < 4
    print(
        "显示值的最坏比",
        float((a - err) / (b + err)),
        "实际",
        float(exact / interaction),
    )
    print(
        "对两种末端提问，三条可核事实中的极小组均为 DN、DP。附加方差表和峰值后 N 可由前文恢复。"
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("keep assertions")
    frozen()
    verify()
