"""只核第 6 页图 3 的柱高、两种比较和一个遮蔽问题。无模型。
python -B check_bmj_stages.py article.pdf
"""
from fractions import Fraction as Q
from hashlib import sha256
from pathlib import Path
import sys

import fitz


def recover(path):
    assert sha256(path.read_bytes()).hexdigest() == "84f03e3f6b0dd591c3a76777a736635e87ac07c7fba96b64931ca96682622da6"
    with fitz.open(path) as doc:
        page = doc[5]
        items = page.get_drawings()
        bg = items[1]["rect"]
        labels = [w[4] for w in page.get_text("words") if 380 < w[0] and 707 < w[1] < 709]
        assert labels == ["0", "≥1", "≥2", "≥3", "≥4", "≥5"]
        assert "Intervention A main villages" in page.get_text()
        assert "Intervention B main villages" in page.get_text()
        bars = items[3:15]
        for i, g in enumerate(bars):
            assert abs(g["rect"].y1-bg.y1) < 0.002
            assert g["fill"] == items[15+i % 2]["fill"]
        raw = [[80*(bg.y1-g["rect"].y0)/bg.height for g in bars[k::2]] for k in (0, 1)]
        for values in raw:
            print("图上高度，百分数", [round(t, 4) for t in values])
        # 固定为一位小数的图形读数。只用累计五栏。
        a, b = [tuple(Q(round(z*10), 10) for z in v[1:]) for v in raw]
        return a, b


def scores(x, y, first=False):
    assert all(100 >= z[0] >= z[1] >= z[2] >= z[3] > 0 and z[3] >= z[4] >= 0 for z in (x, y))
    x, y = (Q(100),)+x, (Q(100),)+y
    gap = [b-a for a, b in zip(x, y)]
    ids = range(1 if first else 2, 6)
    jump = [gap[k]-gap[k-1] for k in ids]
    rate = [100*(y[k]/y[k-1]-x[k]/x[k-1]) for k in ids]
    for j, k in enumerate(ids):
        assert jump[j] == x[k-1]*rate[j]/100-gap[k-1]*(1-y[k]/y[k-1])
    return jump, rate


def both(v):
    # 末尾三项依次是第三、四、五次
    return min(v[-3:-1]) > max(v[:-3]+v[-1:])


def show(values):
    return [round(float(x), 5) for x in values]


def bounds(x, y, e, keep):
    # 已读的每个数允许在闭区间 ±e 内。keep 是 B 的第一或第二栏。
    a1, a2, a3, a4, a5 = x
    _, _, b3, b4, b5 = y
    cap = y[keep-1]
    j = (a1-a2+2*e, b3-cap+a2-a3-4*e, b4-b3+a3-a4-4*e, a4-a5+2*e)
    c = (100*(1-(a2-e)/(a1+e)), 100*((b3-e)/(cap+e)-(a3+e)/(a2-e)),
         100*((b4-e)/(b3+e)-(a4+e)/(a3-e)), 100*((b5+e)/(b4-e)-(a5-e)/(a4+e)))
    return j, c


def adverse(x, y, e, keep):
    # 令第三项条件差取下界，第五项取上界。二者在同一条单调曲线上达到。
    a1, a2, a3, a4, a5 = x
    _, _, b3, b4, b5 = y
    cap = y[keep-1]
    a = (a1, a2-e, a3+e, a4+e, a5-e)
    b = ((cap+e if keep == 1 else y[0]), cap+e, b3-e, b4-e, b5+e)
    _, c = scores(a, b)
    _, u = bounds(x, y, e, keep)
    assert (c[1], c[3]) == (u[1], u[3])
    return c


def check(x, y):
    print("A、B 固定到 0.1 个百分点", show(x), show(y))
    assert [z*10 for z in x+y] == [770, 698, 423, 232, 164, 745, 694, 550, 459, 383]
    for include in [False, True]:
        j, c = scores(x, y, include)
        print("比较首次", include, "差距的增量", show(j), "条件差", show(c))
        assert both(j) and both(c) and j[-3] > j[-2] and c[-3] < c[-2]
    for i, value in [(0, 100), (1, x[2]), (2, x[3]), (3, x[2]), (4, 0), (7, y[1]), (8, y[4])]:
        pos = list(x+y)
        pos[i] = Q(value)
        assert not any(map(both, scores(tuple(pos[:5]), tuple(pos[5:]))))
    assert not any(map(both, scores(x, (Q(80), Q(80))+y[2:])))
    assert not any(map(both, scores(x, (Q(100),)+y[1:], True)))
    j, c = scores(x, y[:4]+(Q(42),))
    assert both(j) and not both(c)
    print("B5 改成 42", show(j), show(c))
    for keep in [1, 2]:
        for e in [Q(0), Q("0.05")]:
            j, c = bounds(x, y, e, keep)
            print("留 B", keep, "半径", e, "界", show(j), show(c))
            assert both(j) and both(c) == (e == 0 or keep == 2)
    for keep, lo, hi in [(1, "0.02948", "0.02949"), (2, "0.36499", "0.36501")]:
        assert both(bounds(x, y, Q(lo), keep)[1])
        assert not both(adverse(x, y, Q(hi), keep))
    assert not both(adverse(x, y, Q("0.05"), 1))
    for i, changed in [(2, x[3]), (3, x[2]), (4, 0), (7, y[1]), (8, y[4]), (9, y[3])]:
        pos = list(x+y)
        pos[i] = Q(changed)
        j, c = scores(tuple(pos[:5]), tuple(pos[5:]))
        assert c[-2] <= c[-1]
        assert (j[-2] > j[-1]) == (i == 9)
    print("已核图上读数及指定比较的界与反例。未使用个体数据。")


if __name__ == "__main__":
    check(*recover(Path(sys.argv[1])))
