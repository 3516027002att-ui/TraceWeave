"""JSS 59(5) 第 14 页。只处理共享的四个输入，交叉行只作规则诊断。
python -B -X utf8 check_joint_inputs.py [paper.pdf tokenizer.json]
区间均为闭区间，断言配合文中单调性证明。无需模型前向。
"""

from fractions import Fraction as Q
from itertools import product
from pathlib import Path
from sys import argv
from unicodedata import normalize

from check_required_channels import grid


def load():
    numbers = (58, -95, 66, -118)
    boxes = [tuple(Q(2 * a + s, 20000) for s in (-1, 1)) for a in numbers]
    if len(argv) == 3:
        from check_mediation_zero import fitz, table, checked, blind, Tokenizer

        with fitz.open(checked(Path(argv[1]), blind.PAPER)) as pdf:
            pp = {
                i: " ".join(normalize("NFKC", pdf[i - 1].get_text()).split())
                for i in (14, 15)
            }
        obs, _ = table(
            pp, Tokenizer.from_file(str(checked(Path(argv[2]), blind.TOKEN)))
        )
        assert obs == boxes
    elif len(argv) != 1:
        raise SystemExit(__doc__)
    a, b, c, d = boxes
    return a, c, (-b[1], -b[0]), (-d[1], -d[0])


def r(x, u):
    return grid(x, -u)


def limits(x, y, u, v):
    assert 0 < x[0] < x[1] < y[0] < y[1] < u[0] < u[1] < v[0] < v[1]
    gap = r(x[0], u[1]) - r(y[1], v[0])
    assert gap == Q(811, 563040)
    # 任意可行斜率的粗上界，比两个偏导绝对值的下界都小。
    upper = (r(x[1], u[0]) - r(y[0], v[1])) / (v[0] - u[1])
    assert upper < min(t[0] / (10 * (t[1] + s[1]) ** 2) for t, s in [(x, u), (y, v)])
    fixed = tuple((p + q) / 2 for p, q in (x, y, u, v))
    a, b, c, d = fixed
    vals = [
        gap / (v[1] - u[0]),
        gap / (d - c),
        gap / (v[0] - u[1]),
        (r(a, c) - r(b, d)) / (d - c),
    ]
    assert vals == [
        Q(101375, 168912),
        Q(101375, 161874),
        Q(101375, 154836),
        Q(71750, 80937),
    ]
    print("两行，最宽松下界、固定输入中心加自由结果、共享真值、全用中心值")
    print(vals, [float(t) for t in vals])
    # 四行的精确半宽。下界来自共同一列或一行，给一组同时达到的真值。
    none = (r(y[0], u[1]) - r(x[1], v[0])) / 2
    only_a = (r(y[0], u[1]) - r(y[0], v[0])) / 2
    only_b = (r(y[0], u[1]) - r(x[1], u[1])) / 2
    assert (none, only_a, only_b) == (Q(4219, 1133440), Q(1441, 589260), Q(191, 141680))
    # 取同一套真值使三种比较同时达到下界。与宽松的逐格界比较。
    assert only_a > Q(117, 51520) and only_b > Q(67, 54740)
    print("交叉条件，不给列、只给 a、只给 b、给两列")
    for cols, bound in zip(
        [(), (0,), (1,), (0, 1)], (none, only_a, only_b, 0), strict=True
    ):

        def cost(vals):
            a, b, c, d = vals
            groups = {}
            for t in product((a, b), (c, d)):
                groups.setdefault(tuple(t[k] for k in cols), []).append(r(*t))
            return max((max(row) - min(row)) / 2 for row in groups.values())

        assert min(map(cost, product(x, y, u, v))) == bound
        assert cost((x[1], y[0], u[1], v[0])) == bound
        print(cols, bound, float(bound))
    # 仅在放大倍数给定且另有非减限制时，用有向差能排除第一列。
    assert x[1] < y[0] and u[1] < v[0]
    assert (
        min((r(a, c) - r(b, d)) / (d - c) for a, b, c, d in product(x, y, u, v))
        == vals[2]
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("需要启用断言")
    limits(*load())
