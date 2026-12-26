"""直接按两项合法位置数相乘再减去共用冲突，核执行者的枚举。"""

from pathlib import Path
from itertools import product
import json, argparse

HERE = Path(__file__).resolve().parent


def load(p):
    return json.loads(p.read_bytes())


def one(c, d, x, y, fixed, exclusive):
    # P 取 (A,x) 与 (y,D)，Q 取 (x,B) 与 (C,y)，按 LL LR RL RR 列出。
    p, q, r, s = (
        int(y == 0),
        int(d == 0 and not fixed),
        int(x == y and not fixed),
        int(x == d),
    )
    a, b, g, h = (
        int(x == c),
        int(x == y and not fixed),
        int(c == 1 and not fixed),
        int(y == 1),
    )
    wp, wq = p + q + r + s, a + b + g + h
    # 甲的中间项冲突为 P 右 Q 左，乙的冲突为 P 左 Q 右。加回双算者。
    bad = (r + s) * (a + b) + (p + r) * (b + h) - r * b
    full = wp * wq - bad * exclusive
    assert 0 <= full <= wp * wq
    return [1 + wp + wq + full, wp + wq + full, full]


def check():
    rows = load(HERE / "枚举" / "counted.json")
    summary = {}
    n = weight = 0
    for k in range(2, 10):
        group = [0] * 12
        fixedboth = [0] * 12
        for c, d, x, y in product(range(k), repeat=4):
            if c == d:
                continue
            first, second, third, left, right, found = rows[n]
            assert (k, c, d, x, y) == (first, second, third, left, right)
            expected = sum(
                [one(c, d, x, y, f, e) for f, e in product(range(2), repeat=2)], []
            )
            assert found == expected
            n += 1
            weight += sum(found)
            for j, v in enumerate(found):
                group[j] += int(v > 0)
                if (c, d) == (0, 1):
                    fixedboth[j] += int(v > 0)
                    if j % 3 == 0:
                        assert v > 0
                    if j % 3 == 2:
                        assert bool(v) == (x == y and (j < 3 or x in (0, 1)))
            if (c, d) == (0, 1):
                assert bool(found[1]) == (x == y or x in (0, 1) or y in (0, 1))
                assert bool(found[4]) == bool(found[1])
                assert bool(found[7]) == (x in (0, 1) or y in (0, 1))
                assert bool(found[10]) == bool(found[7])
        assert fixedboth[:3] == [k * k, 5 * k - 6, k]
        assert fixedboth[5] == fixedboth[8] == fixedboth[11] == 2
        assert fixedboth[7] == fixedboth[10] == 4 * k - 4
        summary[str(k)] = dict(outer_fixed=fixedboth, overall=group)
    assert n == len(rows) == sum(k**3 * (k - 1) for k in range(2, 10))
    print(n, weight, summary["5"])
    return dict(total=n, sum=weight, by_levels=summary)


if __name__ == "__main__":
    assert __debug__
    p = argparse.ArgumentParser()
    p.add_argument("--check", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    res = check()
    if a.out:
        with a.out.open("x", encoding="utf8", newline="\n") as f:
            json.dump(res, f, indent=1)
    if a.check:
        assert res == load(a.check)
