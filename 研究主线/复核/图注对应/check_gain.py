"""对固定图注的观测，用有理数复核求解器的最优值与无界性。没有新增模型运行。"""

from fractions import Fraction as F
from itertools import product

from check_scores import ROOT, read, response

DIR = ROOT / "单调复算"


def bounds(rows, cap=None):
    """y = f(x) + s*t + e，f(0)=0。cap=None 只需非降，cap=1 另限斜率上界。"""
    entries = [(*row, 1) for row in rows] + [(F(0), F(0), F(0), 0)]
    low, high = [], []
    floor, null = F(0), F(0)
    # 每份下端点不能超过另一份上端点加上可能增长的幅度。
    for (x, y, s, a), (u, v, t, b) in product(entries, repeat=2):
        if not (a + b) or (cap is None and x > u):
            continue
        gap = y - v - (cap or 0) * max(x - u, 0)
        null = max(null, gap / (a + b))
        if s == t:
            floor = max(floor, gap / (a + b))
        elif s > t:
            low.append((gap / (s - t), (a + b) / (s - t)))
        else:
            high.append((gap / (s - t), (a + b) / (t - s)))
    err = max(
        [floor] + [(left - right) / (c + d) for left, c in low for right, d in high]
    )
    lo = max((left - c * err for left, c in low), default=None)
    hi = min((right + d * err for right, d in high), default=None)
    assert lo is None or hi is None or lo <= hi
    # 给两个端点和固定为零的情形构造非降函数，独立检验所有不等式。
    for theta, E in [(lo, err), (hi, err), (F(0), null)]:
        if theta is None:
            continue

        def fit(x):
            return max(
                y - s * theta - a * E - (cap or 0) * max(u - x, 0)
                for u, y, s, a in entries
                if cap is not None or u <= x
            )

        fx = sorted((x, fit(x)) for x, _, _, _ in entries)
        assert fit(0) == 0
        for (x, y), (u, v) in zip(fx, fx[1:]):
            assert v >= y and (cap is None or v - y <= cap * (u - x))
        assert max(abs(y - fit(x) - s * theta) for x, y, s in rows) == E
    return err, null, lo, hi


def audit(rows, ref):
    err, null, lo, hi = bounds(rows)
    for j, (E, theta, fx) in enumerate(ref):
        E, theta = F(E), F(theta)
        assert E == (null if j == 1 else err)
        if j == 1:
            assert not theta
        if j == 2:
            assert theta == lo
        if j == 3:
            assert theta == hi
        pts = [(x, F(z)) for (x, _, _), z in zip(rows, fx, strict=True)] + [(0, 0)]
        assert all(x > u or y <= v for (x, y), (u, v) in product(pts, repeat=2))
        assert (
            max(
                abs(y - F(z) - s * theta) for (x, y, s), z in zip(rows, fx, strict=True)
            )
            == E
        )
    assert len(ref) == (3 if hi is None else 4)
    for cap in (None, 1):
        vals = bounds(rows, cap)
        print(
            "斜率上限",
            cap,
            "最优误差、零效应误差、下端、上端",
            [float(x) if x is not None else "无界" for x in vals],
        )


def main():
    obs = response()["answers"]
    src = read(
        DIR / "data.json",
        "6bc1e824e2558b22097793c1dc957ecc144efb765f0f661ea4ebf99707d100cf",
    )
    ans = read(
        DIR / "result.json",
        "37cf5bcbb9c1b2ad58b75d4ac1d7ea96c7f6fc3c6c5d1c2e86772c7340e034d8",
    )
    rows = [tuple(map(F, r)) for r in src]
    for i, (x, y, s) in enumerate(rows):
        assert obs[8 + i]["difference"] == x and obs[16 + i]["difference"] == y
        assert s == (1, -1, -1, 1, -1, 1, 1, -1)[i]
    paired = [
        tuple((p - q) / 2 for p, q in zip(a, b, strict=True))
        for a, b in zip(rows[::2], rows[1::2], strict=True)
    ]
    for x, y, s in rows:
        alternative = (x + F(7, 10)) / 2
        assert x * y > 0 and x * alternative > 0
        assert min(s * (alternative - x), s * (y - x)) > F(1, 10000)
    for x, y, s in paired:
        assert x * y > 0 and abs(y) < abs(x) and s * x < 0
    # 原先尝试同时要求奇对称与不扩张。相邻两点的斜率超过 4，二者不能兼得。
    points = sorted([(abs(x), abs(y)) for x, y, _ in paired] + [(0, 0)])
    slopes = [(v - y) / (u - x) for (x, y), (u, v) in zip(points, points[1:])]
    assert all(c > 0 for c in slopes) and slopes[1] > 4
    print("同一奇函数在正半轴四段的斜率", [float(x) for x in slopes])
    signed = sorted([(x, y) for x, y, _ in paired] + [(0, 0)])
    rates = [(v - y) / (u - x) for (x, y), (u, v) in zip(signed, signed[1:])]
    assert all(0 < c < 1 for c in rates)
    print("保留有符号端点的四段斜率", [float(x) for x in rates])
    # U 未给顺序，但两问半差和 D 比，仍会误报全部按反向移动。
    u = [F(a["difference"]) for a in obs[24:]]
    assert all(
        s * ((u[2 * i] - u[2 * i + 1]) / 2 - x) > F(1, 10000)
        for i, (x, y, s) in enumerate(paired)
    )
    assert len(ans["errors"]) == 1
    fault = ans["errors"][0]
    assert (fault["input"], fault["lp"]) == ("paired", 4) and "unbounded" in fault[
        "message"
    ]
    audit(rows, ans["raw"])
    audit(paired, ans["paired"])
    assert bounds(paired)[3] is None
    assert bounds(rows, 1)[2] > 0 and bounds(rows, 1)[0] < bounds(rows, 1)[1]
    assert bounds(rows)[0] == bounds(rows)[1] > 0
    assert bounds(paired, 1)[0] == bounds(paired, 1)[1] == 0


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("请保留断言")
    main()
