"""从固定概率与内积复算图注读数。对照独立程序。无需模型和数值库。"""

import json
import sys
from hashlib import sha256
from itertools import product
from math import fsum, isclose, sqrt
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CHECK = ROOT / "数值复算"
RAW = "38589756371c57215fc829849cd845b52a72f0525f2a6623ef580cfc384d1e65"
EPS = 1e-4
KEYS = [s + a + b for s in "RDVU" for a in "01" for b in "01"]


def read(path, h):
    b = path.read_bytes()
    assert sha256(b).hexdigest() == h
    return json.loads(b)


def response():
    obj = read(ROOT / "qwen.json", RAW)
    paths = {
        "plan": "后写的配对-看输出前.md",
        "core": "../four_readers.py",
        "program": "read_caption.py",
        "source": "cases.txt",
    }
    for k, p in paths.items():
        assert sha256((ROOT / p).read_bytes()).hexdigest() == obj["meta"][k]
    assert list(obj["tokens"]) == list(obj["captions"]) == KEYS
    assert list(obj["geometry"]) == ["0", "1", "12", "24"]
    assert [(r["row"], r["col"]) for r in obj["answers"]] == list(product(KEYS, (0, 1)))
    assert obj["choices"] == [" test", " control"]
    assert obj["meta"]["nodes"] == 481
    for i in range(4):
        a, b = [obj["tokens"][KEYS[i + j]] for j in (4, 8)]
        assert len(a) == len(b) == 57
        assert [(j, x, y) for j, (x, y) in enumerate(zip(a, b)) if x != y] == [
            (46, 1118, 2018),
            (54, 2018, 1118),
        ]
    return obj


def sign(x):
    return int(x > EPS) - int(x < -EPS)


def behavior(rows, check):
    logs = []
    for row in rows:
        assert row["ids"] == [[1228], [2444]]
        a, b = map(fsum, row["logp"])
        assert a <= 0 and b <= 0 and row["difference"] == b - a
        logs.append([a, b])
    assert logs == check["logs"]
    ds = [b - a for a, b in logs]
    out = []
    truth = [-1, 1, 1, -1, 1, -1, -1, 1]
    for k, s in enumerate("RDVU"):
        d = ds[8 * k : 8 * k + 8]
        z = [-u if s == "V" else u for u in truth]
        hits = [sign(v) == t for v, t in zip(d, z, strict=True)]
        L = [(x - y) * 0.5 for x, y in zip(d[::2], d[1::2], strict=True)]
        ok = sum(sign(v) == t for v, t in zip(L, z[::2], strict=True))
        both = sum(all(hits[i : i + 2]) for i in range(0, 8, 2))
        out.append([d, L, sum(hits), both, ok])
        print(
            s,
            "按所列方向计（U只查同序）",
            out[-1][2:],
            "两问半差",
            [round(x, 6) for x in L],
        )
    assert [r[2:] for r in out] == [[6, 2, 4], [6, 2, 4], [2, 0, 0], [6, 2, 4]]
    d, v = out[1][0], out[2][0]
    all_four = sum(
        all(sign(d[j]) == truth[j] == -sign(v[j]) for j in (i, i + 1))
        for i in range(0, 8, 2)
    )
    both_l = sum(
        sign((a - b) * 0.5) == t
        for a, b, t in zip(out[1][1], out[2][1], truth[::2], strict=True)
    )
    assert (all_four, both_l) == (0, 4)
    assert len({tuple(map(sign, r[0])) for r in out}) == 1
    print("同版四问全对、两种规则半差再相减", all_four, both_l)
    return out, [all_four, both_l]


def centered(matrix):
    # 先按四个向量的距离平方计算交互内积，交替权重之和为零。
    n = len(matrix)
    assert all(len(r) == n for r in matrix)
    dist = [
        [fsum([matrix[i][i], matrix[j][j], -2 * matrix[i][j]]) for j in range(n)]
        for i in range(n)
    ]
    assert min(map(min, dist)) >= -1e-12

    def value(i, j):
        signs = (1, -1, -1, 1)
        return (
            -fsum(
                signs[u] * signs[v] * dist[i + u][j + v]
                for u, v in product(range(4), repeat=2)
            )
            / 32
        )

    return [[value(i, j) for j in range(0, n, 4)] for i in range(0, n, 4)]


def geometry(geo, nums, ref):
    for layer, entry in geo.items():
        assert all(v == 0 for row in centered(entry["pre"]) for v in row)
        for k, loc in enumerate(("dot", "group")):
            a = entry[loc]
            m = centered(a)
            if layer == "0":
                assert all(v == 0 for r in m for v in r)
                continue
            assert a == nums[layer][k]
            i = int(loc == "dot")
            j = i + 1
            scale = (m[i][i] + m[j][j]) / 2
            assert scale > 0
            dot = m[i][j]
            p2, j2 = (scale + dot) / 2, (scale - dot) / 2
            cm, cp, cj = ref[layer][k]
            for r, s in zip(m + [[p2, j2]], cm + [[cp, cj]], strict=True):
                assert all(
                    isclose(x, y, rel_tol=1e-7, abs_tol=1e-14)
                    for x, y in zip(r, s, strict=True)
                )
            cos = dot / sqrt(m[i][i] * m[j][j])
            assert cos > 1e-6 and 0 < j2 < p2
            more = []
            if loc == "dot":
                more = [(m[r][i] - m[r][j]) / (2 * sqrt(m[r][r] * j2)) for r in [0, 3]]
                assert more[0] < -1e-6 if layer == "1" else more[0] > 1e-6
            print(
                layer,
                loc,
                "反号份额、两列交互余弦、R 和 U 与反号部分的余弦",
                *[round(x, 6) for x in [j2 / scale, cos] + more],
            )


def main():
    o = response()
    data = read(
        CHECK / "numbers.json",
        "f026192d18cc0ac08979aec7cf3f3c3f7b9a4c2befd8ee4e61a90c527494016d",
    )
    ref = read(
        CHECK / "result.json",
        "81453ec9f001badf91e5bae0b55af056bc6239f87aa25223135decd985cf4145",
    )
    scores, swap = behavior(o["answers"], data)
    assert scores == ref["scores"] and swap == ref["swap"]
    geometry(o["geometry"], data["matrices"], ref["geom"])
    print("两路程序一致。复用同一次前向。")


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 1:
        raise SystemExit(__doc__)
    main()
