"""只读四模型同题的封存读数。无需模型。python -B -X utf8 check_four_scores.py"""

from hashlib import sha256
from itertools import product, combinations
from pathlib import Path
import json
import math

ROOT = Path(__file__).resolve().parent
FOLDER = ROOT / "四模型同题"
FILES = {
    "qwen": "54cefa6fc80a7ccbbb7c854b3fa948f08ade65b1bcc5350478f8e26077a00ece",
    "dec": "839e956bad002b6672cc8dcc6d353ac32eba52b944c2bc652424c161ce36253f",
    "bloom": "14384395568bd083570a7dcc02ee84a591837b3f1c040e409b7c34aa68834fc0",
    "smol": "163dee91c9bb544017b051d58cf7b3c0a040fd2a9a86ad6caa78de732a04638a",
    "dsh": "0822653633a6e1d813c8294d446322e29bb2804b0dd8d9ba0507c2ea86afc2c5",
    "库内同格": "7311ffba73b7b80efa6853f97b4f57d323d313403314b7acc37934ce90d02999",
}
R = ("00", "01", "10", "11")
C = (*R, "source")
GOLD = ((0, 0, 1, 1, 0), (0, 1, 0, 1, 1), (0, 1, 0, 1, 1), (0, 0, 1, 1, 0))
EPS = 1e-4


def load(name):
    data = (FOLDER / f"{name}.json").read_bytes()
    assert sha256(data).hexdigest() == FILES[name]
    return json.loads(data)


def approx(x, y):
    return math.isclose(x, y, rel_tol=1e-8, abs_tol=1e-9)


def by_distance(data, against):
    assert set(data) == set(against)
    for layer, s in data.items():
        d = s["d2"]
        a, b, c = s["squared_effects"]
        same = [d[0][3], d[1][2]]
        diff = [d[0][1], d[0][2], d[1][3], d[2][3]]
        pairmeans = [4 * (b + c), 4 * (a + c), 4 * (a + b)]
        for i, j in product(range(4), repeat=2):
            g = s["gram"]
            assert approx(g[i][i] + g[j][j] - 2 * g[i][j], d[i][j])
        assert (sum(same) / 2 < min(pairmeans[:2])) == (c > max(a, b))
        assert all(approx(u, v) for u, v in zip(pairmeans, against[layer], strict=True))
        assert s["pre_interaction"] < 1e-9
        if layer == "0":
            assert a == b == c == 0
        else:
            assert c < min(a, b) and max(same) > min(diff)
            print(
                layer,
                "交互能量占比 %.6f%%" % (100 * c / (a + b + c)),
                "配对均方距离",
                *(f"{v:.6g}" for v in pairmeans),
            )


def signed(v):
    return int(v > EPS) - int(v < -EPS)


def audit_vote_changes(key, scores):
    """事后诊断，只重配已记录的选票。先按题意区分该采纳的票和另一票。"""
    changes = [[], []]
    flips = [0, 0]
    for i, row in enumerate(scores):
        source = GOLD[i][-1]
        table = {
            (int(col[source]), int(col[1 - source])): value
            for col, value in zip(R, row[:4], strict=True)
        }
        assert all(signed(v) != 0 for v in table.values())
        if key == "dec":
            assert all((signed(v) > 0) == (a == b == 1) for (a, b), v in table.items())
        for fixed in (0, 1):
            pairs = [
                (table[0, fixed], table[1, fixed]),
                (table[fixed, 0], table[fixed, 1]),
            ]
            for index, (lo, hi) in enumerate(pairs):
                assert signed(hi - lo) == 1
                changes[index].append(hi - lo)
                flips[index] += int(signed(hi) != signed(lo))
            # 同一背景下两种增量之差，两次都等于交换两票的同一个对比。
            assert approx(changes[0][-1] - changes[1][-1], table[1, 0] - table[0, 1])
    hits = sum(
        (signed(v) > 0) == bool(g)
        for row, gold in zip(scores, GOLD, strict=True)
        for v, g in zip(row[:4], gold[:4], strict=True)
    )
    assert hits == 8 + flips[0]  # 这里全部单改均严格升高，无并列或反向翻转。
    assert (
        flips == {"qwen": [5, 3], "dec": [4, 4], "bloom": [3, 5], "smol": [0, 0]}[key]
    )
    for role, values, count in zip(("采纳票", "另一票"), changes, flips, strict=True):
        print(
            "事后单改",
            role,
            "分数增加 %.6f 至 %.6f" % (min(values), max(values)),
            "选项翻转",
            count,
            "/",
            len(values),
        )


def analyze(key, d, dsh, hf):
    m = d["meta"]
    assert m["model"] == key
    assert sha256((ROOT / "four_readers.py").read_bytes()).hexdigest() == m["program"]
    assert (
        sha256((ROOT / "四模型同题-看输出前.md").read_bytes()).hexdigest() == m["plan"]
    )
    rows = {(a["row"], a["col"]): a for a in d["answers"]}
    assert len(d["answers"]) == len(rows) == 20 and set(rows) == set(product(R, C))
    s = []
    for r in R:
        arow = []
        for col in C:
            a = rows[r, col]
            lp = a["logp"]
            assert len(lp) == 2 and all(
                0 < len(v) == len(ids) for v, ids in zip(lp, a["ids"], strict=True)
            )
            assert all(math.isfinite(x) and x <= 0 for v in lp for x in v)
            val = math.fsum(lp[1]) - math.fsum(lp[0])
            assert approx(val, a["difference"])
            arow.append(val)
        s.append(arow)
    hits = [
        sum(signed(s[i][j]) == 2 * GOLD[i][j] - 1 for i in range(4)) for j in range(5)
    ]
    pairs = [(1, 0), (1, 3), (2, 0), (2, 3)]
    edge = [
        sum(signed(s[i][j] - s[k][j]) == 2 * GOLD[i][j] - 1 for i, k in pairs)
        for j in (1, 2, 4)
    ]
    sig = [(v[1] + v[2] - v[0] - v[3]) / 2 for v in zip(*s, strict=True)]
    contrast = [row[1] - row[2] for row in s]
    assert hits == dsh["hits"] and edge == dsh["edges"]
    assert all(approx(a, b) for a, b in zip(contrast, dsh["contrast"], strict=True))
    print(key, "命中", hits, "单改方向", edge, "列对比", *[round(x, 6) for x in sig])
    print("每行交换两组票", *[round(x, 6) for x in contrast])
    for row in s:
        print(" ".join(f"{x:+.6f}" for x in row))
    by_distance(d["geometry"], dsh["pairs"])
    anchor = rows["00", "10"]
    diffs = [
        abs(a - b)
        for x, y in zip(hf["logp"], anchor["logp"], strict=True)
        for a, b in zip(x, y, strict=True)
    ]
    assert approx(max(diffs), hf["max_logp_error"]) and max(diffs) < 1e-3
    assert hf["same_sign"] and signed(hf["difference"]) == signed(s[0][2])
    assert max(hf["norm_relative_errors"].values()) < 1e-3
    print(
        "库内最大单词元偏差",
        max(diffs),
        "主计算峰值 MiB",
        round(m["peak_working_set_bytes"] / 2**20, 2),
    )

    # 事后核查，固定前文内的判断间隔及统一门槛。
    def interval(ids):
        high = min(s[i][j] for i in ids for j in range(4) if GOLD[i][j])
        low = max(s[i][j] for i in ids for j in range(4) if not GOLD[i][j])
        return low, high

    windows = [interval([i]) for i in range(4)]
    gaps = [upper - lower for lower, upper in windows]
    direct = [signed(t) == 2 * g[4] - 1 for t, g in zip(contrast, GOLD, strict=True)]
    print("分行间隔", *[round(x, 6) for x in gaps], "共同门槛两端", interval(range(4)))
    assert sum(direct) == sum(v > EPS for v in gaps)
    for i in range(4):
        assert direct[i] == (gaps[i] > EPS)
    if key == "dec":
        assert all(direct) and all(s[i][j] < 0 for i in range(4) for j in (1, 2))
        assert interval(range(4))[0] > interval(range(4))[1]
        assert max(
            s[i][j] for i, j in product(range(4), (1, 2)) if not GOLD[i][j]
        ) > min(s[i][j] for i, j in product(range(4), (1, 2)) if GOLD[i][j])
        print("最小行间隔的一半", min(gaps) / 2)
    # 排序是否也能由只读末位或只读名单解释，给全部可分行的候选。
    lookup = {}
    for row in s:
        valid = []
        for i in (0, 1):
            if (
                min(row[j] for j in range(4) if C[j][i] == "1")
                > max(row[j] for j in range(4) if C[j][i] == "0") + EPS
            ):
                valid.append(i)
        lookup[R[len(lookup)]] = valid
    print("按四列排序可读候选", lookup)
    audit_vote_changes(key, s)
    return sum(direct)


def check_ordinal():
    # 两个候选、四种后文。只留一列不能处理未知门槛。
    # 直接比较允许的完整排序与双向分歧条件。这里只核题内的 15 个非空子集。
    from itertools import permutations

    for k in range(1, 5):
        for cols in combinations(R, k):

            def ok(order, z):
                label = [int(w[z]) for w in order]
                return label == sorted(label)

            ambiguous = any(ok(p, 0) and ok(p, 1) for p in permutations(cols))
            assert ambiguous == (not {"01", "10"} <= set(cols))


def main():
    if not __debug__:
        raise SystemExit("保留断言")
    ref = load("库内同格")
    other = load("dsh")
    checks = {
        k: analyze(k, load(k), other[k], ref["results"][k])
        for k in ("qwen", "dec", "bloom", "smol")
    }
    check_ordinal()
    print("事后交换方向", checks)
    assert checks == dict(qwen=3, dec=4, bloom=2, smol=2)


if __name__ == "__main__":
    main()
