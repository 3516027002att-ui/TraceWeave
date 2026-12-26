"""给定已经保存的分数，穷尽每种二选一固定偏置能救回的整组。无训练或额外前向。"""

from collections import Counter
from itertools import product
import json
from pathlib import Path

from check_input import answers

HERE = Path(__file__).resolve().parent
EPS = 1e-4
B = "01"


def interval(row, qs, cases, k):
    low = max(row[q] for q in qs if cases[k, q][2] == 0)
    high = min(row[q] for q in qs if cases[k, q][2] == 1)
    return low + EPS, high - EPS


def maximum(pairs):
    # 开区间，严格比较。二分点取相邻边界中点。
    bounds = sorted({v for pair in pairs for v in pair})
    tests = [(x + y) / 2 for x, y in zip(bounds, bounds[1:])]
    return max((sum(x < t < y for x, y in pairs) for t in tests), default=0)


def run(rows, cases):
    out = Counter()
    per = {}
    intervals = {
        name: [] for name in ("source", "marks", "mark0", "mark1", "proposal", "pair")
    }
    for k, r in rows.items():
        D = r["difference"]
        keys = [f + e for f, e in product(B, repeat=2)]
        qs = {
            "source": [q + "s" for q in keys],
            "marks": [q + j for q in keys for j in B],
            "mark0": [q + "0" for q in keys],
            "mark1": [q + "1" for q in keys],
            "proposal": ["p" + i + j for i, j in product(B, repeat=2)],
        }
        bounds_by_type = {name: interval(D, v, cases, k) for name, v in qs.items()}
        d = {q + "0": (D[q + "0"] - D[q + "1"]) / 2 for q in keys}
        bounds_by_type["pair"] = interval(d, qs["mark0"], cases, k)
        for name, (lo, hi) in bounds_by_type.items():
            out["per_" + name] += lo < hi
            intervals[name].append((lo, hi))
        out["mark_individual"] += all(
            bounds_by_type["mark" + j][0] < bounds_by_type["mark" + j][1] for j in B
        )
        out["all_adopted"] += all(
            bounds_by_type[x][0] < bounds_by_type[x][1] for x in ["source", "marks"]
        )
        out["always_authors"] += sum(
            y == 0 for q, y in r["choices"].items() if q.endswith("s")
        )
        out["rejected_unknown"] += sum(
            y == 2
            for q, y in r["choices"].items()
            if q[0] != "p" and q[1] == "2" and q[-1] != "s"
        )
        sign = 2 * cases[k, "000"][2] - 1
        switches = {}
        for u in B:
            a = u + "0"
            c = str(1 - int(u)) + "1"
            diffs = [sign * (1 - 2 * int(j)) * (D[a + j] - D[c + j]) for j in B]
            switches[u] = diffs
            out["both_marks_move"] += min(diffs) > EPS
            out["both_marks_reverse"] += max(diffs) < -EPS
            out["pair_moves"] += sign * (d[a + "0"] - d[c + "0"]) > EPS
            out["pair_swaps"] += sign * d[a + "0"] > EPS and sign * d[c + "0"] < -EPS
            out["pair_tie"] += abs(d[a + "0"]) <= EPS or abs(d[c + "0"]) <= EPS
            out["pair_constant"] += d[a + "0"] * d[c + "0"] > 0
        out["both_marks_twice"] += min(min(t) for t in switches.values()) > EPS
        per[k] = dict(bounds=bounds_by_type, switched=switches)
    for name, pairs in intervals.items():
        out["shared_" + name] = maximum(pairs)
    return dict(out), per


if __name__ == "__main__":
    cases = answers(HERE)
    data = json.loads((HERE / "核查.json").read_bytes())
    for m, v in data.items():
        out, per = run(v["raw"], cases)
        print(m, out)
        print("0000", per["0000"]["bounds"]["marks"], per["0000"]["switched"])
        print(
            "可独立解救",
            {
                name: [
                    k
                    for k, row in per.items()
                    if row["bounds"][name][0] < row["bounds"][name][1]
                ]
                for name in ["marks", "mark0", "mark1", "pair"]
            },
        )
