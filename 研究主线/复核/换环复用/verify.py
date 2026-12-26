"""从题面提取特征和指令，用距离差重算留一正文序的各项投影。"""

from pathlib import Path
import os, sys, json, argparse
from itertools import product, permutations
from collections import Counter, defaultdict

os.environ.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
import numpy as np

HERE = Path(__file__).resolve().parent
TRI = HERE.parent / "三项复查"
sys.path.insert(0, str(TRI))
import check_three as t
from check_three import NAMES, RELS

CUT = 1e-4
BINARY = tuple(product((-1, 1), repeat=3))


def measure(r):
    summary = Counter()
    details = []
    by = defaultdict(list)
    for order in permutations(NAMES):
        for anchor in NAMES:
            a = NAMES.index(anchor)
            for ring in permutations(NAMES):
                for b in product((0, 1), repeat=3):
                    key = (order, ring, "named", anchor)
                    s = r[key][b]
                    summary["named"] += int(s * (2 * b[a] - 1) > CUT)
                    if b[a]:
                        alt = list(b)
                        alt[a] = 0
                        summary["named_up"] += int(s - r[key][tuple(alt)] > CUT)
            for start in NAMES:
                for bit in range(2):
                    x = []
                    ctrl = []
                    for h, orient, q in BINARY:
                        bits = [0] * 3
                        bits[a] = bit
                        bits[(a + 1) % 3] = int(h == 1)
                        bits[(a - 1) % 3] = int(h == -1)
                        cycle = tuple(
                            NAMES[(NAMES.index(start) + orient * i) % 3]
                            for i in range(3)
                        )
                        op = "after" if q > 0 else "before"
                        chk = "beside" if q > 0 else "named"
                        got = bits[t.idx(cycle, anchor, op)]
                        assert 2 * got - 1 == h * orient * q
                        x.append(r[order, cycle, op, anchor][tuple(bits)])
                        ctrl.append(r[order, cycle, chk, anchor][tuple(bits)])
                    labels = [h * c * q for h, c, q in BINARY]
                    vals = []
                    for name, u in zip(["K", "K0"], [x, ctrl], strict=True):
                        v = sum(y * z for y, z in zip(labels, u, strict=True)) / 8
                        summary[
                            name
                            + ("_pos" if v > CUT else "_neg" if v < -CUT else "_tie")
                        ] += 1
                        vals.append(v)
                    summary["above_control"] += int(abs(vals[0]) > abs(vals[1]) + CUT)
                    summary["positive_above_control"] += int(
                        vals[0] > abs(vals[1]) + CUT
                    )
                    pairs = {}
                    for name, j in zip(
                        ["neighbor", "ring", "instruction"], [4, 2, 1], strict=True
                    ):
                        margins = []
                        for i, y in enumerate(labels):
                            if y == 1:
                                assert labels[i ^ j] == -1
                                margins.append(x[i] - x[i ^ j])
                        assert np.allclose(
                            sum(margins) / 8, vals[0], rtol=1e-10, atol=1e-10
                        )
                        pairs[name] = margins
                        summary[name + "_up"] += sum(m > CUT for m in margins)
                        summary[name + "_all"] += int(min(margins) > CUT)
                    passed = min(pairs["ring"]) > CUT
                    by[order, anchor, bit].append(passed)
                    summary["cube"] += int(all(min(z) > CUT for z in pairs.values()))
                    summary["eight"] += int(all(y * z > CUT for y, z in zip(labels, x)))
                    summary["correct"] += sum(y * z > CUT for y, z in zip(labels, x))
                    details.append(
                        dict(
                            order=order,
                            first=start,
                            anchor=anchor,
                            bit=bit,
                            K=vals[0],
                            K0=vals[1],
                            x=x,
                            control=ctrl,
                            margins=pairs,
                        )
                    )
    assert (
        len(details) == 108 and len(by) == 36 and all(len(x) == 3 for x in by.values())
    )
    summary["triple"] = sum(all(x) for x in by.values())
    return dict(summary=summary, details=details)


def test_baseline():
    for label in ("text", "body"):
        scores = {}
        for order, ring, op, anchor in product(
            permutations(NAMES), permutations(NAMES), RELS, NAMES
        ):
            k = (order, ring, op, anchor)
            ix = (
                t.idx(ring if label == "text" else order, anchor, op)
                if op != "beside"
                else None
            )
            scores[k] = {
                b: 2 * b[ix] - 1 if ix is not None else 0
                for b in product((0, 1), repeat=3)
            }
        s = measure(scores)["summary"]
        assert (
            s["ring_all"] == s["cube"] == s["eight"] == (108 if label == "text" else 0)
        )
        assert s["triple"] == (36 if label == "text" else 0)
        assert s["correct"] == (864 if label == "text" else 432)


def verify(k, batches):
    data = t.read(HERE / "执行" / (k + ".json"))
    layers = list(data["scale"])
    obs = defaultdict(lambda: defaultdict(dict))
    assert set(data["by_group"]) == set(batches)
    for g, rows in batches.items():
        raw, meta, _ = t.loadbatch(k, g, rows, TRI / "配对", None)
        assert set(raw) == set(layers) | {"answer"}
        answer = raw.pop("answer")[:, 1:, 0]
        assert set(data["by_group"][g]) == set(layers) | {"score"}
        assert np.array_equal(answer, data["by_group"][g]["score"])
        assert np.array_equal(
            answer,
            np.array(
                [
                    [
                        sum(z["logp"][1]) - sum(z["logp"][0])
                        for z in t.read(TRI / "配对" / k / (g + ".json"))["answers"]
                    ]
                ]
            ).reshape(8, 24),
        )
        for i, (_, o, b, tasks) in enumerate(rows):
            for j, (cy, op, n) in enumerate(tasks):
                for layer in [*layers, "score"]:
                    obs[layer][o, cy, op, n][b] = data["by_group"][g][layer][i][j]
    for layer in layers:

        def features(g):
            with np.load(TRI / "配对" / k / (g + ".npz"), allow_pickle=False) as z:
                return z[layer].reshape(8, 25, -1)[:, 1:, :].astype(float)

        moments = defaultdict(lambda: [0, 0, 0])
        for g, rows in batches.items():
            h = features(g)
            for i, (_, o, b, tasks) in enumerate(rows):
                for j, (_, op, n) in enumerate(tasks):
                    if op == "named":
                        bucket = moments[o]
                        bucket[0] = bucket[0] + h[i, j]
                        bucket[1] = bucket[1] + (2 * b[NAMES.index(n)] - 1) * h[i, j]
                        bucket[2] += 1
        assert len(moments) == 6 and all(z[2] == 144 for z in moments.values())
        for g, rows in batches.items():
            o = rows[0][1]
            rest = [m for n, m in moments.items() if n != o]
            mean = sum(m[0] for m in rest) / 720
            delta = sum(m[1] for m in rest) / 360
            norm = float(delta @ delta)
            assert np.isclose(
                norm, data["scale"][layer][int(g[0])], rtol=1e-9, atol=1e-12
            )
            x = features(g) - mean
            # 两质心的距离平方差除以二倍中心距平方。
            y = (
                (((x + delta / 2) ** 2).sum(-1) - ((x - delta / 2) ** 2).sum(-1))
                / (2 * norm)
                if norm > 1e-12
                else np.zeros((8, 24))
            )
            np.testing.assert_allclose(
                y, data["by_group"][g][layer], rtol=1e-8, atol=1e-8
            )
    out = {}
    for layer, values in obs.items():
        assert len(values) == 432 and all(len(d) == 8 for d in values.values())
        result = measure(values)
        if layer == "0":
            assert result["summary"]["K_tie"] == 108
        s = result["summary"]
        print(
            k,
            layer,
            *[
                s[h]
                for h in [
                    "named",
                    "named_up",
                    "correct",
                    "K_pos",
                    "K_neg",
                    "K0_pos",
                    "K0_neg",
                    "positive_above_control",
                    "ring_up",
                    "ring_all",
                    "triple",
                    "cube",
                    "eight",
                ]
            ],
        )
        out[layer] = result
    return out


if __name__ == "__main__":
    assert __debug__
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path)
    p.add_argument("--check", type=Path)
    a = p.parse_args()
    for name in ["投影前", "投影封存"]:
        for f, h in t.read(HERE / (name + ".json"))["files"].items():
            assert t.sha(HERE / f) == h
    test_baseline()
    b = t.reference()
    obj = json.loads(
        json.dumps(
            {k: verify(k, b) for k in ("dec", "qwen", "bloom", "smol")}, allow_nan=False
        )
    )
    if a.out:
        with a.out.open("x", encoding="utf8", newline="\n") as f:
            json.dump(obj, f, ensure_ascii=False, separators=(",", ":"))
    if a.check:
        assert obj == t.read(a.check)
