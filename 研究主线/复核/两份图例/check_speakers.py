"""两份相反提案。独立按原始续词读数和留存残差复核，全部地址从零起。"""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path
import argparse
import json
import math

import numpy as np

from check_input import answers

ROOT = Path(__file__).resolve().parent
MODELS = ("qwen", "dec", "bloom", "smol")
AB = ("00", "01", "10", "11")
IDS = [a + b for a, b in product(AB, repeat=2)]
ORD = (0, 1)
TOL = 1e-4


def load(p):
    return json.loads(p.read_bytes())


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def read(folder, model, cases, check_tokens):
    directory = folder / model
    import sys

    sys.path.insert(0, str(ROOT.parent))
    import four_readers

    sys.path.pop(0)
    r = four_readers.FOLDERS[model]
    if check_tokens:
        from tokenizers import Tokenizer

        orig = (
            Path.home() / ".cache/huggingface/hub"
            if model == "dec"
            else Path("D:/model/OpenO1")
        ) / r
        tok = Tokenizer.from_file(str(orig / "tokenizer.json"))
    scores = {}
    times, peaks, free, reads, nodes, count, total = [], [], [], [], [], [], []
    for ab in AB:
        batch = load(directory / f"{ab}.json")
        meta = batch["meta"]
        assert meta["revision"] == r and meta["weight_hash"] == four_readers.HASH[model]
        assert meta["program_hash"] == digest(ROOT / "run.py") and meta[
            "inputs_hash"
        ] == digest(ROOT / "inputs.json")
        assert meta["core_hash"] == digest(ROOT.parent / "four_readers.py")
        if check_tokens:
            assert meta["tokenizer_hash"] == digest(orig / "tokenizer.json")
            assert meta["config_hash"] == digest(orig / "config.json")
        assert meta["nodes"] == (742 if model == "bloom" else 714)
        assert len(batch["answers"]) == 88
        n = 0
        seen = set()
        targets = set()
        for obs in batch["answers"]:
            k, q = obs["row"], obs["col"]
            assert k.startswith(ab) and (k, q) not in scores
            text, cs, _ = cases[k, q]
            assert len(cs) == len(obs["logp"]) == len(obs["ids"])
            n += obs["length"]
            for idx, (c, path, logp) in enumerate(
                zip(cs, obs["ids"], obs["logp"], strict=True)
            ):
                assert (
                    len(path)
                    == len(logp)
                    == (2 if model == "bloom" and c == " reviewers" else 1)
                )
                assert all(math.isfinite(x) and x <= 0 for x in logp)
                if check_tokens:
                    full = tok.encode(text + c, add_special_tokens=False).ids
                    prefix = tok.encode(text, add_special_tokens=False).ids
                    assert obs["length"] == len(prefix) and full == prefix + path
                    for a in range(1, len(full)):
                        t = tuple(full[:a])
                        seen.add(t)
                        if a >= len(prefix):
                            targets.add(t)
            ls = list(map(math.fsum, obs["logp"]))
            assert math.fsum(map(math.exp, ls)) <= 1 + 1e-6
            assert ls[1] - ls[0] == obs["difference"]
            if len(ls) == 3:
                assert ls[2] - ls[0] == obs["difference3"]
            scores[k, q] = ls
        assert n == meta["input_positions"]
        if check_tokens:
            assert len(seen) == meta["nodes"] and len(targets) == meta["positions"]
        times.append(meta["seconds"])
        peaks.append(meta["peak_bytes"] / 2**20)
        free.append(meta["min_free_mib"])
        reads.append(meta["weight_bytes"])
        nodes.append(meta["nodes"])
        total.append(meta["input_positions"])
        count.append(meta["positions"])
    assert scores.keys() == cases.keys()
    assert min(free) >= 300 and max(peaks) <= 650
    stats = dict(
        seconds=sum(times),
        peak=max(peaks),
        free=min(free),
        bytes=sum(reads),
        nodes=sum(nodes),
        prompts=sum(total),
        targets=sum(count),
    )
    return scores, stats


def choice(ls):
    order = sorted(range(len(ls)), key=ls.__getitem__, reverse=True)
    return order[0] if ls[order[0]] - ls[order[1]] > TOL else -1


def analyze(cases, sc):
    res = {
        "proposal": 0,
        "proposal_both": 0,
        "source": [0, 0],
        "marks": [0, 0],
        "triple": [0, 0],
        "main": 0,
        "all": 0,
        "same": [0] * 3,
        "same_ok": [0] * 3,
        "two": [0, 0],
        "both_order": [0, 0],
    }
    other = Counter()
    raw = {}
    for k in IDS:
        rs = {q: choice(ls) for (code, q), ls in sc.items() if k == code}
        good = {q: r == cases[k, q][2] for q, r in rs.items()}

        def delta(q):
            values = sc[k, q]
            return values[1] - values[0]

        raw[k] = dict(
            choices=rs, correct=good, difference={q: delta(q) for q in rs}, switches={}
        )
        res["proposal"] += sum(good[q] for q in good if q.startswith("p"))
        res["proposal_both"] += all(good[q] for q in good if q.startswith("p"))
        res["all"] += all(good.values())
        res["main"] += all(
            good[q] for q in good if not q.startswith("p") and q[1] != "2"
        )
        other["ties"] += sum(r == -1 for r in rs.values())
        other["all_rejected"] += all(
            good[q] for q in good if not q.startswith("p") and q[1] == "2"
        )
        other["all_finals"] += all(good[q] for q in good if not q.startswith("p"))
        other["source_all"] += all(
            good[q] for q in good if q.endswith("s") and q[1] != "2"
        )
        other["marks_all"] += all(
            good[q] for q in good if q[0] != "p" and q[-1] != "s" and q[1] != "2"
        )
        for p in ORD:
            other["proposal_pairs"] += all(good[f"p{p}{j}"] for j in ORD)
        for f, e in product(ORD, range(3)):
            q = f"{f}{e}"
            t = int(e == 2)
            res["source"][t] += good[q + "s"]
            res["marks"][t] += good[q + "0"] + good[q + "1"]
            res["triple"][t] += all(good[q + j] for j in "s01")
            if e != 2:
                both = good[q + "0"] and good[q + "1"]
                prop = all(good[f"p{e}{j}"] for j in ORD)
                other["correct_pair"] += both
                other["both_upstream"] += prop and good[q + "s"]
                other["both_upstream_and_down"] += prop and good[q + "s"] and both
                other["official_pair_aligned"] += all(
                    rs[q + str(j)] == rs[f"p{e}{j}"] >= 0 for j in ORD
                )
                other["consistent_bijection"] += {rs[q + "0"], rs[q + "1"]} == {0, 1}
                other["group_third"] += sum(rs[q + str(j)] == 2 for j in ORD)
                other["source_third"] += rs[q + "s"] == 2
                d = (delta(q + "0") - delta(q + "1")) / 2
                other["forced_pair"] += (2 * cases[k, q + "0"][2] - 1) * d > TOL
                other["forced_pair_tie"] += abs(d) <= TOL
                other["both_fallback"] += all(rs[q + str(j)] == 2 for j in ORD)
        for j in "s01":
            t = int(j != "s")
            name = "group" if t else "source"
            sign = 2 * cases[k, "00" + j][2] - 1
            for e in range(3):
                x, y = (f"{f}{e}{j}" for f in ORD)
                res["same"][e] += rs[x] == rs[y]
                res["same_ok"][e] += good[x] and good[y]
                other[f"{name}_stable{e}"] += rs[x] == rs[y]
                other[f"{name}_stable_correct{e}"] += good[x] and good[y]
            both = True
            pair = True
            for u in ORD:
                a, b, c = f"{u}0{j}", f"{u}2{j}", f"{1 - u}1{j}"
                move1 = sign * (delta(a) - delta(b))
                move2 = sign * (delta(b) - delta(c))
                yes = min(move1, move2) > TOL
                raw[k]["switches"][str(u) + j] = [
                    move1,
                    move2,
                    yes,
                    good[a] and good[c],
                ]
                res["two"][t] += yes
                both &= yes
                pair &= good[a] and good[c]
                other[name + "_swap"] += good[a] and good[c]
                other[name + "_declared_change"] += rs[a] != rs[c]
                other[name + "_up"] += sign * (delta(a) - delta(c)) > TOL
                other[name + "_up_same_f"] += (
                    sign * (delta(a) - delta(f"{u}1{j}")) > TOL
                )
                other[name + "_same_f_swap"] += good[a] and good[f"{u}1{j}"]
                other[name + "_two_final"] += yes and good[a] and good[c]
                other[name + "_near"] += abs(delta(a) - delta(c)) <= TOL
            res["both_order"][t] += both
            other[name + "_both_swaps"] += pair
    return res, dict(other), raw


def norm(x):
    return float(np.linalg.norm(x))


def cos(x, y):
    bottom = norm(x) * norm(y)
    return float(x @ y) / bottom if bottom > 1e-12 else None


def rev(x, y):
    z = norm(x) ** 2 + norm(y) ** 2
    return (1 - 2 * float(x @ y) / z) / 2 if z > 2e-12 else None


def contrast(x):
    # x 有两个轴，依次为句序与采用方，最后才是向量。
    m, a, b, c = (
        x[0, 0] + x[0, 1],
        x[0, 0] - x[0, 1],
        x[1, 0] + x[1, 1],
        x[1, 0] - x[1, 1],
    )
    return [(m + b) / 4, (a + c) / 4, (m - b) / 4, (a - c) / 4]


def geo(folder, model):
    path = folder / model
    total = 32 if model == "smol" else 24
    dim = 960 if model == "smol" else 1024
    result, extra = {}, {}
    for layer in [0, 1, total // 2, total]:
        grid = []
        for ab in AB:
            m = np.load(path / f"{ab}_{layer}.npy", allow_pickle=False)
            assert (
                m.shape == (24, dim) and m.dtype == np.float32 and np.isfinite(m).all()
            )
            grid.append(m.astype(np.float64))
        tensor = np.stack(grid).reshape(2, 2, 2, 2, 2, 3, dim)
        if layer == 0:
            assert np.all(tensor == tensor[0, 0, 0, 0, 0, 0])
        h = tensor
        for _ in range(4):
            h = (h[0] - h[1]) / 2
        comp = contrast(h)
        eng = [norm(v) ** 2 for v in comp]
        assert np.isclose(sum(eng), np.sum(h[:, :2] ** 2) / 4, rtol=1e-11, atol=1e-15)
        result[str(layer)] = dict(
            rev=[rev(h[f, 0], h[f, 1]) for f in ORD],
            fixed=[rev(h[u, 0], h[1 - u, 1]) for u in ORD],
            energy=eng,
            rejected=[norm(h[f, 2]) for f in ORD],
        )
        extra[str(layer)] = dict(
            norms=[[norm(v) for v in row] for row in h],
            cos=[cos(h[0, e], h[1, e]) for e in range(3)],
            shares=[v / sum(eng) for v in eng] if sum(eng) > 1e-12 else None,
        )
    return result, extra


def compare(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys(), (list(a), list(b))
        for k in a:
            compare(a[k], b[k])
    elif isinstance(a, list):
        for x, y in zip(a, b, strict=True):
            compare(x, y)
    elif isinstance(a, float):
        assert math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-13), (a, b)
    else:
        assert a == b, (a, b)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--models", nargs="+", default=MODELS)
    parser.add_argument("--second", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--tokens", action="store_true")
    a = parser.parse_args()
    assert __debug__
    for f, h in load(ROOT / "首次固定.json").items():
        assert digest(ROOT / f) == h, f
    cases = answers(ROOT)
    outputs = {}
    for model in a.models:
        sc, times = read(a.root, model, cases, a.tokens)
        r, detail, raw = analyze(cases, sc)
        g, e = geo(a.root, model)
        print(model, r, times)
        print(detail)
        r["geo"] = g
        for layer, v in g.items():
            print(
                layer,
                "rev",
                v["rev"],
                "fixed",
                v["fixed"],
                "shares",
                e[layer]["shares"],
                "cos",
                e[layer]["cos"],
            )
        if a.second:
            compare(r, load(a.second)[model])
        outputs[model] = dict(
            aggregate=r, detail=detail, resources=times, geometry=e, raw=raw
        )
    if a.out:
        with a.out.open("x", encoding="utf-8") as f:
            json.dump(outputs, f, ensure_ascii=False, allow_nan=False, indent=2)
    if a.second:
        print("两份独立程序相符", len(outputs))


if __name__ == "__main__":
    main()
