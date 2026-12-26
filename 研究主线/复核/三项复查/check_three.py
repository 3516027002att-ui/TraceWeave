"""按实际题面和每个原始输出位置重核三项复查。每次只打开一个模型的一批。"""

from pathlib import Path
import sys, argparse, json, re, hashlib
from itertools import permutations, product
from collections import Counter, defaultdict
import numpy as np
import build

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from four_readers import FOLDERS, HASH

NAMES = ("trend", "size", "stability")
RELS = ("named", "before", "after", "beside")
CUT = 1e-4
TINY = 1e-12


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def read(f):
    return json.loads(f.read_bytes())


def parse(row):
    pieces = re.findall(
        r"For (\w+) \([^()]+\), confidence is (high|low)\.", row["body"]
    )
    assert len(pieces) == 3
    order = tuple(n for n, v in pieces)
    assert set(order) == set(NAMES)
    bit = tuple(int(dict(pieces)[n] == "high") for n in NAMES)
    assert row["id"][2:] == "".join("1" if v == "high" else "0" for n, v in pieces)
    variants = []
    for p in row["prompts"]:
        body, q = p.split("\n")
        assert body == row["body"]
        text = q.split("): ")[1].split(". Give")[0]
        cycle = tuple(text.split(", "))
        assert len(cycle) == 3 and set(cycle) == set(NAMES)
        [match] = re.finditer(r"item (\w+) (\w+)\. Rating:$", q)
        rel, name = match.groups()
        assert name in NAMES and rel in RELS
        variants.append((cycle, rel, name))
    assert len(variants) == len(set(variants)) == 24
    return order, bit, variants


def role(cycle, name, rel):
    ring = cycle * 3
    at = ring.index(name) + 3
    if rel == "beside":
        return set(cycle) - {name}
    return {ring[at + dict(named=0, before=-1, after=1)[rel]]}


def idx(cycle, anchor, rel):
    [w] = role(cycle, anchor, rel)
    return NAMES.index(w)


def reference():
    for f, digest in read(HERE / "运行前.json")["files"].items():
        assert sha(HERE / f) == digest
    assert sha(HERE / "第二项登记.md") == read(HERE / "第二项摘要.json")["sha"]
    for f, b in build.make():
        assert b == (HERE / f).read_bytes()
    batches = defaultdict(list)
    seen = set()
    for r in read(HERE / "inputs.json"):
        group = r["id"][:2]
        order, bit, variants = parse(r)
        for cy, op, name in variants:
            point = (order, bit, cy, op, name)
            assert point not in seen
            seen.add(point)
        batches[group].append((r, order, bit, variants))
    assert len(batches) == 18 and len(seen) == 3456
    for batch in batches.values():
        assert len(batch) == 8 and len({d[1] for d in batch}) == 1
        assert len({d[2] for d in batch}) == 8
        assert all(d[3] == batch[0][3] for d in batch)
        assert len({c[0] for c, op, n in batch[0][3]}) == 1
    return batches


def token_read(k):
    from tokenizers import Tokenizer

    root = (
        Path.home() / ".cache/huggingface/hub"
        if k == "dec"
        else Path("D:/model/OpenO1")
    ) / FOLDERS[k]
    return root, Tokenizer.from_file(str(root / "tokenizer.json"))


def coding(tk, rows, meta, answers, k):
    def enc(s):
        return tk.encode(s, add_special_tokens=False).ids

    def diff(a, b):
        assert len(a) == len(b)
        return sum(u != v for u, v in zip(a, b, strict=True))

    totals = Counter()
    seq = {}
    prefixes = {}
    records = []
    paths = []
    for i, (r, order, b, task) in enumerate(rows):
        pmap = {}
        for j, s in enumerate([r["body"]] + r["prompts"]):
            x = enc(s)
            parent = -1
            for it in x:
                parent = prefixes.setdefault((parent, it), len(prefixes))
            paths.append(parent)
            slot = 25 * i + j
            assert meta["output_ids"][slot] == x[-1] and meta["output_pos"][
                slot
            ] + 1 == len(x)
            if j == 0:
                prefix = x
                continue
            if k == "bloom":
                assert (
                    x[: len(prefix)] == enc(r["body"] + "\n")
                    and x[: len(prefix) - 1] == prefix[:-1]
                )
            else:
                assert x[: len(prefix)] == prefix
            rec = answers[i * 24 + j - 1]
            assert rec["length"] == len(x)
            for ext, ids in zip([" low", " high"], rec["ids"], strict=True):
                assert enc(s + ext) == x + ids
                for step in ids[:-1]:
                    target = (parent, step)
                    prefixes.setdefault(target, len(prefixes))
            records.append(len(x))
            pmap[task[j - 1]] = x
        seq[b] = pmap
        for (cy, op, name), x in pmap.items():
            if op == "before":
                assert diff(x, pmap[cy, "after", name]) == 1
                totals["before_after_1"] += 1
            if cy[1] < cy[2]:
                alt = (cy[0], cy[2], cy[1])
                assert diff(x, pmap[alt, op, name]) == 2
                totals["cycle_2"] += 1
    assert (
        paths == meta["obs"]
        and len(prefixes) == meta["count"]
        and sum(records) == meta["raw"]
    )
    for b, v in seq.items():
        for j, bit in enumerate(b):
            if bit:
                continue
            other = seq[b[:j] + (1,) + b[j + 1 :]]
            for key, x in v.items():
                assert diff(x, other[key]) == 1
                totals["grade_1"] += 1
    return totals


def loadbatch(k, group, rows, where, tk):
    file = where / k / group
    data = read(file.with_suffix(".json"))
    m = data["meta"]
    ans = data["answers"]
    for label, val in dict(
        g=group,
        key=k,
        weight=HASH[k],
        revision=FOLDERS[k],
        core=sha(HERE.parent / "four_readers.py"),
        input=sha(HERE / "inputs.json"),
        arrays=sha(file.with_suffix(".npz")),
        script=sha(HERE / ("probe_bloom.py" if k == "bloom" else "probe.py")),
    ).items():
        assert m[label] == val, label
    assert (
        len(ans) == 192
        and 0 < m["count"] <= 1800
        and m["available"] >= 330
        and 0 < m["peak"] <= 550 * 2**20
    )
    assert m["layers"] == ([0, 1, 16, 32] if k == "smol" else [0, 1, 12, 24])
    assert len(m["obs"]) == len(set(m["obs"])) == m["shape"][0] == 200
    score = np.zeros((8, 25))
    for i, x in enumerate(ans):
        assert x["row"] == rows[i // 24][0]["id"] and x["col"] == i % 24
        for lp, ids in zip(x["logp"], x["ids"], strict=True):
            assert len(lp) == len(ids) > 0 and all(
                v <= 0 and np.isfinite(v) for v in lp
            )
        a, b = x["logp"]
        assert sum(b) - sum(a) == x["difference"]
        score[i // 24, i % 24 + 1] = x["difference"]
    checks = Counter()
    if tk:
        path, t = tk
        assert (
            sha(path / "tokenizer.json") == m["tokenizer"]
            and sha(path / "config.json") == m["config"]
        )
        checks = coding(t, rows, m, ans, k)
    with np.load(file.with_suffix(".npz"), allow_pickle=False) as z:
        assert [int(n) for n in z] == m["layers"]
        arrays = {}
        for n in z:
            t = z[n]
            assert (
                list(t.shape) == m["shape"]
                and t.dtype == np.float32
                and np.isfinite(t).all()
            )
            t = t.reshape(8, 25, -1)
            if n == "0":
                assert np.all(t[:, 1:] == t[0, 1]) and np.all(t[:, 0] == t[0, 0])
            arrays[n] = t
    arrays["answer"] = score[:, :, None]
    return arrays, m, checks


def effect(v, bits):
    # 改动点按名称找，不按生成器的位次读。
    vals = v.astype(float)
    lookup = dict(zip(bits, vals, strict=True))
    per = []
    for i in range(3):
        sources = [b for b in bits if not b[i]]
        edits = [b[:i] + (1,) + b[i + 1 :] for b in sources]
        d = np.array(
            [lookup[u] - lookup[w] for u, w in zip(sources, edits, strict=True)]
        )
        assert len(d) == 4
        per.append((d * d).sum(axis=-1).mean(axis=0))
    D = np.stack(per, axis=1)
    # 独立复算。每个符号对比在布尔立方的正交展开里按所在子集计入。
    signs = 2 * np.asarray(bits) - 1
    ref = np.zeros_like(D)
    for mask in product([0, 1], repeat=3):
        if not any(mask):
            continue
        sign = np.prod(signs[:, np.array(mask, dtype=bool)], axis=1)
        mag = np.einsum("b,bqd->qd", sign, vals) / 4
        ref += np.outer((mag * mag).sum(axis=1), mask)
    np.testing.assert_allclose(ref, D, rtol=1e-8, atol=1e-12)
    return D


def route(order, task, D):
    return {(order, *r): d for r, d in zip(task, D[1:], strict=True)}


def norm(d):
    return d / d.sum() if d.sum() > TINY else np.zeros(3)


def evaluate(rows):
    results = Counter()
    loop = Counter()
    changes = {}
    details = []
    outcomes = []
    for order in permutations(NAMES):
        full = Counter()
        count = 0
        for ring in permutations(NAMES):
            orient = 1 if idx(ring, "trend", "after") == 1 else -1
            logs = {}
            by_item = {}
            for rel in RELS:
                di = np.stack([rows[order, ring, rel, name] for name in NAMES])
                a = di[[0, 1, 2], [1, 2, 0]]
                b = di[[0, 1, 2], [2, 0, 1]]
                L = (
                    float(np.log(a).sum() - np.log(b).sum())
                    if min(a.min(), b.min()) > TINY
                    else None
                )
                logs[rel] = L
                oriented = 0 if L is None else L * orient
                loop[
                    rel
                    + "_"
                    + (
                        "after"
                        if oriented > CUT
                        else "before"
                        if oriented < -CUT
                        else "tie"
                    )
                ] += 1
            pass_L = all(
                logs[r] is not None and logs[r] * orient * s > CUT
                for r, s in [("before", -1), ("after", 1)]
            )
            loop["both"] += int(pass_L)
            count += int(pass_L)
            if logs["before"] is not None and logs["after"] is not None:
                changes[order, ring[0], orient] = logs["after"] - logs["before"]
            for a, name in enumerate(NAMES):
                before = idx(ring, name, "before")
                after = idx(ring, name, "after")
                prev = rows[order, ring, "before", name]
                nxt = rows[order, ring, "after", name]
                left = float(norm(prev)[before] - norm(prev)[after])
                right = float(norm(nxt)[after] - norm(nxt)[before])
                ok = left > CUT and right > CUT
                full[name] += int(ok)
                results["sides"] += int(ok)
                results["before_side"] += int(left > CUT)
                results["after_side"] += int(right > CUT)
                results["delta"] += int(left + right > CUT)
                details_here = {}
                for rel in RELS:
                    d = rows[order, ring, rel, name]
                    x = norm(d)
                    top = int(x.argmax())
                    chosen = top if x[top] - np.delete(x, top).max() > CUT else None
                    results[rel + "_named"] += int(chosen == a)
                    results[rel + "_before"] += int(chosen == before)
                    results[rel + "_after"] += int(chosen == after)
                    results[rel + "_tie"] += int(chosen is None)
                    details_here[rel] = dict(D=d.tolist(), at=chosen)
                results["strict_pair"] += int(
                    details_here["before"]["at"] == before
                    and details_here["after"]["at"] == after
                )
                by_item[name] = dict(left=left, right=right, details=details_here)
            details.append(
                dict(order=order, cycle=ring, orientation=orient, L=logs, rows=by_item)
            )
        results["groups"] += sum(full[name] == 6 for name in NAMES)
        loop["groups"] += int(count == 6)
        for anchor in NAMES:
            J = None
            if all((order, anchor, k) in changes for k in [-1, 1]):
                J = float((changes[order, anchor, 1] - changes[order, anchor, -1]) / 4)
            outcomes.append(dict(order=order, first=anchor, J=J))
            loop[
                "J_"
                + (
                    "pos"
                    if J is not None and J > CUT
                    else "neg"
                    if J is not None and J < -CUT
                    else "tie"
                )
            ] += 1
    assert len(rows) == 432 and len(details) == 36 and len(outcomes) == 18
    assert all(
        sum(results[rel + "_" + side] for side in (*RELS[:3], "tie")) == 108
        for rel in RELS
    )
    return dict(summary=results, loop=loop, pairs=outcomes, detail=details)


def direct(scores):
    table = {}
    for op in RELS:
        counts = Counter()
        for order in permutations(NAMES):
            for ring in permutations(NAMES):
                for a, anchor in enumerate(NAMES):
                    u = idx(ring, anchor, "before")
                    v = idx(ring, anchor, "after")
                    bybit = scores[order, ring, op, anchor]
                    assert len(bybit) == 8
                    good = 0
                    for b, val in bybit.items():
                        counts["high"] += int(val > CUT)
                        counts["low"] += int(val < -CUT)
                        counts["tie"] += int(abs(val) <= CUT)
                        if op == "beside":
                            continue
                        right = val * (2 * b[idx(ring, anchor, op)] - 1) > CUT
                        good += int(right)
                        counts["correct"] += int(right)
                        if b[u] != b[v]:
                            counts["unequal"] += int(right)
                        if op in ("before", "after") and b[u] == 1 and b[v] == 0:
                            alt = list(b)
                            alt[u], alt[v] = 0, 1
                            counts["move"] += int(
                                (val - bybit[tuple(alt)])
                                * (1 if op == "before" else -1)
                                > CUT
                            )
                    if op != "beside":
                        counts["all8"] += int(good == 8)
        assert counts["high"] + counts["low"] + counts["tie"] == 864
        table[op] = counts
    return table


def baseline(label):
    mapped = {}
    scores = defaultdict(dict)
    for order, ring, op, anchor in product(
        permutations(NAMES), permutations(NAMES), RELS, NAMES
    ):
        key = (order, ring, op, anchor)
        if label == "anchor":
            goal = {anchor}
        elif label == "body":
            goal = role(order, anchor, op)
        elif label == "one_side":
            goal = role(ring, anchor, "before") if op != "named" else {anchor}
        elif label == "damping":
            goal = {anchor}
        else:
            goal = role(ring, anchor, op)
        if label == "damping":
            d = np.ones(3)
            d[NAMES.index(anchor)] = 4 if op == "named" else 1.5
            mapped[key] = d
            continue
        mapped[key] = np.array([int(n in goal) for n in NAMES], float)
        for bit in product((0, 1), repeat=3):
            scores[key][bit] = (
                0.0 if len(goal) > 1 else 2 * bit[NAMES.index(next(iter(goal)))] - 1.0
            )
    vals = evaluate(mapped)
    return dict(summary=vals["summary"], direct=direct(scores) if scores else {})


def check(k, batches, folder, do_tokens):
    tk = token_read(k) if do_tokens else None
    state = defaultdict(dict)
    totals = Counter()
    scores = defaultdict(dict)
    use = []
    for g, rows in batches.items():
        arrays, m, checkers = loadbatch(k, g, rows, folder, tk)
        totals.update(checkers)
        use.append(
            {
                a: m[a]
                for a in (
                    "seconds",
                    "peak",
                    "available",
                    "count",
                    "raw",
                    "weight_bytes",
                )
            }
        )
        order = rows[0][1]
        tasks = rows[0][3]
        for layer, X in arrays.items():
            D = effect(X, [r[2] for r in rows])
            state[layer].update(route(order, tasks, D))
            assert np.max(D[1:]) == 0 if layer == "0" else True
        for i, row in enumerate(rows):
            for j, s in enumerate(tasks):
                scores[(order, *s)][row[2]] = float(arrays["answer"][i, j + 1, 0])
        del arrays
    res = {name: evaluate(data) for name, data in state.items()}
    scores = direct(scores)
    summary = dict(
        peak=max(x["peak"] for x in use),
        free=min(x["available"] for x in use),
        **{
            key: sum(x[key] for x in use)
            for key in ("seconds", "count", "raw", "weight_bytes")
        },
    )
    if do_tokens:
        assert totals == dict(grade_1=5184, cycle_2=1728, before_after_1=864)
    print(
        k,
        "direct",
        [(n, x.get("correct"), x["high"]) for n, x in scores.items()],
        summary,
    )
    for layer, v in res.items():
        s = v["summary"]
        print(
            layer,
            *(
                s[z]
                for z in [
                    "groups",
                    "sides",
                    "named_named",
                    "before_before",
                    "after_after",
                    "strict_pair",
                    "delta",
                ]
            ),
            v["loop"]["both"],
            v["loop"]["J_pos"],
        )
    return dict(layers=res, direct=scores, resources=summary, tokens=totals)


if __name__ == "__main__":
    assert __debug__
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=[*FOLDERS, "all"], default="all")
    p.add_argument("--dir", type=Path, default=HERE / "配对")
    p.add_argument("--tokens", action="store_true")
    p.add_argument("--out", type=Path)
    p.add_argument("--check", type=Path)
    args = p.parse_args()
    batches = reference()
    base = {k: baseline(k) for k in ("text", "anchor", "body", "one_side", "damping")}
    assert base["text"]["summary"]["groups"] == 18 and all(
        base["text"]["direct"][r]["all8"] == 108 for r in RELS[:3]
    )
    assert all(base[name]["summary"]["groups"] == 0 for name in base if name != "text")
    assert base["anchor"]["direct"]["before"]["correct"] == 432
    out = dict(
        controls=base,
        models={
            k: check(k, batches, args.dir, args.tokens)
            for k in ["dec", "qwen", "bloom", "smol"]
            if args.model in (k, "all")
        },
    )
    obj = json.loads(json.dumps(out, allow_nan=False))
    if args.out:
        with args.out.open("x", encoding="utf8", newline="\n") as f:
            json.dump(obj, f, ensure_ascii=False, separators=(",", ":"))
    if args.check:
        assert obj == read(args.check)
