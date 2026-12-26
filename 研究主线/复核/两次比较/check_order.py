"""Check the native positions, answer scores, probes and paired flips against the sealed texts."""

import argparse, json, itertools, re
from pathlib import Path
from collections import Counter, defaultdict
from runner import np, sha, HERE, base, folder, Tokenizer, Tree
from make import build, QUESTIONS

EPS = 1e-4
MODELS = ("dec", "qwen", "bloom", "smol")


def read(p):
    return json.loads(p.read_bytes())


def verify(name):
    for f, h in read(HERE / name)["files"].items():
        assert sha((HERE / name).parent / f) == h, f


def features():
    verify("执行前.json")
    verify("执行封存.json")
    rows = read(HERE / "inputs.json")
    assert build() == (HERE / "inputs.json").read_bytes()
    data = []
    labels = []
    word = []
    for i, r in enumerate(rows):
        s = r["body"]
        assert (
            r["id"] == f"{i // 4:03}{i % 4}"
            and len(r["prompts"]) == len(QUESTIONS) == 6
        )
        assert r["prompts"] == [
            s + "\n" + q + " Answer Yes or No.\nAnswer:" for q in QUESTIONS
        ]
        p = list(re.finditer(r"\b(less|more) than (?=(\S+))", s))
        assert len(p) == 2
        signs = [(1 if m[1] == "less" else -1) for m in p]
        dollar = [m[2].startswith("$") for m in p]
        assert sorted(dollar) == [False, True]
        by_role = {flag: v for flag, v in zip(dollar, signs)}
        a, b = signs
        o = 1 if dollar[0] else -1
        data.append(
            [int("August" in s), int("recycled" in s), int("exports" in s), a, o, b]
        )
        labels.append([a, b, o, by_role[False], by_role[True]])

        # A second parser finds the signed size bound and comparison month independently.
        def pol(q):
            return 1 if re.search(q, s)[1] == "less" else -1

        word.append(
            [
                pol(r"(less|more) than (?:January|the value)"),
                pol(r"(less|more) than \$"),
                1 if " by " not in s else -1,
            ]
        )
    assert data == [
        list(z)
        for z in itertools.product([0, 1], [0, 1], [0, 1], [1, -1], [1, -1], [1, -1])
    ]
    x = np.array(data)
    y = np.array(labels)
    assert word == y[:, [3, 4, 2]].tolist()
    for i in range(0, 64, 4):
        assert len({r["body"].split(" than ")[0] for r in rows[i : i + 4]}) == 1
    assert len(set(map(tuple, y))) == 8 and (y[:8].sum(axis=0) == 0).all()
    return rows, x, y


def load(k, rows):
    f = folder(k)
    root = HERE / "执行" / k
    t = Tokenizer.from_file(str(f / "tokenizer.json"))
    en = lambda s: t.encode(s, add_special_tokens=False).ids
    exp = dict(
        key=k,
        input=sha(HERE / "inputs.json"),
        script=sha(HERE / "runner.py"),
        core=sha(HERE.parent / "four_readers.py"),
        weight=base.HASH[k],
        revision=base.FOLDERS[k],
        tokenizer=sha(f / "tokenizer.json"),
        config=sha(f / "config.json"),
    )
    layers = [0, 1, 16, 32] if k == "smol" else [0, 1, 12, 24]
    vec = {str(l): [] for l in layers}
    res = []
    info = []
    neighbours = Counter()
    assert len(list(root.glob("*.npz"))) == len(list(root.glob("*.json"))) == 16
    for g in range(16):
        p = root / f"{g:03}"
        r = read(p.with_suffix(".json"))
        m = r["meta"]
        assert m["g"] == p.name and all(m[q] == v for q, v in exp.items())
        assert m["arrays"] == sha(p.with_suffix(".npz")) and m["layers"] == layers
        assert m["peak"] <= 550 * 2**20 and m["available"] >= 2100
        part = rows[g * 4 : g * 4 + 4]
        tree = Tree(t, part, k)
        assert m["obs"] == tree.observe and m["count"] == len(tree.ids)
        assert (
            m["positions"] == len(tree.targets)
            and m["output_ids"] == tree.ids[tree.observe].tolist()
        )
        assert m["output_pos"] == tree.pos[tree.observe].tolist() and m["raw"] == sum(
            a["length"] for a in r["answers"]
        )
        assert len(r["answers"]) == 24
        for j, item in enumerate(part):
            body = item["body"]
            ids = en(body)
            dec = lambda x: t.decode(x, skip_special_tokens=False)
            assert dec(ids) == body
            words = [a.end() for a in re.finditer(" than", body)]
            assert len(words) == 2
            first, second = (len(en(body[:i])) - 1 for i in words)
            post = t.decode([ids[first + 1]])
            neighbours[post] += 1
            poses = [first, first + 1, second, len(ids) - 1]
            assert m["output_pos"][j * 10 : j * 10 + 4] == poses
            assert m["output_ids"][j * 10 : j * 10 + 4] == [ids[n] for n in poses]
            assert ids[first] == ids[second]
            for u, q in enumerate(item["prompts"]):
                a = r["answers"][j * 6 + u]
                toks = en(q)
                assert (
                    dec(toks) == q
                    and a["row"] == item["id"]
                    and a["col"] == u
                    and len(toks) == a["length"]
                )
                assert (
                    m["output_ids"][j * 10 + 4 + u] == toks[-1]
                    and m["output_pos"][j * 10 + 4 + u] == len(toks) - 1
                )
                for w, tail, v in zip(
                    (" No", " Yes"), a["ids"], a["logp"], strict=True
                ):
                    assert (
                        en(q + w) == toks + tail
                        and 0 < len(tail) == len(v)
                        and all(np.isfinite(h) and h <= 0 for h in v)
                    )
                assert a["difference"] == sum(a["logp"][1]) - sum(a["logp"][0])
                res.append(a["difference"])
        with np.load(p.with_suffix(".npz"), allow_pickle=False) as pack:
            assert pack.files == list(vec)
            for l in vec:
                v = pack[l]
                assert v.dtype == np.float32 and np.isfinite(v).all()
                assert list(v.shape) == m["shape"] == [40, 960 if k == "smol" else 1024]
                v = v.reshape(4, 10, -1)
                assert (v[:, 0] == v[0, 0]).all() and (v[0::2, 1] == v[1::2, 1]).all()
                if l == "0":
                    assert (v[:, [0, 2]] == v[0, 0]).all()
                vec[l].append(v)
        info.append(
            {
                z: m[z]
                for z in (
                    "seconds",
                    "count",
                    "raw",
                    "weight_bytes",
                    "peak",
                    "available",
                    "positions",
                )
            }
        )
    ans = np.array(res).reshape(64, 3, 2)
    spans = {l: np.concatenate(p).astype(float) for l, p in vec.items()}
    tab = {"six": ans.reshape(64, 6), "three": ans[:, :, 0] - ans[:, :, 1]}
    for l, v in spans.items():
        for i, key in enumerate(["first", "next", "second", "end"]):
            tab[key + "." + l] = v[:, i]
        tab["delta." + l] = (v[:, 4::2] - v[:, 5::2]).reshape(64, -1)
        tab["body." + l] = v[:, :4].reshape(64, -1)
        tab["all." + l] = np.column_stack([tab["body." + l], tab["delta." + l]])
    return tab, info, dict(neighbours)


def sign(v):
    return (v > EPS).astype(int) - (v < -EPS).astype(int)


def paired(h, y):
    assert h.shape == y.shape == (64, 3)
    good = h == y
    ok = good.all(axis=1)
    two = good[:, :2].all(axis=1)
    ids = np.arange(64)

    def part(I):
        a = I[y[I, 2] == 1]
        b = a + 2
        assert (y[a, 2] == -y[b, 2]).all() and (y[a, :2] == y[b, 1::-1]).all()
        return dict(
            n=len(I),
            items=good[I].sum(axis=0).tolist(),
            unknown=(h[I] == 0).sum(axis=0).tolist(),
            two=int(two[I].sum()),
            all3=int(ok[I].sum()),
            pairs=len(a),
            two_end=int((two[a] & two[b]).sum()),
            all_end=int((ok[a] & ok[b]).sum()),
            role_end=int((good[a, 2] & good[b, 2]).sum()),
            role_missed=a[two[a] & two[b] & ~(ok[a] & ok[b])].tolist(),
        )

    eq = y[:, 0] == y[:, 1]
    test = ids >= 8
    out = {
        key: part(ids[where])
        for key, where in [
            ("train", ~test),
            ("test", test),
            ("all", ids >= 0),
            ("same", test & eq),
            ("mixed", test & ~eq),
            ("same64", eq),
            ("mixed64", ~eq),
            ("new_writing", ids >= 32),
            ("same_writing", test & (ids < 32)),
        ]
    }
    out.update(
        stable=np.flatnonzero(ok[8:].reshape(7, 8).all(axis=0)).tolist(),
        contexts=ok.reshape(8, 8).sum(axis=1).tolist(),
        hits=ids[ok].tolist(),
        answers=h.tolist(),
    )
    return out


def upper(x, y, dims):
    parts = defaultdict(list)
    for i in range(8, 64):
        parts[tuple(x[i, dims])].append(i)

    def bound(cols):
        return sum(
            max(Counter(tuple(y[i, j] for j in cols) for i in p).values())
            for p in parts.values()
        )

    # The two orders have identical observations. Count pairs with equal targets, grouped by the same observation.
    def pairs(cols):
        return sum(
            max(
                Counter(
                    tuple(y[i, j] for j in cols)
                    for i in p
                    if x[i, 4] == 1 and (y[i, cols] == y[i + 2, cols]).all()
                ).values(),
                default=0,
            )
            for p in parts.values()
        )

    return dict(
        items=[bound([i]) for i in range(3)],
        two=bound([0, 1]),
        all3=bound([0, 1, 2]),
        two_end=pairs([0, 1]),
        all_end=pairs([0, 1, 2]),
    )


def least(z, y):
    center = z[:8].mean(axis=0)
    t = z - center
    delta = np.stack(
        [z[:8][u == 1].mean(axis=0) - z[:8][u == -1].mean(axis=0) for u in y[:8].T]
    )
    norm = np.sum(delta**2, axis=1)
    mean = np.divide(t @ delta.T, norm, out=np.zeros((64, 5)), where=norm > 1.0e-12)
    u, s, vt = np.linalg.svd(t[:8], full_matrices=False)
    use = s > s[0] * 1e-4
    ls = t @ vt[use].T / s[use] @ (u[:, use].T @ y[:8])
    return int(use.sum()), {"mean": mean, "ls": ls}


def both(p, y):
    a, b, o, d, m = sign(p).T
    direct = np.array([d, m, o]).T
    # Unknown order can still give both fields when the two known modifiers agree.
    strict = np.array(
        [
            np.where(o == 1, b, np.where(o == -1, a, 0)),
            np.where(o == 1, a, np.where(o == -1, b, 0)),
            o,
        ]
    ).T
    split = strict.copy()
    same = (a == b) & (o == 0)
    split[same, :2] = a[same, None]
    raw = paired(direct, y[:, [3, 4, 2]])
    r = paired(split, y[:, [3, 4, 2]])
    assert np.array_equal(
        np.flatnonzero((np.stack([a, b, o], axis=1) == y[:, :3]).all(axis=1)), r["hits"]
    )
    old, new = (set(z["hits"]) - set(range(8)) for z in (raw, r))
    return dict(
        fields=(sign(p)[8:, :3] == y[8:, :3]).sum(axis=0).tolist(),
        direct=raw,
        split=r,
        strict_two=paired(strict, y[:, [3, 4, 2]])["test"]["two"],
        gain=sorted(new - old),
        loss=sorted(old - new),
    )


def main():
    rows, x, y = features()
    target = y[:, [3, 4, 2]]
    verify("投影前.json")
    verify("投影封存.json")
    other = read(HERE / "投影/predictions.json")
    assert set(other["models"]) == set(MODELS) and other["labels"] == y.tolist()
    [log] = list((HERE / "执行").glob("batch-*.json"))
    log = read(log)
    assert log["concurrency"] == 1 and not log["stopped"] and not log["waiting"]
    assert [v[0] for v in log["events"] if v[1] == "finish" and v[2] == 0] == list(
        MODELS
    )
    out = dict(
        grammar=paired(target, target),
        first_only=upper(x, target, [3]),
        two_only=upper(x, target, [3, 5]),
        models={},
        batch=log,
    )
    print("upper", out["first_only"], out["two_only"])
    for k in MODELS:
        tab, info, nn = load(k, rows)
        refs = other["models"][k]
        assert set(tab) == set(refs)
        adj = paired(sign(tab["three"]), target)
        pos = tab["six"].reshape(64, 3, 2)
        ok = sign(pos) == target[:, :, None] * np.array([1, -1])
        absolute = dict(
            n_correct=int(ok.sum()),
            all6=int(ok.all(axis=(1, 2)).sum()),
            n_test=int(ok[8:].sum()),
            all6_test=int(ok[8:].all(axis=(1, 2)).sum()),
            unknown=int((sign(pos) == 0).sum()),
        )
        dest = out["models"][k] = dict(
            absolute=absolute, paired=adj, resources=info, neighbours=nn, features={}
        )
        print(
            k,
            absolute,
            "paired",
            adj["test"],
            "same",
            adj["same"]["two_end"],
            adj["same"]["all_end"],
        )
        for name, z in tab.items():
            rank, pred = least(z, y)
            ref = refs[name]
            assert rank == ref["rank"], (k, name, rank, ref["rank"])
            v = dest["features"][name] = {"rank": rank}
            for method, h in pred.items():
                otherp = np.array(ref[method])
                np.testing.assert_allclose(otherp, h, atol=3e-7, rtol=3e-7)
                assert np.array_equal(sign(otherp), sign(h))
                v[method] = both(h, y)
                v[method]["maxerr"] = float(abs(otherp - h).max())
                if name.startswith("first."):
                    assert (
                        v[method]["split"]["test"]["all_end"]
                        == v[method]["direct"]["test"]["all_end"]
                        == 0
                    )
            if name in ["three", "six"] or name.split(".")[-1] in ["12", "16"]:
                print(
                    k,
                    name,
                    rank,
                    [
                        (
                            v[q]["fields"],
                            [v[q][a]["test"]["all3"] for a in ["direct", "split"]],
                            [v[q][a]["test"]["all_end"] for a in ["direct", "split"]],
                        )
                        for q in pred
                    ],
                )
    return out


if __name__ == "__main__":
    assert __debug__
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group()
    g.add_argument("--check", type=Path)
    g.add_argument("--out", type=Path)
    args = p.parse_args()
    output = main()
    if args.out:
        with args.out.open("x", encoding="utf8") as f:
            json.dump(output, f, ensure_ascii=False, allow_nan=False)
    if args.check:
        assert read(args.check) == output
