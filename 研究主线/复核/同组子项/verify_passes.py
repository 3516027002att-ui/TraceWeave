"""Verify contiguous token spans, captured tensors and full-document costs independently of class scores."""

from make import HERE, json, Path, read, generate, verify, sha
from runner import Tokenizer, base, folder, np
import argparse

MODELS = ("dec", "qwen", "bloom", "smol")


def data():
    for f in ("执行前.json", "执行封存.json", "分类检验封存.json", "分类开发封存.json"):
        verify(HERE / f)
    g, docs = generate()
    assert g == read(HERE / "groups.json") and docs == read(HERE / "inputs.json")
    return g, docs


def load(k, g, docs):
    path = folder(k)
    tk = Tokenizer.from_file(str(path / "tokenizer.json"))
    root = HERE / "执行" / k
    assert len(list(root.glob("*.npz"))) == len(list(root.glob("*.json"))) == 45
    layers = [0, 1, 16, 32] if k == "smol" else [0, 1, 12, 24]
    expected = dict(
        key=k,
        revision=base.FOLDERS[k],
        weight=base.HASH[k],
        tokenizer=sha(path / "tokenizer.json"),
        config=sha(path / "config.json"),
        core=sha(HERE.parent / "four_readers.py"),
        input=sha(HERE / "inputs.json"),
        script=sha(HERE / "runner.py"),
        layers=layers,
    )
    stats = []
    refs = {}
    matrix = {}
    observed = {}
    extra = []
    lookup = {}
    dim = 960 if k == "smol" else 1024
    for ix, (m, v) in g["index"].items():
        p = root / ix
        rec = read(p.with_suffix(".json"))
        assert (
            all(rec[f] == s for f, s in expected.items())
            and rec["g"] == ix
            and sha(p.with_suffix(".npz")) == rec["arrays"]
        )
        assert rec["min_free"] >= 1750 and rec["peak"] <= 800
        raw = docs[ix]
        s = raw["text"]
        z = tk.encode(s, add_special_tokens=False)
        assert (
            tk.decode(z.ids, skip_special_tokens=False) == s
            and rec["count"] == len(z.ids) <= 3450
        )
        assert list(zip(*rec["refs"])) and [r[:3] for r in rec["refs"]] == raw["spans"]
        seen = sorted(
            set(j for _, _, _, index, h, _, _ in rec["refs"] for j in range(index, h))
        )
        assert seen == rec["obs"] and rec["ids"] == [z.ids[i] for i in seen]
        assert 0 < seen[0] and len(seen) == len(rec["lp"]) < 400
        lp = np.array(rec["lp"])
        assert np.isfinite(lp).all() and np.max(lp) <= 1.0e-6
        with np.load(p.with_suffix(".npz"), allow_pickle=False) as pack:
            assert pack.files == list(map(str, layers))
            vectors = {index: pack[str(index)] for index in layers}
            for index, arr in vectors.items():
                assert (
                    arr.dtype == np.float32
                    and arr.shape == (len(seen), dim)
                    and np.isfinite(arr).all()
                )
            for i, token in enumerate(rec["ids"]):
                if token in lookup:
                    assert np.array_equal(lookup[token], vectors[0][i])
                else:
                    lookup[token] = vectors[0][i].copy()
            for j, a, b, lo, hi, u, w in rec["refs"]:
                assert a == sum(len(q) + 1 for q in s.splitlines()[:j])
                inds = [r for r, (t0, t1) in enumerate(z.offsets) if t0 < b and a < t1]
                assert (
                    inds == list(range(lo, hi))
                    and z.offsets[lo][0] == u <= a
                    and z.offsets[hi - 1][1] == w >= b
                )
                assert tk.decode(z.ids[lo:hi], skip_special_tokens=False) == s[u:w]
                if (a, b) != (u, w):
                    extra.append([m, v, j, s[u:a], s[b:w]])
                where = [seen.index(i) for i in inds]
                key = (m, j)
                refs[m, v, j] = [lo, hi]
                observed[v, key] = -float(lp[where].mean())
                for index, arr in vectors.items():
                    matrix[index, v, key] = arr[where].astype(float).mean(axis=0)
        stats.append(
            dict(
                month=m,
                version=v,
                read=len(seen),
                **{
                    a: rec[a]
                    for a in ["count", "weight_bytes", "min_free", "peak", "seconds"]
                },
            )
        )
    byver = {}
    for v in "ABC":
        items = [e for e in stats if e["version"] == v]
        byver[v] = {
            a: sum(x[a] for x in items)
            for a in ["count", "read", "weight_bytes", "seconds"]
        }
    return obs_result(stats, byver, extra), layers, observed, matrix


def obs_result(stats, byver, extra):
    return dict(
        details=stats,
        total=byver,
        min_free=min(q["min_free"] for q in stats),
        peak=max(q["peak"] for q in stats),
        overhang=extra,
    )


def main():
    g, docs = data()
    [p] = list((HERE / "执行").glob("batch-*.json"))
    b = read(p)
    assert not b["stopped"] and not b["waiting"] and b["concurrency"] <= 2
    assert sorted(
        e[0] for e in b["events"] if e[1] == "finish" and e[2] == 0
    ) == sorted(MODELS)
    out = {"batch": b}
    for k in MODELS:
        row = out[k] = load(k, g, docs)[0]
        print(
            k,
            "overhang",
            len(row["overhang"]),
            "free",
            round(row["min_free"]),
            "peak",
            round(row["peak"]),
            "costs",
            row["total"],
        )
    return out


def cli(fn):
    assert __debug__
    p = argparse.ArgumentParser()
    h = p.add_mutually_exclusive_group()
    h.add_argument("--out", type=Path)
    h.add_argument("--check", type=Path)
    a = p.parse_args()
    out = fn()
    if a.out:
        with a.out.open("x", encoding="utf8") as f:
            json.dump(out, f, ensure_ascii=False, allow_nan=False)
    if a.check:
        assert read(a.check) == out


if __name__ == "__main__":
    cli(main)
