"""Freeze feature matrices for a controlled re-projection without sharing the semantic labels of columns."""

from check_order import features, load, np, MODELS, argparse, sha, Path
import hashlib, json


def arrays():
    rows, x, y = features()
    yield "labels", y
    a, b, o = y[:, :3].T
    yield (
        "text.main",
        np.column_stack([v == s for v in [a, b, o] for s in [1, -1]]).astype(float),
    )
    yield "text.pair", np.column_stack([a, b, o, a * b, a * o, b * o]).astype(float)
    for model in MODELS:
        z, _, _ = load(model, rows)
        for key, t in z.items():
            yield model + "." + key, t


def digest(t):
    a = np.ascontiguousarray(t)
    return [list(a.shape), str(a.dtype), hashlib.sha256(a).hexdigest()]


if __name__ == "__main__":
    assert __debug__
    args = argparse.ArgumentParser()
    args.add_argument("--out", type=Path)
    args.add_argument("--record", type=Path)
    args.add_argument("--check", type=Path)
    a = args.parse_args()
    if a.out:
        with a.out.open("xb") as f:
            np.savez(f, **dict(arrays()))
        with np.load(a.out, allow_pickle=False) as d:
            rec = {k: digest(d[k]) for k in d.files}
        print(len(rec), a.out.stat().st_size, sha(a.out))
    else:
        rec = {k: digest(x) for k, x in arrays()}
    if a.record:
        with a.record.open("x", encoding="utf8") as f:
            json.dump(rec, f, indent=1)
    if a.check:
        assert rec == json.loads(a.check.read_bytes())
