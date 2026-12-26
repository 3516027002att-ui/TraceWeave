"""Decompose signed response into matching sensitivity and offset, without refitting on the paired test."""

from check_controls import (
    HERE,
    np,
    sign,
    features,
    digest,
    read,
    verify,
    itertools,
    EPS,
    json,
    argparse,
    Path,
    arrays,
    dual,
)


def pairs(y, col):
    keep = [i for i in range(3) if i != col]
    group = []
    for i in np.flatnonzero(y[:8, col] == 1):
        [j] = np.flatnonzero(
            (y[:8, col] == -1) & (y[:8, keep] == y[i, keep]).all(axis=1)
        )
        group.append([i, j])
    return np.array(group)


def recompute(z, y):
    results = []
    for col in range(3):
        matched = pairs(y, col)
        groups = []
        for k, pair in enumerate(matched):
            selection = np.arange(64).reshape(8, 8)[1:, pair]
            folds = []
            for ids in (np.delete(matched, k, axis=0), matched):
                t = ids.flatten()
                x = z[ids[:, 0]] - z[ids[:, 1]]
                g = x.mean(axis=0)
                centered = z[selection] - z[t].mean(axis=0)
                sq = g @ g
                std = centered @ g / sq if sq > 1e-12 else np.zeros((7, 2))
                ls = dual(z, t, y[:, [col]], selection)[..., 0]
                norms = np.sqrt(np.einsum("ij,ij->i", x, x))[:, None]
                w = np.divide(x, norms, out=np.zeros_like(x), where=norms > 1e-12).mean(
                    axis=0
                )
                scale = g @ w / 2
                alt = centered @ w / scale if scale > 1e-12 else np.zeros((7, 2))
                folds.append([std, ls, alt])
            groups.append(folds)
        results.append(groups)
    return np.asarray(results)


def report(raw):
    pos, neg = raw[..., 0], raw[..., 1]
    good = (pos > EPS) & (neg < -EPS)
    r = (pos - neg) / 2
    u = (pos + neg) / 2
    assert np.array_equal(good, r > abs(u) + EPS)

    def tally(q):
        return q.sum(axis=(1, -1)).tolist()

    return dict(
        both=tally(good),
        r_positive=tally(r > EPS),
        offset=tally((r > EPS) & ~good),
        reverse=tally(r < -EPS),
        tiny=tally(abs(r) <= EPS),
        half=r.tolist(),
        bias=u.tolist(),
    )


def readout(k, layer, control, y):
    start = np.asarray(control[k + ".first." + layer]["two"])
    late = np.asarray(control[k + ".second." + layer]["two"])
    idx = np.array(list(itertools.combinations(range(8), 2)))
    true = y[8:].reshape(7, 8, 5)[:, idx].transpose(1, 0, 2, 3)
    cols = np.concatenate([start[..., :1], late[..., 1:3]], axis=-1)
    hits = sign(cols) == true[..., :3]
    a, b, o = np.moveaxis(sign(cols), -1, 0)
    d = np.where(o == 1, b, a)
    m = np.where(o == 1, a, b)
    assert np.array_equal(
        hits.all(axis=-1),
        ((d == true[..., 3]) & (m == true[..., 4]) & (o == true[..., 2])),
    )
    accepted = hits.all(axis=(2, 3))
    out = {}
    for name, h in [("all", idx)] + [
        (label, pairs(y, col)) for col, label in enumerate("abo")
    ]:
        which = np.array(
            [j for j, p in enumerate(idx) if any(set(p) == set(q) for q in h)]
        )
        assert len(which) == len(h)
        out[name] = dict(
            total=int(accepted[which].size),
            both=int(accepted[which].sum()),
            per=hits[which].all(axis=2).sum(axis=(0, 1)).tolist(),
            fail=np.argwhere(~accepted[which]).tolist(),
        )
    return out


def main():
    for n in ["配对偏移前.json", "偏移封存.json", "分组封存.json"]:
        verify(n)
    rows, x, y = features()
    controls = read(HERE / "分组/controls.json")
    ext = read(HERE / "偏移/margins.json")
    assert set(controls) == set(ext)
    rec = read(HERE / "分组矩阵.json")
    out = {"metrics": {}, "multi": {}}
    for name, z in arrays():
        assert rec[name] == digest(z)
        if name == "labels":
            continue
        own = recompute(z, y)
        their = np.asarray(ext[name])
        assert own.shape == their.shape == (3, 4, 2, 3, 7, 2)
        np.testing.assert_allclose(own, their, rtol=1e-6, atol=3e-7)
        assert np.array_equal(sign(their), sign(own))
        a = report(own)
        b = report(their)
        for key in ("both", "r_positive", "offset", "reverse", "tiny"):
            assert a[key] == b[key]
        a["maxerr"] = float(abs(their - own).max())
        out["metrics"][name] = a
        if name.split(".", 1)[1] in ("second.12", "second.16", "first.12", "first.16"):
            print(
                name,
                "a hold,both/r+,full",
                a["both"][0][0],
                a["r_positive"][0][0],
                a["both"][0][1],
                "b,o",
                a["both"][1][0],
                a["both"][2][0],
            )
    for k in ("dec", "qwen", "bloom", "smol"):
        for layer in ["0", "1", "16", "32"] if k == "smol" else ["0", "1", "12", "24"]:
            combo = out["multi"][k + "." + layer] = readout(k, layer, controls, y)
            print(k, layer, [a["both"] for a in combo.values()])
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
