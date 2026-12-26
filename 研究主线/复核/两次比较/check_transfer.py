"""Exact worst balanced label from affine weights, without fitting labels one at a time."""

from check_controls import (
    HERE,
    read,
    verify,
    np,
    dual,
    EPS,
    arrays,
    Path,
    json,
    argparse,
    itertools,
    features,
)


def evaluate(z, g, obs):
    # Test the one-row worst-case margin over all 70 balanced assignments.
    # Intercept included, so every row of coefficients sums to one even at rank zero.
    weights = dual(z, np.arange(8), np.eye(8), np.arange(8, 64))
    assert np.allclose(weights.sum(axis=1), 1, atol=1.0e-9)
    worst = []
    arg = []
    best = []
    for i, t in enumerate(weights):
        ref = i % 8
        rest = np.array([j for j in range(8) if j != ref])
        perm = rest[np.argsort(t[rest])]
        total = t[ref] + sum(t[perm[:3]])
        worst.append(2 * total - 1)
        arg.append([ref, *map(int, perm[:3])])
        best.append(2 * (t[ref] + sum(t[perm[-3:]])) - 1)
    signed = obs * np.tile(g, (7, 1))
    np.testing.assert_allclose(worst, signed.min(axis=1), atol=1e-7, rtol=1e-7)
    np.testing.assert_allclose(best, signed.max(axis=1), atol=1e-7, rtol=1e-7)
    for j, ev in enumerate(arg):
        chosen = np.array([1 if u in ev else -1 for u in range(8)])
        assert abs(chosen @ weights[j] - worst[j]) < 1e-8
    return dict(
        universal=int((np.array(worst) > EPS).sum()),
        worst=worst,
        best=best,
        witness=arg,
        own=[float(t[i % 8]) for i, t in enumerate(weights)],
        weights=weights.tolist(),
    )


def formula(y, pred):
    # Main effects and pairwise interactions, with unpenalized intercept. Test the exact missing-pair identity.
    labels = y[:8].astype(float)
    triple = labels[:, :3].prod(axis=1)
    assert np.array_equal(triple @ labels, np.zeros(5))
    np.testing.assert_allclose(
        pred["one"], np.repeat(labels[:, None, :], 7, axis=1), atol=1e-12
    )
    groups = []
    for ix, (i, j) in enumerate(itertools.combinations(range(8), 2)):
        r, s = labels[[i, j]]
        same = triple[i] == triple[j]
        guesses = np.stack(
            [(r + s) / 2] * 2
            if same
            else [-(r + s) / 6 + (r - s) / 2, -(r + s) / 6 + (s - r) / 2]
        )
        np.testing.assert_allclose(
            pred["two"][ix], np.tile(guesses[None, :, :], (7, 1, 1)), atol=1e-12
        )
        groups.append(
            dict(
                pair=[i, j],
                same=bool(same),
                truth=[r.tolist(), s.tolist()],
                estimate=guesses.tolist(),
            )
        )
    return groups


def main():
    verify("分组封存.json")
    verify("配对偏移前.json")
    rec = read(HERE / "分组核对.json")
    g = np.array(rec["partitions"]).T
    predictions = read(HERE / "分组/controls.json")
    y = features()[2]
    out = dict(derived=formula(y, predictions["text.pair"]), models={})
    for k, z in arrays():
        if k == "labels":
            continue
        u = out["models"][k] = evaluate(z, g, np.array(predictions[k]["ls"]))
        assert (u["universal"] == 56) == (rec["items"][k]["ls"]["perfect"] == 35)
        if k.startswith("text.") or k.split(".", 1)[1] in [
            "second.12",
            "second.16",
            "body.12",
            "body.16",
        ]:
            print(
                k,
                u["universal"],
                round(min(u["worst"]), 3),
                [round(v, 3) for v in np.quantile(u["own"], [0, 0.5, 1])],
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
