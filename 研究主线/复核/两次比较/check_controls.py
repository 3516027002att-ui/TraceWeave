"""Reproduce the held-combination tests with small Gram systems, including every comparison."""

from check_order import (
    HERE,
    features,
    verify,
    read,
    np,
    json,
    itertools,
    EPS,
    argparse,
    Path,
    sign,
)
from export_controls import arrays, digest


def dual(z, t, g, u):
    # Work in a centered Gram system over the training rows, independently of the primal SVD.
    x = z[t]
    b = g[t]
    xx = x - x.mean(axis=0)
    yy = b - b.mean(axis=0)
    vals, Q = np.linalg.eigh(xx @ xx.T)
    keep = (vals > vals.max() * 1e-8) & (vals > 0)
    V = Q[:, keep]
    return ((z[u] - x.mean(axis=0)) @ xx.T) @ V @ (
        (V.T @ yy) / vals[keep, None]
    ) + b.mean(axis=0)


def audit(z, y, g, idx, comp):
    noise = 0.0

    def close(a, b):
        nonlocal noise
        assert a.shape == b.shape
        noise = max(noise, float(abs(a - b).max()))
        np.testing.assert_allclose(a, b, rtol=2.0e-7, atol=2.0e-7)
        assert np.array_equal(sign(a), sign(b))

    t = np.arange(8)
    u = np.arange(8, 64)
    pred = {k: np.array(v) for k, v in comp.items()}
    expected = dual(z, t, g, u)
    close(expected, pred["ls"])
    phi = (z[:8] - z[:8].mean(axis=0)).T @ g[:8] / 4
    sq = (phi**2).sum(axis=0)
    cen = (z[8:] - z[:8].mean(axis=0)) @ phi
    close(np.divide(cen, sq, out=np.zeros_like(cen), where=sq > 1.0e-12), pred["mean"])
    rows = np.arange(64).reshape(8, 8)[1:, :]
    for i in t:
        close(dual(z, t[t != i], y, rows[:, i]), pred["one"][i])
    for n, h in enumerate(idx):
        close(dual(z, t[~np.isin(t, h)], y, rows[:, h]), pred["two"][n])
    return pred, noise


def balanced(v, g, y):
    hit = v * g[8:] > EPS
    total = hit.sum(axis=0)
    out = dict(
        per_column=total.tolist(),
        minimum=(v * g[8:]).min(axis=0).tolist(),
        stable=hit.reshape(7, 8, -1).all(axis=0).sum(axis=0).tolist(),
        perfect=int((total == 56).sum()),
        median=float(np.median(total)),
        truth={},
    )
    for key, j in zip("abodm", range(5)):
        [u] = np.flatnonzero((g == y[:, j : j + 1]).all(axis=0))
        h = total[u]
        out["truth"][key] = dict(
            col=int(u),
            right=int(h),
            higher=int((total > h).sum()),
            tie=int((total == h).sum()),
            lower=int((total < h).sum()),
        )
    return out


def unpack(z):
    a, b, o, d, m = np.moveaxis(sign(z), -1, 0)
    return dict(
        direct=np.stack([d, m, o], axis=-1),
        split=np.stack(
            [
                np.where(o > 0, b, np.where((o < 0) | (a == b), a, 0)),
                np.where(o > 0, a, np.where((o < 0) | (a == b), b, 0)),
                o,
            ],
            axis=-1,
        ),
    )


def acc(h, y, paired):
    fit = h == y
    ok = fit.all(axis=-1)
    out = dict(
        per=fit.reshape(-1, 3).sum(axis=0).tolist(),
        right=int(ok.sum()),
        missing=int((h == 0).sum()),
    )
    if paired:
        out.update(
            pair=int(ok.all(axis=-1).sum()),
            per_pair=ok.all(axis=-1).sum(axis=1).tolist(),
        )
    return out


def one(pred, y):
    t = y[8:].reshape(7, 8, 5).transpose(1, 0, 2)
    outs = dict(raw=(sign(pred) == t).sum(axis=(0, 1)).tolist())
    for k, h in unpack(pred).items():
        outs[k] = acc(h, t[..., [3, 4, 2]], False)
    for key, r in [("majority", 1), ("minority", -1)]:
        z = np.array(
            [np.sign(np.delete(y[:8], j, axis=0).sum(axis=0)) * r for j in range(8)]
        )
        outs[key] = acc(
            np.repeat(z[:, None, [3, 4, 2]], 7, axis=1), t[..., [3, 4, 2]], False
        )
    assert outs["minority"]["right"] == 56 and outs["majority"]["right"] == 0
    return outs


def two(pred, y, idx):
    t = y[8:].reshape(7, 8, 5)[:, idx, :].transpose(1, 0, 2, 3)
    correct = sign(pred) == t
    crossed = t[:, 0, 0] != t[:, 0, 1]
    assert (crossed.sum(axis=0) == 16).all()
    focus = ~crossed[:, 0] & ~crossed[:, 1] & crossed[:, 2]
    assert focus.sum() == 4
    out = dict(
        raw=correct.sum(axis=(0, 1, 2)).tolist(),
        different=[],
        order_indices=idx[focus].tolist(),
        order_only_fields=correct[focus].all(axis=2).sum(axis=(0, 1)).tolist(),
    )
    for i in range(5):
        s = crossed[:, i]
        right = correct[s, :, :, i].all(axis=2)
        diff = (pred[s, :, 0, i] - pred[s, :, 1, i]) * t[s, :, 0, i]
        assert not (right & (diff <= 2 * EPS)).any()
        out["different"].append(
            dict(
                pairs=int(right.size),
                both=int(right.sum()),
                direction=int((diff > 2 * EPS).sum()),
                same_score=int((abs(diff) <= 2 * EPS).sum()),
            )
        )
    for k, h in unpack(pred).items():
        lab = t[..., [3, 4, 2]]
        general = acc(h, lab, True)
        group = acc(h[focus], lab[focus], True)
        for what, which in [
            ("same", ~crossed[:, 3] & focus),
            ("mixed", crossed[:, 3] & focus),
        ]:
            group[what] = acc(h[which], lab[which], True)
        out[k] = dict(general=general, order=group)
        assert general["pair"] == sum(general["per_pair"])
    return out


def main():
    for f in ("任意分组前.json", "分组封存.json"):
        verify(f)
    rows, x, y = features()
    both = read(HERE / "分组/controls.json")
    rec = read(HERE / "分组矩阵.json")
    assert set(rec) - {"labels"} == set(both)
    idx = np.array(list(itertools.combinations(range(8), 2)))
    g = np.array(
        [
            [
                1 if i == 0 or i in s else -1
                for s in itertools.combinations(range(1, 8), 3)
            ]
            for i in range(8)
        ]
    )
    assert (g.sum(axis=0) == 0).all() and len(set(map(tuple, g.T))) == 35
    g = np.tile(g, (8, 1))
    out = dict(combinations=idx.tolist(), partitions=g[:8].T.tolist(), items={})
    for k, z in arrays():
        assert rec[k] == digest(z)
        if k == "labels":
            assert np.array_equal(z, y)
            continue
        pred, err = audit(z, y, g, idx, both[k])
        entry = out["items"][k] = dict(
            err=err,
            ls=balanced(pred["ls"], g, y),
            mean=balanced(pred["mean"], g, y),
            one=one(pred["one"], y),
            two=two(pred["two"], y, idx),
        )
        if k.startswith("text") or k.split(".", 1)[1] in [
            "second.12",
            "second.16",
            "body.12",
            "body.16",
            "delta.12",
            "delta.16",
        ]:
            print(
                k,
                "perf",
                entry["ls"]["perfect"],
                "med",
                entry["ls"]["median"],
                "truth",
                [v["right"] for v in entry["ls"]["truth"].values()],
                "one",
                entry["one"]["raw"],
                [entry["one"][j]["right"] for j in ["direct", "split"]],
                "two",
                [
                    [entry["two"][j][q]["pair"] for q in ["general", "order"]]
                    for j in ["direct", "split"]
                ],
                "both",
                [r["both"] for r in entry["two"]["different"]],
            )
    assert set(out["items"]) == set(both)
    print("verified", len(both), max(obj["err"] for obj in out["items"].values()))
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
