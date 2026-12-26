"""Verify assignment on 2x2 reversals and local edits, separate from decoding the three fields."""

from check_order import (
    HERE,
    read,
    verify,
    np,
    sign,
    argparse,
    Path,
    json,
    EPS,
    features,
)


def diagnosis(p, y):
    s = p[8:].reshape(7, 8, 3)
    t = y[8:].reshape(7, 8, 3)
    g = sign(s) == t
    assert np.array_equal(t[0, :, :2], t[-1, :, :2])
    assert np.array_equal(t[0, [1, 3, 4, 6], 0], [-1, 1, 1, -1])
    assert np.array_equal(t[0, [1, 3, 4, 6], 1], [1, -1, -1, 1])
    k = [1, 3, 4, 6]
    four = g[:, k, :].all(axis=1)
    c = (s[:, k, :2] * t[:, k, :2]).sum(axis=1)
    assert (c[four[:, :2]] > 4 * EPS).all()
    z = g.reshape(7, 2, 2, 2, 3).all(axis=(1, 3))
    return dict(
        term=c.tolist(),
        sign=(c > 4 * EPS).sum(axis=0).tolist(),
        strict=four.sum(axis=0).tolist(),
        misleading=((c > 4 * EPS) & ~four[:, :2]).sum(axis=0).tolist(),
        both=int(four[:, :2].all(axis=1).sum()),
        all3=int(four.all(axis=1).sum()),
        local=z.sum(axis=0).tolist(),
        by_order=z.all(axis=-1).sum(axis=0).tolist(),
        complete=np.flatnonzero(g.all(axis=(1, 2))).tolist(),
    )


def main():
    for f in ["投影封存.json", "分工另核前.json", "任意分组前.json"]:
        verify(f)
    rows, x, y = features()
    lab = y[:, [3, 4, 2]]
    account = read(HERE / "读数核对.json")
    out = {}
    for k, ex in read(HERE / "投影/predictions.json")["models"].items():
        scores = np.array(account["models"][k]["paired"]["answers"])
        a = np.array(
            [
                r["difference"]
                for i in range(16)
                for r in read(HERE / f"执行/{k}/{i:03}.json")["answers"]
            ]
        ).reshape(64, 3, 2)
        h = a[:, :, 0] - a[:, :, 1]
        assert np.array_equal(sign(h), scores)
        group = out[k] = {"answer": diagnosis(h, lab)}
        for which, v in ex.items():
            vout = group[which] = {}
            for method in ["mean", "ls"]:
                val = np.asarray(v[method])
                a, b, o, d, m = sign(val).T
                direct = val[:, [3, 4, 2]]
                split = np.asarray(
                    [
                        np.where(o > 0, b, np.where((o < 0) | (a == b), a, 0)),
                        np.where(o > 0, a, np.where((o < 0) | (a == b), b, 0)),
                        o,
                    ]
                ).T
                for nm, op in [("direct", direct), ("split", split)]:
                    report = account["models"][k]["features"][which][method][nm]
                    assert np.array_equal(sign(op), report["answers"])
                    z = vout[method + "." + nm] = diagnosis(op, lab)
                    assert len(z["complete"]) == report["contexts"][1:].count(8)
        key = "second." + ("16" if k == "smol" else "12")
        for name, g in [("output", group["answer"]), *group[key].items()]:
            print(
                k,
                name,
                "4x",
                g["strict"],
                g["both"],
                g["all3"],
                "mislead",
                g["misleading"],
                "fixed",
                g["by_order"],
                "8x",
                len(g["complete"]),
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
