"""Recompute each child score and class similarity before examining group outcomes."""

import collections
from make import TR
from verify_passes import (
    data,
    load,
    cli,
    MODELS,
    HERE,
    read,
    verify,
    np,
)
from collections import Counter
import re

TRAIN = ["2024-04", "2024-05"]
DEV = "2024-06"
EPS = 1e-8


def norm(t):
    return "Capital goods" if t == "Capital goods, except automotive" else t


def assemble(g, docs):
    labels = g["classes"]
    bases = read(HERE / "分类核对.json")["months"]
    originals = {m: read(TR / "正文" / (m + ".json")) for m in g["months"]}
    look = {tuple(mark): docs[ix] for ix, mark in g["index"].items()}
    previous = set()
    same_scope = set()
    rows = []
    units = []
    names = []
    train = []
    train_parent = []
    known = collections.defaultdict(list)
    for m, group in g["months"].items():
        active = set()
        directions = set()
        assert not group["skipped"]
        for raw, truth in zip(group["groups"], bases[m]["groups"], strict=True):
            j = raw["parent"]["id"]
            x = raw["parent"]["name"]
            assert j == truth["id"] and raw["scope"] == truth["scope"]
            top = originals[m][j]["text"]
            full = norm(truth["independent"])
            names_by_v = []
            for v in "ABC":
                rec = look[m, v]
                [n] = [rec["text"][a:b] for k, a, b in rec["spans"] if k == j]
                names_by_v.append(n)
            assert names_by_v[:2] == [x, "Category"] and names_by_v[2] != x
            if m in TRAIN:
                train_parent.append(labels.index(x))
            ids = []
            new = []
            expected = []
            mismatch = 0
            for item, ind in zip(raw["children"], truth["children"], strict=True):
                name = item["name"].lower()
                ix = item["id"]
                assert ix == ind["id"]
                ids.append(len(rows))
                rows.append((m, ix))
                names.append(name)
                expected.append(norm(ind.get("group")))
                if m in TRAIN:
                    train.append(labels.index(x))
                    known[name].append(x)
                ref = known.get(name, [])
                if not ref:
                    new.append(len(rows) - 1)
                elif x not in ref:
                    mismatch += 1
                assert all(
                    any(
                        k == ix and look[m, v]["text"][a:b] == item["name"]
                        for k, a, b in look[m, v]["spans"]
                    )
                    for v in "ABC"
                )
            known_n = len(ids) - len(new)
            if full:
                assert all(z == full for z in expected)
            assert (full == x if full else None) == truth["agrees"]
            units.append(
                dict(
                    month=m,
                    id=j,
                    scope=raw["scope"],
                    annual=truth["annual"],
                    names=names_by_v,
                    truth=full,
                    child=expected,
                    indices=ids,
                    new=new,
                    prior=top in previous,
                    prior_scope=(top, raw["scope"]) in same_scope,
                    nknown=known_n,
                    clash=mismatch,
                    clash_rate=mismatch / known_n if known_n else 0,
                    amounts=[truth["group"].get("scoped")]
                    + [v.get("scoped") for v in truth["children"]],
                )
            )
            active.add(top)
            directions.add((top, raw["scope"]))
        previous = active
        same_scope = directions
    assert (
        len(units) == 97
        and len(train) == 19
        and len(train_parent) == 10
        and len(names) == len(set(rows))
    )
    return labels, units, rows, names, np.array(train), train_parent


def basis(words, what):
    counts = [
        Counter(re.findall("[a-z0-9]+", s.lower()))
        if what == "word"
        else Counter(s[i : i + 3] for i in range(len(s) - 2))
        for s in words
    ]
    lex = sorted({word for bag in counts for word in bag})
    return np.array([[c.get(x, 0) for x in lex] for c in counts], dtype=float)


def unit(a):
    size = np.sqrt((a * a).sum(axis=1, keepdims=True))
    return np.divide(a, size, out=np.zeros_like(a), where=size > 0)


def recalc(x, t, y):
    # Dot a test unit vector with each class prototype without renormalizing that prototype.
    center = t.mean(axis=0)
    s = unit(t - center)
    p = unit(x - center)
    av = np.column_stack([p @ s[y == c].mean(axis=0) for c in range(4)])
    mx = np.column_stack([np.max(p @ s[y == c].T, axis=1) for c in range(4)])
    return av, mx


def main():
    verify(HERE / "类分数封存.json")
    verify(HERE / "类分数前.json")
    g, docs = data()
    labels, units, rows, names, train, freq = assemble(g, docs)
    got = read(HERE / "类分数/similarities.json")
    assert got["rows"] == [list(u) for u in rows] and got["labels"] == labels
    seen = {}
    nll = {}

    def audit(key, x, src="scores"):
        h = np.array(got[src][key])
        assert h.shape == x.shape
        np.testing.assert_allclose(h, x, rtol=5e-10, atol=2e-10)
        (nll if src == "nll" else seen)[key] = float(abs(x - h).max())

    exact = np.array(
        [[int(n == x) for x in names[: len(train)]] for n in names], dtype=float
    )
    exact = exact @ np.eye(4)[train]
    audit("exact", exact / np.maximum(exact.sum(axis=1, keepdims=True), 1))
    t = unit(basis(names + labels, "word"))
    audit("overlap", t[:-4] @ t[-4:].T)
    for code in ["word", "tri"]:
        mat = basis(names, code)
        for mode, val in zip(["mean", "max"], recalc(mat, mat[: len(train)], train)):
            audit(code + "." + mode, val)
    for k in MODELS:
        stats, layers, obs, matrix = load(k, g, docs)
        assert stats == read(HERE / "长文核对.json")[k]
        for v in "ABC":
            audit(k + "." + v, np.array([obs[v, row] for row in rows]), "nll")
            for layer in layers:
                tr = np.stack([matrix[layer, "B", r] for r in rows[: len(train)]])
                x = np.stack([matrix[layer, v, r] for r in rows])
                for mode, val in zip(["mean", "max"], recalc(x, tr, train)):
                    audit(f"{k}.{v}.{layer}.{mode}", val)
    assert set(got["scores"]) == set(seen) and set(got["nll"]) == set(nll)
    print(
        "verified",
        len(rows),
        len(seen),
        len(nll),
        max(seen.values()),
        max(nll.values()),
    )
    return dict(
        labels=labels,
        units=units,
        rows=[list(row) for row in rows],
        names=names,
        train=train.tolist(),
        freq=freq,
        errors=seen,
        nllerr=nll,
    )


if __name__ == "__main__":
    cli(main)
