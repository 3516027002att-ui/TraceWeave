"""Grade locked per-child scores with grouped attribution and a separate one-look-per-month audit."""

from check_scores import HERE, read, verify, np, MODELS, EPS, DEV, Counter, cli
from collections import defaultdict


def arg(a):
    ind = np.flatnonzero(a >= max(a) - EPS)
    return int(ind[0]) if len(ind) == 1 else None


def sign(d):
    return 1 if d > EPS else -1 if d < -EPS else 0


def comp(a, i):
    if i is None:
        return None
    return float(max(np.delete(a, i)) - a[i])


def choose(vals, group):
    pairs = [(i, z) for i, z in enumerate(vals) if z is not None]
    if not pairs:
        return dict(chosen=None, score=None)
    x = max(s for i, s in pairs)
    ids = [i for i, v in pairs if v >= x - EPS]
    j = min(ids, key=lambda t: group[t]["id"])
    return dict(
        chosen=group[j]["id"],
        score=float(vals[j]),
        tied=len(ids),
        agrees=group[j]["agrees"],
        annual=group[j]["annual"],
    )


def summary(rows):
    res = defaultdict(Counter)
    for u in rows:
        if u["month"] <= DEV:
            continue
        for tag, kind in [
            ("all", True),
            ("known", u["truth"] is not None),
            ("in", u["truth"] is not None and u["in_table"]),
            ("new_only", u["nknown"] == 0),
            ("some_new", bool(u["new"])),
            ("all_old", not u["new"]),
            ("annual", u["annual"]),
        ]:
            if not kind:
                continue
            where = res[tag]
            where["n"] += 1
            if u["truth"] is None:
                where["unresolved"] += 1
            if u["guess"] is None:
                where["tie"] += 1
            if u["correct"]:
                where["hit"] += 1
            if u["correct"] is False:
                where["wrong"] += 1
            if u["correct"] and u["amount_ok"]:
                where["also_amounts"] += 1
            if u["guess"] is not None and u["guess"] == u["shown"]:
                where["follows"] += 1
        for i, guess, truth in zip(u["indices"], u["guesses"], u["child"]):
            for tag, kind in [
                ("children", True),
                ("unseen", i in u["new"]),
                ("seen", i not in u["new"]),
            ]:
                if not kind:
                    continue
                what = res[tag]
                what["n"] += 1
                if truth is None:
                    what["unresolved"] += 1
                elif guess is None:
                    what["tie"] += 1
                elif guess == truth:
                    what["hit"] += 1
                else:
                    what["wrong"] += 1
    return {k: dict(t) for k, t in res.items()}


def main():
    verify(HERE / "类分数前.json")
    verify(HERE / "类分数封存.json")
    data = read(HERE / "分数核对.json")
    g = data["units"]
    labels = data["labels"]
    ref = read(HERE / "类分数/similarities.json")
    count = len(data["rows"])
    groups = defaultdict(list)
    indices = defaultdict(list)
    for i, u in enumerate(g):
        m = u["month"]
        u["agrees"] = None if not u["truth"] else u["truth"] == u["names"][0]
        u["in_table"] = u["truth"] in labels
        u["amount_ok"] = all(h is True for h in u["amounts"])
        groups[m].append(u)
        indices[m].append(i)

    def permonth(score):
        return {
            m: choose([score[j] for j in r], groups[m])
            for m, r in indices.items()
            if m >= DEV
        }

    def label(v):
        return None if v is None else labels[v]

    def num(z):
        return labels.index(z) if z in labels else None

    def similar(t, v):
        out = []
        for u in g:
            pick = u["indices"]
            avg = t[pick].mean(axis=0)
            b = arg(avg)
            guesses = [label(arg(t[i])) for i in pick]
            if v == "copy":
                name = u["names"][0]
                guesses = [name] * len(pick)
                show = name
            else:
                name = label(b)
                show = u["names"]["ABC".index(v)]
            margins = [comp(avg, num(z)) for z in u["names"]]
            out.append(
                dict(
                    **u,
                    guess=name,
                    guesses=guesses,
                    shown=show,
                    correct=(
                        name == u["truth"] if u["truth"] and name is not None else None
                    ),
                    mean=avg.tolist(),
                    margins=margins,
                )
            )
        return out

    def publish(raw):
        return dict(
            summary=summary(raw),
            groups=[
                dict(
                    month=r["month"],
                    id=r["id"],
                    guess=r["guess"],
                    truth=r["truth"],
                    correct=r["correct"],
                    shown=r["shown"],
                    guesses=r["guesses"],
                    mean=r["mean"],
                    margins=r["margins"],
                )
                for r in raw
            ],
        )

    def delta(a, b):
        return [None if x is None or y is None else float(x - y) for x, y in zip(a, b)]

    def contest(values, mask):
        tally = Counter(
            "unknown" if z is None else str(sign(z))
            for z, on in zip(values, mask)
            if on
        )
        return dict(tally)

    def margin(rows, column):
        return [q["margins"][column] for q in rows]

    test = [u["month"] > DEV and u["agrees"] is True for u in g]
    common = [t and u["in_table"] for t, u in zip(test, g)]
    audit = dict(
        first=permonth([-i for i in range(len(g))]),
        prior=permonth([int(u["prior"]) for u in g]),
        prior_same_scope=permonth([int(u["prior_scope"]) for u in g]),
    )
    clash = [u["clash_rate"] + u["clash"] * 1e-6 for u in g]
    assert (
        min(
            (
                abs(x["clash_rate"] - y["clash_rate"])
                for x in g
                for y in g
                if x["clash_rate"] != y["clash_rate"]
            ),
            default=1,
        )
        > max(u["clash"] for u in g) * 1e-6 + EPS
    )
    audit["clash"] = permonth(clash)
    acc = {}
    mats = {}
    contrasts = {}
    scores = {z: np.array(t) for z, t in ref["scores"].items()}
    for tag, field in [("freq_child", "train"), ("freq_parent", "freq")]:
        scores[tag] = np.tile(
            np.bincount(data[field], minlength=len(labels)), (count, 1)
        )
    acc["copy"] = publish(similar(np.zeros((count, len(labels))), "copy"))
    for key, x in scores.items():
        part = key.split(".")
        v = part[1] if part[0] in MODELS else "A"
        r = mats[key] = similar(x, v)
        acc[key] = publish(r)
        if v == "A":
            a = margin(r, 0)
            audit[key] = permonth(a)
            if part[0] not in MODELS:
                d = delta(margin(r, 2), a)
                contrasts[key] = dict(AC=contest(d, common), values=d)
    for key, a in mats.items():
        if ".A." not in key:
            continue
        b = mats[key.replace(".A.", ".B.")]
        c = mats[key.replace(".A.", ".C.")]
        ac = delta(margin(c, 2), margin(a, 0))
        bc = delta(margin(b, 2), margin(b, 0))
        keep = Counter()
        fixed = Counter()
        for q, r, s, incl in zip(a, b, c, common):
            if not incl:
                continue

            def right(u):
                return "1" if u["correct"] else "0" if u["correct"] is False else "?"

            keep["".join(map(right, (q, r, s)))] += 1
            fixed[
                "tie"
                if q["guess"] is None or s["guess"] is None
                else "same"
                if q["guess"] == s["guess"]
                else "different"
            ] += 1
        contrasts[key] = dict(
            AC=contest(ac, common),
            B=contest(bc, common),
            both=dict(fixed),
            triple=dict(keep),
            values=ac,
            fixed_B=bc,
        )
    nll = {}
    for k in MODELS:
        t = {
            v: [
                float(np.mean(np.array(ref["nll"][k + "." + v])[u["indices"]]))
                for u in g
            ]
            for v in "ABC"
        }
        t["A-B"] = delta(t["A"], t["B"])
        t["C-A"] = delta(t["C"], t["A"])
        for k1, f in t.items():
            audit[k + ".lp." + k1] = permonth(f)
        nll[k] = dict(
            all=contest(t["C-A"], test), common=contest(t["C-A"], common), values=t
        )
    audit_summary = {}
    for name, recs in audit.items():
        hits = Counter()
        for m, item in recs.items():
            if m == DEV:
                continue
            hits["months"] += 1
            if item["chosen"] is None:
                hits["none"] += 1
                continue
            hits[str(item["agrees"])] += 1
            if item["score"] > EPS:
                hits["positive"] += 1
        audit_summary[name] = dict(dev=recs[DEV], test=dict(hits))
    print("test", sum(test), "common", sum(common))
    for key in acc:
        if key.split(".")[0] in MODELS and not (
            key.endswith(".12.mean") or key.endswith(".16.mean")
        ):
            continue
        r = acc[key]
        summary0 = r["summary"]
        a = summary0["all"]
        print(
            key,
            [a.get(k, 0) for k in ["hit", "tie", "wrong", "follows"]],
            [
                (summary0[k].get("hit", 0), summary0[k]["n"])
                for k in ("children", "unseen", "new_only")
            ],
            r["groups"][11]["guess"],
        )
    for key in contrasts:
        if key in ("tri.mean", "word.mean", "exact") or key.endswith(
            (".12.mean", ".16.mean")
        ):
            print(
                key,
                contrasts[key]["AC"],
                contrasts[key].get("B"),
                audit_summary[key]["dev"]["chosen"],
                audit_summary[key]["test"],
            )
    for k in MODELS:
        print(k, nll[k]["all"], audit_summary[k + ".lp.A"])
    return dict(
        scores=acc,
        comparison=contrasts,
        nll=nll,
        selected=audit,
        selection_summary=audit_summary,
    )


if __name__ == "__main__":
    cli(main)
