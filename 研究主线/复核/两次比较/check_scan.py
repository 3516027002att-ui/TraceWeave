"""Independent suffix-grouping audit of the executor's address-free repetitions."""

from check_order import (
    HERE,
    read,
    verify,
    argparse,
    Path,
    json,
    re,
    defaultdict,
    itertools,
)


def enumer(doc, para, s, guard):
    # Group all n-grams with a right neighbour before imposing disjointness or left-maximality.
    fake = s.replace("U.S.", "U_S_") if guard else s
    stops = (
        [0]
        + [
            i + 1
            for i, v in enumerate(fake)
            if v in ".!?" and (i + 1 == len(s) or s[i + 1].isspace())
        ]
        + [len(s)]
    )
    terms = list(re.finditer(r"[A-Za-z]+|\$\d+(?:\.\d+)?", s, re.ASCII))
    for a, b in itertools.pairwise(stops):
        t = [m for m in terms if a <= m.start() < b]
        word = [m.group().lower() for m in t]
        for n in range(1, (len(t) - 1) // 2 + 1):
            marks = defaultdict(list)
            for i in range(len(t) - n):
                marks[tuple(word[i : i + n])].append(i)
            for occ in marks.values():
                for i, j in itertools.combinations(occ, 2):
                    if i + n > j:
                        continue
                    if i > 0 and j - i > n and word[i - 1] == word[j - 1]:
                        continue
                    yield (
                        doc,
                        para,
                        t[i].start(),
                        t[i + n - 1].end(),
                        t[j].start(),
                        t[j + n - 1].end(),
                        n,
                        *t[i + n].span(),
                        *t[j + n].span(),
                        sum(word[k + n].startswith("$") for k in [i, j]),
                    )


def main():
    for file in ["扫描前.json", "扫描封存.json", "../贸易月报/正文封存.json"]:
        verify(file)
    rows = read(HERE / "inputs.json")
    cand = read(HERE / "扫描/candidates.json")
    items = {(r["id"], 0): r["body"] for r in rows}
    for f in sorted((HERE.parent / "贸易月报/正文").glob("*.json")):
        if f.stem < "2024-07":
            continue
        items.update({(f.stem, v["id"]): v["text"] for v in read(f)})
    assert len({d for d, p in items}) == 76
    out = {}
    for name, guard in [("plain", False), ("protect", True)]:
        proposed = sorted(
            k for (d, p), s in items.items() for k in enumer(d, p, s, guard)
        )
        assert [list(z) for z in proposed] == cand[name]
        result = out[name] = {}
        for what, ctl in [("short", True), ("news", False)]:
            part = [r for r in proposed if ("-" not in r[0]) == ctl]
            tally = {}
            for flag, sub in [
                ("all", part),
                ("different", [r for r in part if r[-1] == 1]),
                ("both_money", [r for r in part if r[-1] == 2]),
                ("both_words", [r for r in part if r[-1] == 0]),
            ]:
                counts = tally[flag] = dict(
                    n=len(sub),
                    long=sum(r[6] >= 2 for r in sub),
                    paragraphs=len({r[:2] for r in sub}),
                    docs=len({r[0] for r in sub}),
                )
                for label, fn in [
                    ("short_first", lambda r: (r[1], r[2], r[4], r[6])),
                    ("long_first", lambda r: (r[1], r[2], r[4], -r[6])),
                ]:
                    rank = defaultdict(list)
                    for r in sub:
                        rank[r[0]].append(r)
                    counts[label] = [list(min(g, key=fn)) for g in rank.values()]
            detail = []
            for r in part:
                if r[-1] != 1:
                    continue
                d, h, a, b, c, e, n, u, v, w, x, _ = r
                s = items[d, h]
                matches = list(re.finditer(r"\b(?:less|more) than\b", s))
                exact = [m.span() for m in matches] == [(a, b), (c, e)]
                tails = [m.end() for m in matches] == [b, e] and s[a:b].lower() == s[
                    c:e
                ].lower() == "than"
                detail.append(
                    dict(
                        r=list(r),
                        cue=[s[a:b], s[c:e]],
                        neighbours=[s[u:v], s[w:x]],
                        exact=exact,
                        tails=tails,
                    )
                )
            ver = {
                k: len({q["r"][0] for q in detail if q[k]}) for k in ["exact", "tails"]
            }
            print(
                name,
                what,
                [(f, n["n"], n["long"], n["paragraphs"]) for f, n in tally.items()],
                ver,
            )
            if not ctl:
                print(
                    "natural",
                    [(x["r"][:2], x["cue"][0], x["neighbours"]) for x in detail][:22],
                )
            result[what] = dict(tally=tally, candidates=detail, covered=ver)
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
