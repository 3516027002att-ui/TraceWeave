"""独立重算首轮提议、领域词表和原件边界。必须保留断言。"""

from pathlib import Path
from collections import Counter, defaultdict
import re
import json
import argparse
import hashlib

from separate import separate, serial

HERE = Path(__file__).resolve().parent
CONF = ("very low", "low", "medium", "high", "very high")
PROB = (
    "virtually certain",
    "extremely likely",
    "very likely",
    "likely",
    "more likely than not",
    "about as likely as not",
    "unlikely",
    "very unlikely",
    "extremely unlikely",
    "exceptionally unlikely",
)
WORDS = {w + " confidence": "confidence" for w in CONF} | dict.fromkeys(
    PROB, "likelihood"
)
IGNORED = {
    13: ("figure", 6),
    15: ("box", 21),
    16: ("box table and notes", 6),
    20: ("figure", 3),
    22: ("figure", 7),
    23: ("figure", 7),
    27: ("table", 28),
    31: ("figure", 2),
    33: ("figure", 3),
}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(p):
    return json.loads(p.read_bytes())


def verify_pdf(src):
    import pymupdf

    frozen = load(HERE / "首次封存.json")
    for n, h in frozen["inputs"].items():
        assert sha(HERE / n) == h
    docs, layout, stats = separate(src)
    assert stats == load(HERE / "提取记录.json")
    for n, h in frozen["experiment"].items():
        if n == "plain.json":
            assert hashlib.sha256(serial(docs)).hexdigest() == h
        else:
            assert sha(HERE / "纯文" / n) == h
    assert len(docs) == 101 and sum(map(len, docs.values())) == 77061
    rows = Counter(tuple(r) for v in layout.values() for r in v["lines"])
    outside = Counter(tuple(r) for r in stats["ignored"])
    assert all(z[3:] == [0, 0, True] for z in stats["counts"].values())
    assert Counter(p for p, x, y, n in outside.elements()) == {
        p: n for p, (_, n) in IGNORED.items()
    }
    flags = pymupdf.TEXTFLAGS_RAWDICT & ~pymupdf.TEXT_PRESERVE_IMAGES
    book = pymupdf.open(src)
    lookup = {}
    catalog = Counter()
    extra = []
    for page in range(10, 41):
        for block in book[page - 1].get_text("rawdict", flags=flags)["blocks"]:
            for ln in block.get("lines", []):
                chars = [
                    (
                        c["c"],
                        int(
                            bool(
                                re.search(
                                    r"-(?:BoldItalic|CondensedI|BoldCnIta)$", s["font"]
                                )
                            )
                        ),
                        page,
                    )
                    for s in ln["spans"]
                    for c in s["chars"]
                ]
                st = "".join(x[0] for x in chars)
                x, y = map(round, ln["bbox"][:2])
                idx = (page, x, y)
                off = (*idx, len(st))
                if off in outside:
                    assert not rows[idx]
                    catalog[off] += 1
                elif idx in rows:
                    assert idx not in lookup and rows[idx] == 1
                    lookup[idx] = chars
                elif (
                    min(abs(ln["bbox"][0] - 107), abs(ln["bbox"][0] - 113)) <= 1.1
                    and len(st) > 25
                ):
                    extra.append(off)
    assert set(lookup) == set(rows) and catalog == outside
    assert set(extra) == {(13, 112, 548, 48), (33, 113, 273, 36), (33, 114, 299, 34)}
    for k, s in docs.items():
        rows2 = [lookup[tuple(z)] for z in layout[k]["lines"]]
        vals = [v for row in rows2 for v in row + [(" ", 0, row[0][2])]]
        raw = "".join(c for c, f, p in vals)
        assert raw.strip().startswith(k)
        at = raw.index(k) + len(k)
        b = re.sub(r"\{[^{}]*\}", lambda m: " " * len(m[0]), raw[at:])
        words = [m for m in re.finditer(r"\S+", b)]
        assert " ".join(m[0] for m in words) == s, k
        for i, j in zip(
            (n + at for n, c in enumerate(b) if not c.isspace()),
            (n for n, c in enumerate(s) if c != " "),
            strict=True,
        ):
            assert vals[i] == (s[j], layout[k]["fonts"][j], layout[k]["pages"][j]), (
                k,
                i,
                j,
                vals[i],
            )
    note = (
        " ".join(book[8].get_text().split())
        .lower()
        .split("each finding is grounded in")[-1]
    )
    assert "five qualifiers" in note and ", ".join(CONF[:4]) + " and very high" in note
    assert all(t in note for t in PROB)
    return (
        docs,
        layout,
        dict(
            lines=sum(rows.values()),
            excluded={p: [t, n] for p, (t, n) in IGNORED.items()},
            excluded_total=sum(outside.values()),
            extra=extra,
            paragraphs_by_section=Counter(k[0] for k in docs),
            across=[k for k in docs if len(set(layout[k]["pages"])) > 1],
            spaced_hyphen={
                k: [m.start() for m in re.finditer("- ", s)]
                for k, s in docs.items()
                if "- " in s
            },
        ),
    )


def proposals(docs):
    for k, s in docs.items():
        for m in re.finditer(r"\(([^()]*)\)", s):
            if 1 <= len(m[1].split(" ")) <= 3 and all(
                u.isascii() and u.isalpha() for u in m[1].split(" ")
            ):
                yield k, *m.span(1), m[1]


def learn(parts, condition):
    pairs = defaultdict(list)
    for k, i, j, s in parts:
        if condition(k):
            pairs[s.lower().split()[-1]].append((k, s.lower()))
    seen = set()
    for seq in pairs.values():
        if (
            len(set(k for k, _ in seq)) >= 3
            and len({s.rpartition(" ")[0] for _, s in seq if " " in s}) >= 2
        ):
            seen.update(s for _, s in seq)
    return sorted(seen)


def scan(docs, vocab):
    ok = []
    drops = []
    # 由连续字母词枚举出所有片段，同一段内用占用字符集合消除重叠。
    n = max(len(s.split()) for s in vocab)
    for k, s in docs.items():
        spans = [m.span() for m in re.finditer("[a-zA-Z]+", s)]
        all_here = []
        for a, (i, _) in enumerate(spans):
            for _, j in spans[a : a + n]:
                if s[i:j].lower() in vocab:
                    all_here.append((k, i, j, s[i:j]))
        taken = set()
        keep = []
        for row in sorted(all_here, key=lambda r: (r[1] - r[2], r[1])):
            inds = set(range(row[1], row[2]))
            if inds & taken:
                drops.append(row)
            else:
                taken |= inds
                keep.append(row)
        ok.extend(sorted(keep, key=lambda z: z[1]))
    order = {k: i for i, k in enumerate(docs)}
    return ok, sorted(drops, key=lambda z: (order[z[0]], z[1], -z[2]))


def with_left(data, rows):
    for k, i, j, w in rows:
        s = data[k]
        b = i - int(i > 0 and s[i - 1] == "(")
        a = max(
            [0]
            + [m.end() for m in re.finditer(r"[;?!]|(?<![0-9])\.|\.(?![0-9])", s[:b])]
        )
        raw = s[a:b]
        if not raw.strip():
            yield [k, i, j, w, b, b]
        else:
            yield [k, i, j, w, a + len(raw) - len(raw.lstrip()), a + len(raw.rstrip())]


def audit_rows(docs):
    parts = list(proposals(docs))
    actual = load(HERE / "纯文" / "found.json")
    assert set(actual) == {"all", "transfer"}
    for mode in actual:
        v = learn(parts, lambda k: mode == "all" or k.startswith("A."))
        data = {k: s for k, s in docs.items() if mode == "all" or k[0] != "A"}
        ar = [p for p in parts if p[0] in data]
        kr = [p for p in ar if p[-1].lower() in v]
        gr, _ = scan(data, v)
        ref = {
            name: list(with_left(data, rows))
            for name, rows in [("allparen", ar), ("kept", kr), ("global", gr)]
        }
        assert actual[mode] == dict(vocab=v, **ref), mode
    ok, drop = scan(docs, WORDS)
    as_list = lambda rows: [[*row, WORDS[row[-1].lower()]] for row in rows]
    assert load(HERE / "词表" / "lookup.json") == dict(
        rows=as_list(ok), dropped=as_list(drop)
    )
    return actual, list(with_left(docs, ok))


def evidence(docs, layout):
    glyph = []
    terms = []
    # 先读全部斜体。按脚注查哪些是孤立词、范围、联合表达、非等级。
    refs = Counter()
    for k, s in docs.items():
        small = "".join(
            c if (f or c == " ") else "."
            for c, f in zip(s, layout[k]["fonts"], strict=True)
        )
        for m in re.finditer("[A-Za-z]+(?: [A-Za-z]+)*", small):
            i, j = m.span()
            glyph.append((k, i, j))
            q = m[0].lower()
            if q in WORDS:
                terms.append((k, i, j))
            elif q == "is more likely than not":
                terms.append((k, i + 3, j))
            elif q == "medium":
                assert re.match(" to (?:very )?high confidence", s[j:])
                refs["split medium"] += 1
            else:
                assert q in {
                    "figure spm",
                    "box spm",
                    "table spm",
                    "limited evidence",
                }, m[0]
                refs[q] += 1
    full = []
    joins = []
    for k, i, j in terms:
        s = docs[k]
        if s[max(0, i - 10) : i] == "medium to ":
            assert (k, i - 10, i - 4) in glyph
            full.append((k, i - 10, j))
            joins.append([k, i - 10, j, s[i - 10 : j]])
        elif s[i:j] == "very likely" and s[i - 10 : i] == "likely or ":
            assert full.pop() == (k, i - 10, i - 4)
            full.append((k, i - 10, j))
            joins.append([k, i - 10, j, s[i - 10 : j]])
        else:
            full.append((k, i, j))
    return dict(italic=glyph, term=terms, whole=full), dict(other=refs, joins=joins)


def overlap(x, y):
    return x[0] == y[0] and x[2] > y[1] and y[2] > x[1]


def compare(obs, ref):
    out = {}
    for mode, a, b in [("proposed", obs, ref), ("reference", ref, obs)]:
        exact = set(b)
        assert len(set(a)) == len(a)
        n = sum(x in exact for x in a)
        partial = sum(x not in exact and any(overlap(x, y) for y in b) for x in a)
        out[mode] = dict(total=len(a), exact=n, part=partial, none=len(a) - n - partial)
    return out


def left(rows, raw, lay):
    missing = []
    embedded = []
    crosses = []
    crosspages = []
    freq = Counter()
    for k, i, j, t, a, b in rows:
        addr = [k, i]
        if a == b:
            missing.append(addr)
        if len(set(lay[k]["pages"][a:j])) > 1:
            crosspages.append(addr)
        if any(cc == k and a <= x and y <= b for cc, x, y, *_ in rows):
            embedded.append(addr)
        if a == 0:
            crosses.append(addr)
        freq[t] += 1
    return dict(
        empty=missing,
        contains_previous=embedded,
        page_transition=crosspages,
        starts_at_zero=crosses,
        frequencies=freq,
    )


def compute(source):
    docs, lay, report = verify_pdf(source)
    first, lex = audit_rows(docs)
    refs, notes = evidence(docs, lay)
    results = {}
    for mode, data in first.items():
        use = lambda k: mode == "all" or k[0] != "A"
        run = {}
        for method in ["allparen", "kept", "global", "lex"]:
            rows = [r for r in (lex if method == "lex" else data[method]) if use(r[0])]
            counts = {
                name: compare(
                    [tuple(r[:3]) for r in rows], [z for z in items if use(z[0])]
                )
                for name, items in refs.items()
            }
            run[method] = dict(counts=counts, fragments=left(rows, docs, lay))
            print(
                mode,
                method,
                [
                    (
                        z["reference"]["total"],
                        *(z["proposed"][t] for t in ("total", "exact", "part", "none")),
                    )
                    for z in counts.values()
                ],
                [
                    len(run[method]["fragments"][q])
                    for q in ("empty", "contains_previous", "page_transition")
                ],
            )
        results[mode] = run
    return dict(
        pdf=report,
        notes=notes,
        marks={k: [[*r, lay[r[0]]["pages"][r[1]]] for r in v] for k, v in refs.items()},
        results=results,
    )


if __name__ == "__main__":
    assert __debug__
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--check", type=Path)
    a = p.parse_args()
    obj = json.loads(json.dumps(compute(a.src)))
    if a.out:
        with a.out.open("x", encoding="utf8", newline="\n") as f:
            json.dump(obj, f, ensure_ascii=False, separators=(",", ":"))
    if a.check:
        assert obj == load(a.check)
