"""Independent audit of released 17+33 paper score matrices. Python 3.12, stdlib.

--make OUT creates a new JSON report. --check DIR verifies rows.json and
groups.json, printing the independently calculated totals and any differences.
The two switches can be combined. No model, external program or network access.
"""

import argparse
import ast
from collections import Counter, defaultdict
from fractions import Fraction
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import struct
import sys
import zipfile


ROOT = Path(__file__).resolve().parent
INPUTS = {
    "old": (ROOT.parent / "一段里的不同用处", "相同输入/fixed.npz", "相同输入封存.json"),
    "new": (ROOT, "全体提议/combined.npz", "全体提议封存.json"),
}
HELD = set("h4 h5 h7 i4 i5 i7 t5 t6".split())
REPEAT_METHODS = ("T", "Tqwen0", "Tqwen12")
BOTH = REPEAT_METHODS + ("qwen0", "qwen12")
EXTRA = ("dec0", "dec12", "bloom0", "bloom12", "smol0", "smol16")
OLD = BOTH + EXTRA + tuple("T" + name for name in EXTRA)
TOL = 1e-8


def require(test, message):
    if not test:
        raise ValueError(message)


def unique_object(items):
    obj = {}
    for key, value in items:
        require(key not in obj, f"duplicate JSON key {key!r}")
        obj[key] = value
    return obj


def reject_constant(token):
    raise ValueError(f"invalid JSON constant {token}")


def load(path):
    return json.loads(path.read_bytes(), object_pairs_hook=unique_object,
                      parse_constant=reject_constant)


def digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def sealed_inputs():
    hashes, materials = {}, {}
    for batch, (home, archive, seal) in INPUTS.items():
        for filename, manifest, suffix in (
            ("answers.json", "材料封存.json", ".json"), (archive, seal, ".npz")
        ):
            actual = digest(home / filename)
            expected = load(home / manifest)["files"][filename]
            require(actual == expected, f"{batch} {filename}: {actual} != {expected}")
            hashes[batch + suffix] = actual
        docs = materials[batch] = load(home / "answers.json")
        require(type(docs) is dict and len(docs) == (17 if batch == "old" else 33),
                f"{batch}: paper count")
        for doc, data in docs.items():
            slots, m = data["slots"], data["m"]
            require(type(m) is int and m > 0 and type(slots) is list and slots,
                    f"{batch}/{doc}: slots or m")
            for i, slot in enumerate(slots):
                require(all(type(slot[k]) is int and slot[k] >= 0 for k in ("p", "j", "at"))
                        and slot["j"] < m and type(slot["risk"]) is bool,
                        f"{batch}/{doc}/{i}: invalid slot")
    require(HELD < materials["old"].keys(), "held papers missing")
    require(sum(len(d["slots"]) for docs in materials.values() for d in docs.values()) == 924,
            "expected 924 original sites")
    return hashes, materials


def scores(z, counts, doc, method, n, m):
    """Decode a single v1 .npy member, without trusting its dimensions or dtype."""
    key = f"{doc}_b_{method}.npy"
    require(counts[key] == 1, f"{key}: {counts[key]} archive entries")
    with z.open(key) as src:
        require(src.read(8) == b"\x93NUMPY\x01\x00", f"{key}: not NPY v1")
        size, = struct.unpack("<H", src.read(2))
        h = ast.literal_eval(src.read(size).decode("latin1"))
        require(h.get("descr") == "<f8" and h.get("fortran_order") is False
                and h.get("shape") == (n, m), f"{key}: unexpected header {h}")
        row = struct.Struct(f"<{m}d")
        values = [row.unpack(src.read(row.size)) for _ in range(n)]
        require(not src.read(1), f"{key}: trailing data")
    require(all(math.isfinite(v) for line in values for v in line), f"{key}: nonfinite")
    return values


def perm_same(cols):
    """No conditioning on safe endpoints. Use unordered combinations directly."""
    n = len(cols)
    if n < 2:
        return None
    return Fraction(sum(math.comb(c, 2) for c in Counter(cols).values()), math.comb(n, 2))


def rename(truth, picks):
    """An injection on used labels extends to a full column permutation."""
    mapping = set(zip(picks, truth, strict=True))
    if len(set(picks)) == len(mapping) == len(set(truth)):
        return sorted([x, y] for x, y in mapping)
    return None


def anchors(r, k):
    # r nonempty groups, k possible labels with known names. A disclosed anchor
    # identifies the exact label of one group, with no information on others.
    require(0 < r <= k, f"bad injection domain {r}, {k}")
    return r - int(r == k)


def incidence():
    return {"pairs": 0, "sites": set(), "paragraphs": set(), "papers": set()}


def cover(cell, doc, p, i, j):
    cell["pairs"] += 1
    cell["sites"].update(((doc, i), (doc, j)))
    cell["paragraphs"].add((doc, p))
    cell["papers"].add(doc)


def sizes(cell):
    return {k: len(v) if type(v) is set else v for k, v in cell.items()}


class Subset:
    """Counts and unique incidence by equality cell, including overlaps."""
    def __init__(self):
        self.cube = [[[0] * 3 for _ in range(2)] for _ in range(2)]
        self.cells = [[incidence() for _ in range(2)] for _ in range(2)]
        self.coverage = incidence()
        self.expected = {unit: [Fraction(), Fraction()] for unit in ("paper", "paragraph")}

    def add(self, doc, p, pair, paper_prob, para_prob):
        i, j, _, same, together, hits = pair
        self.cube[same][together][hits] += 1
        cover(self.cells[same][together], doc, p, i, j)
        cover(self.coverage, doc, p, i, j)
        self.expected["paper"][same] += paper_prob
        self.expected["paragraph"][same] += para_prob

    def result(self):
        truth = [sum(v["pairs"] for v in row) for row in self.cells]
        n = self.coverage["pairs"]
        require(sum(truth) == n == sum(sum(v) for row in self.cube for v in row),
                "pair denominator mismatch")
        return dict(
            counts=self.cube, incidence=[[sizes(v) for v in row] for row in self.cells],
            denominator=sizes(self.coverage), always_different_correct=truth[0],
            always_same_correct=truth[1],
            relation_correct=sum(self.cells[a][a]["pairs"] for a in range(2)),
            expected_same={key: list(map(str, v)) for key, v in self.expected.items()},
            expected_correct={key: str(truth[0] - v[0] + v[1])
                              for key, v in self.expected.items()},
        )


class Totals:
    def __init__(self):
        self.all = Subset()
        self.safe = Subset()
        self.n = Counter(dict.fromkeys((
            "papers", "sites", "correct_sites", "near_tied_sites", "exact_tied_sites",
            "paragraphs_including_singletons", "paragraphs", "partition", "exact",
            "partition_not_exact", "papers_renamable", "papers_exact",
            "papers_renamable_not_exact", "papers_all_local_not_global",
        ), 0))

    def result(self):
        return dict(self.n, all=self.all.result(), safe=self.safe.result())


def pair_row(slots, picks, i, j):
    a, b = slots[i], slots[j]
    safe = not (a["risk"] or b["risk"]) and b["at"] - a["at"] >= 8
    hits = int(picks[i] == a["j"]) + int(picks[j] == b["j"])
    return [i, j, safe, a["j"] == b["j"], picks[i] == picks[j], hits]


def repeat_values(matrix, pair, truth):
    i, j, _, _, together, hits = pair
    a, b = truth[i], truth[j]
    x, y = matrix[i], matrix[j]
    delta = (x[a] + y[b]) - (x[b] + y[a])
    win = int(delta > TOL) - int(delta < -TOL)
    preferences = int(x[a] - x[b] > TOL) + int(y[b] - y[a] > TOL)
    return [win, preferences, hits, together]


def process_method(group, doc, data, method, matrix, total, rows, groups, repeat, witnesses):
    slots = data["slots"]
    truth = [s["j"] for s in slots]
    picks = [line.index(max(line)) for line in matrix]
    top = [[k for k, value in enumerate(line) if line[winner] - value <= TOL]
           for line, winner in zip(matrix, picks, strict=True)]
    rows[group, doc, method] = dict(group=group, doc=doc, method=method, picks=picks, top=top)
    paper_prob = perm_same(picks)
    paper_map = rename(truth, picks)
    names = len(set(truth))
    by_p = defaultdict(list)
    for i, s in enumerate(slots):
        by_p[s["p"]].append(i)
    one = Totals()
    one.n.update(
        papers=1, sites=len(slots), correct_sites=sum(a == b for a, b in zip(truth, picks)),
        near_tied_sites=sum(len(cols) > 1 for cols in top),
        exact_tied_sites=sum(line.count(max(line)) > 1 for line in matrix),
        paragraphs_including_singletons=len(by_p), papers_renamable=int(paper_map is not None),
        papers_exact=int(picks == truth),
        papers_renamable_not_exact=int(paper_map is not None and picks != truth),
    )
    for p, sites in by_p.items():
        if len(sites) < 2:
            continue
        actual, chosen = [truth[i] for i in sites], [picks[i] for i in sites]
        para_prob = perm_same(chosen)
        pairs = [pair_row(slots, picks, i, j) for i, j in combinations(sites, 2)]
        partition, exact = all(a == b for _, _, _, a, b, _ in pairs), actual == chosen
        mapping = rename(actual, chosen)
        require(partition == (mapping is not None), f"{doc}/{method}/{p}: local injection")
        require(exact == all(pair[-1] == 2 for pair in pairs), f"{doc}/{method}/{p}: hits")
        groups[group, doc, method, p] = dict(
            group=group, doc=doc, method=method, p=p, sites=sites, pairs=pairs,
            partition=partition, exact=exact)
        one.n.update(paragraphs=1, partition=int(partition), exact=int(exact),
                     partition_not_exact=int(partition and not exact))
        if partition and not exact:
            r = len(mapping)
            witnesses.append(dict(
                group=group, doc=doc, method=method, p=p, sites=sites,
                truth=actual, picks=chosen, near=[top[i] for i in sites],
                pick_to_truth=mapping, paper_renamable=paper_map is not None,
                groups=r, paper_labels=names, candidates=data["m"],
                anchors_from_paper_labels=anchors(r, names),
                anchors_from_all_candidates=anchors(r, data["m"])))
        for pair in pairs:
            i, j, safe, same = pair[:4]
            for block in (one, total):
                block.all.add(doc, p, pair, paper_prob, para_prob)
                if safe:
                    block.safe.add(doc, p, pair, paper_prob, para_prob)
            if group == "new" and method in REPEAT_METHODS:
                row = repeat[doc].setdefault((i, j), [i, j, same, safe, None, None, None, None])
                row[5 + REPEAT_METHODS.index(method)] = repeat_values(matrix, pair, truth)
    one.n["papers_all_local_not_global"] = int(
        one.n["paragraphs"] == one.n["partition"] and paper_map is None)
    require((paper_map is not None) == all(
        (truth[i] == truth[j]) == (picks[i] == picks[j])
        for i, j in combinations(range(len(slots)), 2)
    ), f"{doc}/{method}: paper injection mismatch")
    total.n.update(one.n)
    out = one.result()
    out.update(pick_to_truth=paper_map, true_labels=names, candidates=data["m"],
               pick_counts=sorted([k, v] for k, v in Counter(picks).items()),
               anchors_from_paper_labels=None if paper_map is None else anchors(names, names),
               anchors_from_all_candidates=None if paper_map is None else anchors(names, data["m"]))
    return out


def encode(value):
    # JSON distinguishes booleans from numbers and integers from floating point.
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False,
                      separators=(",", ":"))


def check_repeat(expected):
    path = ROOT / "全文同源复算" / "repeat.json"
    errors = []
    result = dict(papers=len(expected), pairs=sum(map(len, expected.values())),
                  unchecked=["reader_both value (type checked)"], differences=errors)
    try:
        result["sha256"] = digest(path)
        actual = load(path)
        require(type(actual) is dict, "repeat.json must be an object")
    except (OSError, ValueError) as exc:
        errors.append(str(exc))
        return result
    for doc in sorted(set(actual) | set(expected)):
        if doc not in expected or doc not in actual:
            errors.append(dict(doc=doc, issue="missing" if doc in expected else "unexpected"))
            continue
        got = actual[doc]
        if type(got) is not list:
            errors.append(dict(doc=doc, issue="not an array"))
            continue
        seen = set()
        order = []
        for n, row in enumerate(got):
            if (type(row) is not list or len(row) != 8 or type(row[0]) is not int
                    or type(row[1]) is not int or type(row[4]) is not bool):
                errors.append(dict(doc=doc, index=n, issue="bad record", actual=row))
                continue
            key = tuple(row[:2])
            order.append(key)
            if key in seen or key not in expected[doc]:
                errors.append(dict(doc=doc, index=n, issue="duplicate" if key in seen else "extra",
                                   actual=row))
                continue
            seen.add(key)
            reference = expected[doc][key]
            checked = row[:4] + [None] + row[5:]
            if encode(checked) != encode(reference):
                errors.append(dict(doc=doc, index=n, expected=reference, actual=checked))
        if order != sorted(order):
            errors.append(dict(doc=doc, issue="order"))
        for key in sorted(expected[doc].keys() - seen):
            errors.append(dict(doc=doc, issue="missing pair", expected=expected[doc][key]))
    return result


def normalize(field, value):
    # The contract specifies site order, not output-object order, pair order,
    # or the order of columns *within* each near-max set. Keep multiplicity.
    if field == "pairs" and type(value) is list:
        return sorted(value, key=encode)
    if field == "top" and type(value) is list:
        return [sorted(cols, key=encode) if type(cols) is list else cols for cols in value]
    return value


def check_table(path, expected, keys):
    errors, extras, seen = [], set(), set()
    result = dict(expected=len(expected), differences=errors, unchecked=[])
    try:
        actual = load(path)
        require(type(actual) is list, f"{path.name} must be an array")
    except (OSError, ValueError) as exc:
        errors.append(str(exc))
        return result
    result["received"] = len(actual)
    for n, rec in enumerate(actual):
        if type(rec) is not dict or any(
                type(rec.get(k)) is not (int if k == "p" else str) for k in keys):
            errors.append(dict(index=n, issue="bad record key", actual=rec))
            continue
        key = tuple(rec[k] for k in keys)
        if key not in expected or key in seen:
            errors.append(dict(index=n, key=key, issue="duplicate" if key in seen else "extra"))
            continue
        seen.add(key)
        want = expected[key]
        extras.update(rec.keys() - want.keys())
        for field, value in want.items():
            if field not in rec:
                errors.append(dict(key=key, field=field, issue="missing"))
            elif encode(normalize(field, rec[field])) != encode(normalize(field, value)):
                errors.append(dict(key=key, field=field, actual=rec[field], expected=value))
    for key in sorted(expected.keys() - seen):
        errors.append(dict(key=key, issue="missing record"))
    result["unchecked"] = sorted(extras)
    return result


def data_counts(slots):
    # Independently count all eligible locations before seeing model scores.
    sizes_by_p = Counter(s["p"] for s in slots)
    safe = [(i, j) for i, a in enumerate(slots) if not a["risk"]
            for j, b in enumerate(slots) if j > i and not b["risk"]
            and b["p"] == a["p"] and b["at"] >= a["at"] + 8]
    return Counter(
        papers=1, sites=len(slots), paragraphs_including_singletons=len(sizes_by_p),
        paragraphs=sum(v >= 2 for v in sizes_by_p.values()),
        all_pairs=sum(math.comb(v, 2) for v in sizes_by_p.values()),
        safe_pairs=len(safe), safe_sites=len({i for pair in safe for i in pair}),
        safe_paragraphs=len({slots[i]["p"] for i, _ in safe}), safe_papers=int(bool(safe)))


def audit(external):
    hashes, inputs = sealed_inputs()
    totals = defaultdict(dict)
    denominators = defaultdict(Counter)
    by_doc = defaultdict(dict)
    rows, groups, repeat, witnesses = {}, {}, {}, []
    for batch, docs in inputs.items():
        home, archive, _ = INPUTS[batch]
        methods = OLD if batch == "old" else BOTH
        with zipfile.ZipFile(home / archive) as z:
            counts = Counter(z.namelist())
            for doc, data in sorted(docs.items()):
                group = "new" if batch == "new" else "held" if doc in HELD else "develop"
                if group == "new":
                    repeat[doc] = {}
                local = by_doc[group][doc] = {}
                denominators[group].update(data_counts(data["slots"]))
                for method in methods:
                    if method not in totals[group]:
                        totals[group][method] = Totals()
                    matrix = scores(z, counts, doc, method, len(data["slots"]), data["m"])
                    local[method] = process_method(
                        group, doc, data, method, matrix, totals[group][method], rows,
                        groups, repeat, witnesses)
    summary = {g: {m: x.result() for m, x in methods.items()} for g, methods in totals.items()}
    for group, methods in summary.items():
        d = denominators[group]
        for method, result in methods.items():
            for key in ("papers", "sites", "paragraphs", "paragraphs_including_singletons"):
                require(result[key] == d[key], f"{group}/{method}: {key}")
            require(result["all"]["denominator"]["pairs"] == d["all_pairs"],
                    f"{group}/{method}: pair denominator")
            for key, value in result["safe"]["denominator"].items():
                require(value == d["safe_" + key], f"{group}/{method}: safe {key}")
    require(len(rows) == 17 * 17 + 33 * 5, "paper/method denominator")
    require(len(groups) == sum(denominators[g]["paragraphs"] * len(methods)
                                for g, methods in summary.items()), "paragraph denominator")
    checks = {"repeat.json": check_repeat(repeat)}
    unchecked = ["summary.json (all fields, recomputed independently)",
                 "repeat.json reader_both value", "citation use and semantics"]
    if external is not None:
        keys = ("group", "doc", "method")
        checks["rows.json"] = check_table(external / "rows.json", rows, keys)
        checks["groups.json"] = check_table(external / "groups.json", groups, keys + ("p",))
    else:
        unchecked.append("no external rows.json or groups.json supplied")
    return dict(
        sha256=hashes, denominators=denominators, row_records=len(rows),
        paragraph_records=len(groups), totals=summary, by_doc=by_doc,
        witnesses=witnesses, checks=checks, unchecked=unchecked,
        definitions={
            "counts": "[truth_same 0/1][picked_same 0/1][correct endpoints 0/1/2]",
            "incidence": "distinct papers, paragraphs and sites per equality cell, overlapping",
            "expected_same": "[true different, true same], all sites retained in each permutation",
            "paragraphs": ">=2 sites, without safety filtering",
            "papers_renamable": "one injection for every site including singleton paragraphs",
            "near_tied_sites": "more than one score within 1e-8, including exact ties",
            "anchors": "given partition only, no lexical evidence, reveal one label per group",
            "witnesses": "paragraph partition correct but at least one address wrong",
        },
        ok=not any(v["differences"] for v in checks.values()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--make", type=Path, metavar="NEW_REPORT")
    parser.add_argument("--check", type=Path, metavar="EXTERNAL_DIR")
    options = parser.parse_args()
    if options.make is None and options.check is None:
        parser.error("supply --make and/or --check")
    if options.make is not None and options.make.exists():
        parser.error("refusing to overwrite an existing report")
    try:
        report = audit(options.check)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, SyntaxError,
            struct.error, zipfile.BadZipFile, OverflowError) as exc:
        report = dict(ok=False, input_error=f"{type(exc).__name__}: {exc}")
    if options.make is not None:
        with options.make.open("x", encoding="utf-8") as dst:
            json.dump(report, dst, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            dst.write("\n")
    omit = {"by_doc", "witnesses"}
    if options.check is None:
        omit.add("totals")
    print(encode({k: v for k, v in report.items() if k not in omit}))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
