"""Post-test verification of proof certificates. Never fetch or modify the data."""
import hashlib
import json
import platform
import random
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import median
from time import perf_counter_ns as ns
from types import SimpleNamespace

from ambiguity_check import oracle, cert, SEED, Trace
from ambiguity_logic import split, query, Pending, score_tables, adapt, forest, lattice
from ambcert_logic import online, offline, positions, hit_min
from proofext_fetch import CACHE

HERE = Path(__file__).resolve().parent
OLD = json.loads((HERE / "ambiguity_results.json").read_bytes())
MODEL = json.loads((HERE / "natrewrite_model.json").read_bytes())
TABLES = score_tables(MODEL["model"])
STRATEGIES = ("relax", "compat", "defer")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def rows(name):
    assert name in {"train", "dev", "test"}
    path = CACHE / f"OWA-NatLang-meta-{name}.jsonl"
    meta = MODEL["train"] if name == "train" else OLD[name]["source"]
    assert digest(path) == meta["sha256"]
    rng = random.Random(SEED)
    with path.open(encoding="utf8") as f:
        for line in f:
            row = json.loads(line)
            qs = [q["question"] for q in row["questions"].values()]
            rng.shuffle(qs)
            unique = {}
            for q in qs:
                unique.setdefault(query(q)[:2], q)
            yield row["id"], row["theory"], tuple(unique), tuple(unique.values())


def worlds(p, actual, targets, independent=True):
    """Validation oracle only. World 0 always denotes the actual assignment."""
    hard = list(p.hidden)
    for mask in range(1 << len(hard)):
        b = dict(actual)
        for j in positions(mask):
            i = hard[j]
            b[i] = not b[i]
        truth = oracle(p.ps, b, targets) if independent else forest(lattice(p.ps, b), targets)
        yield b, truth


def compressed(hard, raw):
    result = sum(1 << j for j, i in enumerate(hard) if raw & (1 << i))
    assert result.bit_count() == raw.bit_count()
    return result


def audit_instance(p, full_targets, alts, origin, k, stats, examples=None, original=False):
    n = len(full_targets) if k == "all" else min(k, len(full_targets))
    targets = full_targets[:n]
    b, truth = alts[origin]
    truth = truth[:n]
    hard = tuple(p.hidden)
    diff = [origin ^ j for j, (_, outcome) in enumerate(alts) if outcome[:n] != truth]
    size = cert(diff, len(hard))
    op = Counter()
    out, base, opt, family = offline(Trace(p, b), targets, op)
    assert out == truth and base.bit_count() <= size == opt.bit_count()
    changed = set(diff)
    packed = compressed(hard, opt)
    assert not base & ~opt and all(packed & d for d in diff)
    assert all(1 << j in changed for j in positions(compressed(hard, base)))
    assert all(compressed(hard, f) in changed and opt & f and not base & f for f in family)
    singleton = sum((1 << j) in changed for j in range(len(hard)))
    assert base.bit_count() <= singleton <= size
    s = stats["counts"]
    s.update(instances=1, queries=n, hidden=len(hard), worlds=len(alts),
             base=base.bit_count(), exhaustive=size, singleton=singleton,
             base_exact=int(base.bit_count() == size), singleton_exact=int(singleton == size),
             needs_more_than_singletons=int(size > singleton), stable=int(not diff),
             any_missing=int(any(x is None for x in truth)), extra_blocks=len(family))
    stats["offline"].update(op)
    for strategy in STRATEGIES:
        local = Counter()
        sim = Trace(p, b)
        answer, mask = online(sim, targets, local, strategy)
        assert set(positions(mask)) == sim.observed
        assert answer == truth and not base & ~mask and mask.bit_count() >= size
        observed = compressed(hard, mask)
        assert all(observed & d for d in diff)
        local["tight"] += int(mask.bit_count() == size)
        local["overhead"] += mask.bit_count()-size
        stats[strategy].update(local)
        if strategy == "relax" and original:
            trace = Trace(p, b)
            counters = Counter()
            assert adapt(trace, targets, "proof", "adaptive", counters) == truth
            assert trace.observed == sim.observed and counters["rounds"] == local["rounds"]
    if examples is not None:
        keys = [
            (size > singleton, "joint_flips"),
            (size > base.bit_count(), "beyond_proof"),
            (op["conflict_splits"] > 0, "incompatible"),
        ]
        for ok, label in keys:
            if ok and label not in examples[0]:
                examples[0][label] = dict(id=examples[1], k=k, origin=origin, targets=targets,
                    actual={i: b[i] for i in hard}, base=list(positions(base)), cert=list(positions(opt)),
                    blocks=[list(positions(z)) for z in family], exact=size, singleton=singleton,
                    counts=op)
    return size


def corpus(name):
    start = ns()
    by = {str(k): defaultdict(Counter) for k in (1, 4, 8, "all")}
    all_worlds = defaultdict(Counter)
    examples = {}
    sizes = Counter()
    for key, text, targets, _ in rows(name):
        p = Pending(split(text), TABLES)
        sizes[len(p.hidden)] += 1
        alts = list(worlds(p, p.resolve(), targets))
        for k in (1, 4, 8, "all"):
            audit_instance(p, targets, alts, 0, k, by[str(k)], (examples, key), original=True)
        # Every possible truth assignment is a separate problem with a
        # different reference proof. Search and online are run from scratch.
        for index in range(len(alts)):
            audit_instance(p, targets, alts, index, "all", all_worlds)
    if name in OLD:
        for k, stats in by.items():
            prior = OLD[name]["by"][k + "_proof"]
            assert stats["counts"]["exhaustive"] == prior["optimum"]
            assert stats["relax"]["refined"] == prior["adaptive"]
            assert stats["counts"]["queries"] == prior["qs"]
            assert stats["counts"]["instances"] == prior["docs"]
    print(name, by["all"]["counts"], by["all"]["offline"], by["all"]["defer"], flush=True)
    return dict(source=MODEL["train"] if name == "train" else OLD[name]["source"],
                hidden_histogram=sizes, by=by, all_worlds=all_worlds, examples=examples,
                validation_seconds=round((ns()-start)/1e9, 3))


def stress(items, hard, truth=(), goal="green"):
    text = ". ".join(items) + "."
    parts = split(text)
    assert len(parts) == len(items) and len(hard) == len(set(hard))
    assert all(0 <= i < len(parts)-1 for i in hard)
    values = {i: i in truth for i in range(len(parts)-1)}
    p = SimpleNamespace(ps=parts, hidden=tuple(hard),
                        init={i: v for i, v in values.items() if i not in hard})
    return p, values, (("bob", goal),)


def graph_case(nodes, edges):
    items = [w for attr in nodes for w in ("Bob", attr)]
    items.extend(f"{nodes[i]} {nodes[j]} green" for i, j in edges)
    return stress(items, list(range(0, 2*len(nodes), 2)))


def synthetic():
    fixed = {
        "same_cost_earlier_span": stress(["Bob", "red", "Bob red"], [0], goal="red"),
        "two_flips": stress(["Bob", "plain", "red", "Bob red"], [0, 1], goal="red"),
        "forced_span": stress(["plain", "Bob", "red", "plain"], [0, 1, 2], [1], "red"),
        "overlap": stress(["Bob red", "Gary", "red cold", "green red"], [0, 1, 2]),
        "triangle": graph_case(["red", "blue", "cold"], [(0, 1), (1, 2), (0, 2)]),
    }
    wanted = {"same_cost_earlier_span": 1, "two_flips": 1, "forced_span": 3, "overlap": 0, "triangle": 2}
    named = {}
    for key, (p, actual, targets) in fixed.items():
        alts = list(worlds(p, actual, targets))
        result = defaultdict(Counter)
        z = audit_instance(p, targets, alts, 0, "all", result, original=True)
        assert z == wanted[key]
        op = Counter()
        ref, base, mask, family = offline(Trace(p, actual), targets, op)
        named[key] = dict(parts=[s.text for s in p.ps], hard=p.hidden, actual=actual, targets=targets,
                          truth=ref, lower=list(positions(base)), minimum=list(positions(mask)),
                          blocks=[list(positions(e)) for e in family], stats=result)
    graph_totals = defaultdict(Counter)
    nodes = "red blue cold kind big young".split()
    rng = random.Random(SEED + 33)
    cases = []
    for i in range(45):
        n = 3 + i % 4
        edges = [e for e in combinations(range(n), 2) if rng.random() < (0.25, 0.5, 0.75)[i % 3]]
        if not edges:
            edges = [(0, n-1)]
        p, actual, targets = graph_case(nodes[:n], edges)
        alts = list(worlds(p, actual, targets))
        for origin in range(len(alts)):
            z = audit_instance(p, targets, alts, origin, "all", graph_totals)
            if not origin:
                # Each antecedent vertex is enabled by exactly one JOIN.
                # The all-SPLIT assignment requires a minimum vertex cover.
                opt = min(sum(mask) for mask in (
                    tuple((v >> j) & 1 for j in range(n)) for v in range(1 << n))
                    if all(mask[a] or mask[b] for a, b in edges))
                assert opt == z
                cases.append(dict(vertices=n, edges=edges, minimum=z))
    # Check transversal solver independently on non-graph hyperedges.
    for index in range(1000):
        n = rng.randrange(1, 10)
        family = [rng.randrange(1, 1 << n) for _ in range(rng.randrange(0, 15))]
        cover = hit_min(family, Counter())
        assert cover.bit_count() == cert(family, n) and all(cover & e for e in family)
    return dict(named=named, graph_cases=cases, graph_all_worlds=graph_totals, random_hypergraphs=1000)


def scale_case(kind, count):
    if kind == "irrelevant":
        items = ["Bob red", "Gary", "red cold", "green red"] + ["Harry", "kind"]*(count-1)
        return stress(items, [2] + list(range(4, len(items), 2)))
    if kind == "earlier":
        items = ["Bob", "red"]*count + ["Bob red"]
        return stress(items, list(range(0, 2*count, 2)), goal="red")
    if kind == "conflicts":
        # Neither a split nor a join furnishes both the intermediate fact
        # and the rule that needs it. Distractor rules share the same goal.
        words = "blue kind big rough young nice cold round".split()[:count]
        items = ["Bob red"] + [w for v in words for w in (f"red {v}", "green red")]
        return stress(items, list(range(1, len(items), 2)))
    raise ValueError(kind)


def scaling():
    result = defaultdict(list)
    for kind, sizes in [
        ("irrelevant", (2, 4, 8, 12, 20, 40, 80)),
        ("earlier", (2, 4, 8, 12, 20, 40, 80)),
        ("conflicts", (1, 2, 3, 4, 5, 6, 7, 8)),
    ]:
        for n in sizes:
            p, actual, targets = scale_case(kind, n)
            op = Counter()
            vals = []
            for repeat in range(6):
                op.clear()
                t = ns()
                answer, base, mask, family = offline(Trace(p, actual), targets, op)
                if repeat:
                    vals.append((ns()-t)/1e6)
            assert not base and mask.bit_count() == (n if kind == "earlier" else 0)
            entry = dict(bits=n, possible=1 << n, minimum=mask.bit_count(),
                         algorithm=op, median_ms=round(median(vals), 5), samples_ms=vals)
            if n <= 12:
                t = ns()
                alt = list(worlds(p, actual, targets))
                diff = [i for i, (_, x) in enumerate(alt) if x != answer]
                assert cert(diff, n) == mask.bit_count()
                entry["oracle_once_ms"] = round((ns()-t)/1e6, 5)
            result[kind].append(entry)
    return result


def timed_call(method, text, qs):
    p = Pending(split(text), TABLES)
    targets = tuple(query(q)[:2] for q in qs)
    if method == "complete":
        return forest(lattice(p.ps, p.resolve()), targets), len(p.hidden)
    if method == "parent":
        op = Counter()
        return adapt(p, targets, "proof", "adaptive", op), op["refined"]
    if method == "exhaustive":
        iterator = worlds(p, p.resolve(), targets, False)
        _, truth = next(iterator)
        changed = [i for i, (_, outcome) in enumerate(iterator, 1) if outcome != truth]
        return truth, cert(changed, len(p.hidden))
    if method == "certificate":
        truth, _, mask, _ = offline(p, targets)
        return truth, mask.bit_count()
    truth, mask = online(p, targets, strategy=method)
    return truth, mask.bit_count()


def timings():
    out = {}
    rng = random.Random(SEED + 8)
    data = [(text, questions) for _, text, _, questions in rows("test")]
    for k in [1, "all"]:
        docs = [(t, q if k == "all" else q[:k]) for t, q in data]
        samples = defaultdict(list)
        order = ["complete", "parent", *STRATEGIES, "certificate", "exhaustive"]
        truth = None
        seen = {}
        for rep in range(6):
            rng.shuffle(order)
            for method in order:
                t = ns()
                replies = [timed_call(method, text, qs) for text, qs in docs]
                dt = (ns()-t)/1e6
                answers, counts = zip(*replies)
                if truth is None:
                    truth = answers
                assert answers == truth
                assert seen.setdefault(method, counts) == counts
                if rep:
                    samples[method].append(round(dt, 4))
        assert seen["relax"] == seen["parent"] and seen["certificate"] == seen["exhaustive"]
        out[str(k)] = {m: dict(median_ms=median(v), samples_ms=v, count=sum(seen[m]))
                       for m, v in samples.items()}
        print(k, {m: x["median_ms"] for m, x in out[str(k)].items()}, flush=True)
    return out


def main():
    assert __debug__
    expected = OLD["files"]
    for f, ref in expected.items():
        assert digest(HERE / f) == ref
    files = list(expected) + ["ambiguity_results.json", "ambcert_logic.py",
                               "ambcert_check.py", "proofext_fetch.py", "resource_run.py"]
    result = dict(seed=SEED, python=platform.python_version(),
                  sha256={f: digest(HERE/f) for f in files},
                  contract="Post-test diagnostics. All targets use ordered proof trees. Hidden boundary values independent. No gold scoring or model inference. One unit per refinement. Timings include fresh text/query parsing.")
    result["synthetic"] = synthetic()
    result["scaling"] = scaling()
    print("synthetic complete", flush=True)
    for name in ["dev", "test", "train"]:
        result[name] = corpus(name)
    result["timings"] = timings()
    (HERE / "ambcert_results.json").write_text(json.dumps(result, indent=1)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()
