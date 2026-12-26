"""Optional necessary-literal propagation when the relaxed optimum conflicts.

All code here is independent of the original scripts' output hashes. This file
compares exact separators given the same actual proof and its mandatory mask.
"""
from collections import Counter, defaultdict
from statistics import median
from time import perf_counter_ns as ns
import json
import random

from ambcert_logic import Alternatives, encode, hit_min, reduce_sets, positions
from ambcert_check import (HERE, TABLES, SEED, rows, split, Pending, Trace, offline,
                           worlds, scale_case, stress, oracle, cert, compressed, digest)


def possible_rules(space, edges, targets):
    """Filter rule roots with no compatible derivation even after abstraction.

    For each subject and attribute, bottom means no derivation yet. Otherwise
    the two masks are necessary JOIN/SPLIT literals. Additional alternatives
    can only delete literals, so every loop is finite, including with cycles.
    """
    persons = sorted(set(x for x, _ in targets))
    rows = {name: {} for name in persons}
    rules, alive = [], set()
    for span, kind, name, attrs, _ in edges:
        on, off = space.masks[span]
        if kind == "rule":
            rules.append((span, name, tuple(sorted(attrs)), on, off))
        elif name in rows:
            row = rows[name]
            for attr in attrs:
                a, b = row.get(attr, (on, off))
                row[attr] = a & on, b & off
    for row in rows.values():
        changed = True
        while changed:
            changed = False
            for span, head, attrs, on, off in rules:
                space.op["support_checks"] += 1
                for attr in attrs:
                    if attr not in row:
                        break
                    a, b = row[attr]
                    on |= a
                    off |= b
                    if on & off:
                        break
                else:
                    alive.add(span)
                    if head in row:
                        a, b = row[head]
                        on &= a
                        off &= b
                        if (on, off) == (a, b):
                            continue
                    row[head] = on, off
                    changed = True
                    space.op["support_updates"] += 1
    return alive


class Pruned(Alternatives):
    def relax(self, edges, targets):
        answer = super().relax(edges, targets)
        conflict_paths = []
        for proof in answer:
            on, off = self.conditions(proof)
            if on & off:
                conflict_paths.append(proof[1])
        if not conflict_paths:
            return answer
        self.op["propagations"] += 1
        alive = possible_rules(self, edges, targets)
        deleted = {s for s, k, *_ in edges if k == "rule" and s not in alive}
        if any(s in deleted for path in conflict_paths for s in path):
            self.op["rule_removals"] += len(deleted)
            return super().relax([e for e in edges if e[0] not in deleted], targets)
        return answer


def minimum(p, actual, targets, truth, base, op):
    """Same exact cover loop, but the full truth and compulsory mask are inputs."""
    hard = sum(1 << i for i in p.hidden)
    chosen = base
    blocks = []
    if chosen == hard:
        return chosen
    space = Pruned(p.ps, p.init, op)
    want = encode(actual)
    while chosen != hard:
        op["separations"] += 1
        new = space.separate(targets, truth, chosen, want)
        if not new:
            break
        blocks = reduce_sets([*blocks, *new])
        chosen = base | hit_min(blocks, op)
    return chosen


def verify(name):
    totals = defaultdict(Counter)
    for _, text, qs, _ in rows(name):
        p = Pending(split(text), TABLES)
        actual = p.resolve()
        alt = list(worlds(p, actual, qs))
        for k in (1, 4, 8, "all"):
            n = len(qs) if k == "all" else k
            stat = totals[str(k)]
            ref, base, opt, _ = offline(Trace(p, actual), qs[:n])
            assert ref == alt[0][1][:n]
            candidate = minimum(p, actual, qs[:n], ref, base, stat)
            changed = [j for j, (_, truth) in enumerate(alt) if truth[:n] != ref]
            assert candidate.bit_count() == opt.bit_count() == cert(changed, len(p.hidden))
            assert all(j & compressed(p.hidden, candidate) for j in changed)
            stat["proved_minimum"] += candidate.bit_count()
            stat["cases"] += 1
    return totals


def experiment():
    exp = defaultdict(list)
    # Reuse the three stress suites untouched. General mixed disjunctions
    # with lost correlations are tested separately by test_constructed.
    for k in ("irrelevant", "earlier", "conflicts"):
        for n in ((2, 4, 8, 20, 80) if k != "conflicts" else range(1, 9)):
            p, actual, qs = scale_case(k, n)
            ref = oracle(p.ps, actual, qs)
            op = Counter()
            times = []
            for repeat in range(6):
                op.clear()
                start = ns()
                chosen = minimum(p, actual, qs, ref, 0, op)
                elapsed = ns()-start
                if repeat:
                    times.append(round(elapsed/1e6, 5))
            assert chosen.bit_count() == (n if k == "earlier" else 0)
            exp[k].append(dict(bits=n, counts=dict(op), minimum=chosen.bit_count(),
                               samples_ms=times, median_ms=median(times)))
    return exp


def test_constructed():
    rng = random.Random(SEED + 822)
    stats = Counter()
    missed = None
    choices = ["Bob", "Bob red", "Bob blue", "Gary", "red", "blue", "green", "cold",
               "red blue", "red cold", "blue cold", "cold green", "blue green",
               "green red", "red green", "blue cold green", "kind red", "blue kind"]
    for i in range(600):
        n = rng.randrange(4, 9)
        seq = ["Bob red"] + rng.choices(choices, k=n-1)
        hard = sorted(rng.sample(range(n-1), min(n-1, rng.randrange(1, 5))))
        p, actual, qs = stress(seq, hard, rng.choices(hard, k=2))
        alt = list(worlds(p, actual, qs))
        space = Pruned(p.ps, p.init, stats)
        prediction = space.feasible_min(space.edges, qs)
        expected = min((ref[0] for _, ref in alt if ref[0] is not None), default=None)
        assert (expected,) == prediction
        for j, (b, ref) in enumerate(alt):
            truth, base, _, _ = offline(Trace(p, b), qs)
            assert truth == ref
            op = Counter()
            z = minimum(p, b, qs, truth, base, op)
            diff = [i ^ j for i, (_, other) in enumerate(alt) if other != ref]
            assert z.bit_count() == cert(diff, len(hard))
            assert all(k & compressed(p.hidden, z) for k in diff)
            stats.update(op)
            stats["worlds"] += 1
            if not missed and op["conflict_splits"]:
                missed = dict(seq=seq, hidden=hard, truth=b, answer=ref, search=op)
    return dict(cases=600, stats=stats, remaining_conflict=missed)


def main():
    assert __debug__
    prior = json.loads((HERE / "ambcert_results.json").read_bytes())
    assert all(digest(HERE/k) == v for k, v in prior["sha256"].items())
    out = dict(files={k: digest(HERE/k) for k in ["ambcert_prune.py", "ambcert_results.json"]},
               scale=experiment(), synthetic=test_constructed())
    print("synthetic", out["synthetic"], flush=True)
    for name in ("dev", "test", "train"):
        out[name] = verify(name)
        for k, record in out[name].items():
            assert record["proved_minimum"] == prior[name]["by"][k]["counts"]["exhaustive"]
        print(name, out[name]["all"], flush=True)
    (HERE / "ambcert_prune.json").write_text(json.dumps(out, indent=1)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()
