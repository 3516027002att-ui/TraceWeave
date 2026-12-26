"""Small independent tests for projected signed Horn equivalence, using no data files.

Run: python -B projected_theory_check.py
The only input file read is this script for its digest. One CPU, avoiding core 19.
"""
import os
import sys
import hashlib
import json
from collections import Counter
from itertools import combinations, product, permutations
from pathlib import Path
from random import Random

if not __debug__:
    raise RuntimeError("Run without -O to keep all checks active.")


def limit_cpu():
    if sys.platform == "win32":
        import ctypes as ct
        k = ct.WinDLL("kernel32", use_last_error=True)
        k.GetCurrentProcess.restype = ct.c_void_p
        proc = k.GetCurrentProcess()
        mask, system = ct.c_size_t(), ct.c_size_t()
        if not k.GetProcessAffinityMask(ct.c_void_p(proc), ct.byref(mask), ct.byref(system)):
            raise ct.WinError(ct.get_last_error())
        valid = mask.value & ~(1 << 19)
        if not valid:
            raise RuntimeError("No permitted CPU other than CPU 19")
        chosen = 8 if valid & 8 else valid & -valid
        if not k.SetProcessAffinityMask(ct.c_void_p(proc), ct.c_size_t(chosen)):
            raise ct.WinError(ct.get_last_error())
        return chosen.bit_length() - 1
    if hasattr(os, "sched_getaffinity"):
        cpu = min(os.sched_getaffinity(0) - {19})
        os.sched_setaffinity(0, {cpu})
        return cpu
    return None


def subsets(items):
    values = sorted(items)
    for size in range(len(values) + 1):
        for part in combinations(values, size):
            yield frozenset(part)


def rule(h, *body):
    return frozenset(body), h


def closure(rules, facts):
    known = set(facts)
    while True:
        added = {h for body, h in rules if body <= known} - known
        if not added:
            return known
        known.update(added)


def ok(s):
    return not any(-x in s for x in s)


def program(groups, z):
    return [r for group in groups for r in group[z & max(group)]]


def local(groups, k):
    return [{a: option for a, option in group.items() if not a & k} for group in groups]


def ancestors(groups, q):
    reached = {q}
    while True:
        more = {x for g in groups for rules in g.values() for b, h in rules
                if h in reached for x in b} - reached
        if not more:
            return reached
        reached.update(more)


def groups_inside(groups, nodes):
    return [{a: [(b, h) for b, h in rules if h in nodes]
             for a, rules in g.items()} for g in groups]


def lost(groups, nodes, facts, q, counts):
    # Complete T can include atoms not derivable in the chosen world.
    for extra in subsets(nodes - facts - {q}):
        t = facts | extra
        counts["candidate_closed_sets"] += 1
        z = 0
        for group in groups:
            possible = next((a for a, rules in group.items()
                             if all(h in t or not b <= t for b, h in rules)), None)
            if possible is None:
                break
            z |= possible
        else:
            return z
    return None


def gained(groups, nodes, facts, q, counts):
    free = sorted(nodes - facts - {q})
    # A proof in one world has an order; a cycle cannot justify itself.
    for n in range(len(free) + 1):
        for prefix in permutations(free, n):
            counts["candidate_proof_orders"] += 1
            sequence = prefix + (q,)
            before = {a: (facts | set(sequence[:i]), 1 << i)
                      for i, a in enumerate(sequence)}
            cover = {0: 0}
            for group in groups:
                options = {}
                for x, rules in group.items():
                    steps = 0
                    for body, head in rules:
                        if head in before and body <= before[head][0]:
                            steps |= before[head][1]
                    options.setdefault(steps, x)
                cover = {s | t: u | v for s, u in cover.items()
                         for t, v in options.items()}
            if (1 << len(sequence)) - 1 in cover:
                return cover[(1 << len(sequence)) - 1]
    return None


def projected(groups, allowed, q, k, counts):
    """Minimum fact count for each direction; recheck witnesses on full programs."""
    p = program(groups, 0)
    choices = local(groups, k)
    cone = ancestors(choices, q)
    inside = groups_inside(choices, cone)
    fixed = [r for group in choices if len(group) == 1 for r in group[0]]
    possible = (allowed & cone) - {q} - closure(fixed, ())
    counts["one_target_jobs"] += 1
    counts["smaller_domains"] += int(len(possible) < len(allowed - {q}))
    best = {}
    for e in subsets(possible):
        if not ok(e):
            continue
        counts["projected_inputs"] += 1
        original = closure(p, e)
        if not ok(original):
            counts["incompatible_projected_inputs"] += 1
            if ok(original & cone):
                counts["conflicts_outside_cone"] += 1
            continue
        direction = "loss" if q in original else "gain"
        if direction in best:
            continue
        search = lost if direction == "loss" else gained
        z = search(inside, cone, e, q, counts)
        if z is not None:
            assert z and not z & k
            edited = closure(program(groups, z), e)
            assert (q in original) != (q in edited)
            counts["replayed_" + direction] += 1
            best[direction] = len(e)
    return best


def minimal(items):
    out = []
    for e in sorted(set(items), key=len):
        if not any(a <= e for a in out):
            out.append(e)
    return frozenset(out)


def supports(rules, allowed, nodes):
    # Kleene iteration by exact minimal sets of input facts, independently of DP.
    acc = {a: frozenset([frozenset([a])]) if a in allowed else frozenset()
           for a in nodes}
    while True:
        rows = {a: set(ss) for a, ss in acc.items()}
        for b, h in rules:
            for combo in product(*(acc[a] for a in b)):
                rows[h].add(frozenset().union(*combo))
        new = {a: minimal(ss) for a, ss in rows.items()}
        if new == acc:
            return acc
        acc = new


def random_graph(rng, m):
    n = 0
    groups = []
    for j in range(rng.randint(3, 6)):
        arity = rng.randrange(3)
        width = min(rng.choice([0, 0, 0, 1, 1, 2]), 3 - n, arity + 1)
        slots = {v: 1 << (n + i) for i, v in
                 enumerate(rng.sample(range(arity + 1), width))}
        group = {v << n: [] for v in range(1 << width)}
        n += width
        signs = [rng.choice([-1, 1]) for _ in range(arity + 1)]
        for _ in range(rng.choice([1, 1, 2])):
            base = [sign * rng.randint(1, m) for sign in signs]
            for z, rows in group.items():
                rows.append(rule(*[-a if z & slots.get(i, 0) else a
                                   for i, a in enumerate(base)]))
        groups.append(group)
    return groups, n



class BDD:
    """Small ordered BDD. Variables encode source edits first, then signed input facts."""
    def __init__(self):
        self.pool = [(10**9, 0, 0), (10**9, 1, 1)]
        self.unique = {}
        self.memo = {}

    def make(self, var, lo, hi):
        if lo == hi:
            return lo
        key = (var, lo, hi)
        if key not in self.unique:
            self.unique[key] = len(self.pool)
            self.pool.append(key)
        return self.unique[key]

    def op(self, tag, a, b):
        if b < a:
            a, b = b, a
        if tag == "&":
            if a == 0 or a == b:
                return a
            if a == 1:
                return b
        if tag == "|":
            if a == 0 or a == b:
                return b
            if a == 1:
                return 1
        if tag == "^":
            if a == b:
                return 0
            if a == 0:
                return b
        key = (tag, a, b)
        if key not in self.memo:
            va, al, ah = self.pool[a]
            vb, bl, bh = self.pool[b]
            if va < vb:
                bl = bh = b
            if vb < va:
                al = ah = a
            self.memo[key] = self.make(min(va, vb), self.op(tag, al, bl),
                                       self.op(tag, ah, bh))
        return self.memo[key]

    def min_inputs(self, node, n, z, memo):
        # Condition edit variables on z; existentially minimize the number of facts.
        if node <= 1:
            return 0 if node else 10**9
        if node not in memo:
            v, lo, hi = self.pool[node]
            if v < n:
                memo[node] = self.min_inputs(hi if z & (1 << v) else lo, n, z, memo)
            else:
                memo[node] = min(self.min_inputs(lo, n, z, memo),
                                 1 + self.min_inputs(hi, n, z, memo))
        return memo[node]


def symbolic_closure(manager, nodes, atom_bdds, guarded):
    acc = {h: atom_bdds.get(h, 0) for h in nodes}
    for _ in range(len(nodes)):
        nxt = acc.copy()
        for guard, b, h in guarded:
            if h in nodes:
                value = guard
                for a in b:
                    value = manager.op("&", value, acc[a])
                nxt[h] = manager.op("|", value, nxt[h])
        if nxt == acc:
            break
        acc = nxt
    return acc


def verify_bdd(groups, n, writable, goal, sizes, counts):
    p = program(groups, 0)
    cone = ancestors(groups, goal)
    relevant = (writable & cone) - {goal}
    upper = closure(p, relevant)
    conflict = {a for a in upper if -a in upper}
    checks = set()
    for a in conflict:
        checks |= ancestors([{0: p}], a)
    counts["bdd_no_possible_conflict"] += int(not checks)
    bdd = BDD()
    inputs = {a: bdd.make(n + i, 0, 1) for i, a in enumerate(sorted(relevant))}
    edited = []
    for group in groups:
        for x, rows in group.items():
            guard = 1
            for i in range(n):
                if max(group) & (1 << i):
                    pos = int(bool(x & (1 << i)))
                    guard = bdd.op("&", guard, bdd.make(i, 1 - pos, pos))
            edited.extend((guard, b, h) for b, h in rows)
    ref = symbolic_closure(bdd, cone | checks, inputs, [(1, b, h) for b, h in p])
    var = symbolic_closure(bdd, cone, inputs, edited)
    bad = 0
    for a in sorted(conflict):
        if a > 0:
            bad = bdd.op("|", bad, bdd.op("&", ref[a], ref[-a]))
    allowed = bdd.op("^", bad, 1)
    for kind, a, b in [("loss", ref[goal], var[goal]), ("gain", var[goal], ref[goal])]:
        root = bdd.op("&", allowed, bdd.op("&", a, bdd.op("^", b, 1)))
        for z in range(1 << n):
            size = bdd.min_inputs(root, n, z, {})
            assert size == sizes.get((z, goal, kind), 10**9)
            counts["bdd_minima_checked"] += 1
    counts["bdd_jobs"] += 1
    counts["bdd_largest_pool_including_terminals"] = max(
        counts["bdd_largest_pool_including_terminals"], len(bdd.pool))



def random_checks(num=144, seed=87132):
    counts = Counter()
    rng = Random(seed)
    for i in range(num):
        m = 4 if i % 4 == 0 else 3
        all_nodes = set(range(-m, m + 1)) - {0}
        groups, n = random_graph(rng, m)
        writable = (all_nodes if i % 3 else
                    {v for v in sorted(all_nodes) if rng.randrange(2)})
        q = rng.randrange(1, m + 1)
        goals = [q, -q]
        counts["graphs"] += 1
        counts["limited_alphabet_graphs"] += int(writable != all_nodes)
        counts["shared_switch_graphs"] += int(
            any(len(g) > 1 and len(g[0]) > 1 for g in groups))
        counts["two_edit_source_graphs"] += int(any(len(g) == 4 for g in groups))
        worlds = [program(groups, z) for z in range(1 << n)]
        inputs = list(subsets(writable))
        original = [closure(worlds[0], e) for e in inputs]
        counts["vacuous_graphs"] += int(not ok(original[0]))
        counts["all_inputs"] += len(inputs)
        counts["all_allowed"] += sum(map(ok, original))
        sizes = {}
        for z, pz in enumerate(worlds):
            current = [closure(pz, e) for e in inputs]
            counts["world_input_pairs"] += len(inputs)
            ss = supports(pz, writable, all_nodes)
            for h in goals:
                # Compare even on conflicting inputs. Compatibility is a separate filter.
                assert ss[h] == minimal(e for e, s in zip(inputs, current) if h in s)
                counts["support_families"] += 1
                counts["support_terms"] += len(ss[h])
                for e, po, p1 in zip(inputs, original, current):
                    if ok(po) and (h in po) != (h in p1):
                        kind = "loss" if h in po else "gain"
                        sizes.setdefault((z, h, kind), len(e))
                for kind, source, other in [("loss", worlds[0], pz), ("gain", pz, worlds[0])]:
                    proof_sets = ss[h] if kind == "gain" else supports(source, writable, all_nodes)[h]
                    size = min((len(e) for e in proof_sets if ok(closure(worlds[0], e))
                                and h not in closure(other, e)), default=None)
                    assert sizes.get((z, h, kind)) == size
        for h in goals:
            verify_bdd(groups, n, writable, h, sizes, counts)
        for k in range(1 << n):
            for h in goals:
                truth = {}
                for (z, g, kind), size in sizes.items():
                    if not k & z and g == h:
                        truth[kind] = min(size, truth.get(kind, size))
                found = projected(groups, writable, h, k, counts)
                assert found == truth, (groups, writable, k, h, found, truth)
                counts["direction_minima_checked"] += 2
                counts["unsafe_signed_jobs"] += bool(truth)
    return {"seed": seed, **dict(sorted(counts.items()))}


def seen(q, s):
    return (q in s, -q in s)


def examples():
    a, x, b, q = 1, 2, 3, 4
    fixed = rule(q, x, b)
    p = [rule(x, a), fixed]
    v = [rule(x, -a), fixed]
    samples = {frozenset()} | {body for body, _ in p + v}
    assert all(ok(closure(p, e)) and seen(q, closure(p, e)) == seen(q, closure(v, e))
               for e in samples)
    sep = minimal(e for e in subsets(set(range(-4, 5)) - {0})
                  if ok(closure(p, e)) and seen(q, closure(p, e)) != seen(q, closure(v, e)))
    assert sep == {frozenset([a, b]), frozenset([-a, b])}
    # Checking just the query cone would admit a as an illegal counterexample.
    t = 5
    p2 = [rule(q, a), rule(t, a), rule(-t, a)]
    v2 = [rule(-q, a), *p2[1:]]
    assert not ok(closure(p2, [a])) and ok(closure(p2, [a]) - {t, -t})
    assert all(not ok(closure(p2, e)) or seen(q, closure(p2, e)) == seen(q, closure(v2, e))
               for e in subsets({q, -q, a, -a, t, -t}))
    # Opposite polarity of an unobserved atom need not be in the reduced world.
    outside_conflict = closure([rule(-x, a), rule(x, a)], [a])
    assert not ok(outside_conflict) and seen(q, outside_conflict) == (False, False)
    # Merging exclusive worlds invents a proof; either version has only one premise.
    two = [[rule(a), rule(q, a, -a)], [rule(-a), rule(q, a, -a)]]
    assert all(q not in closure(w, []) for w in two)
    assert q in closure(two[0] + two[1], [])
    # Relevance must include variant antecedents even if absent in the original.
    assert q not in closure([rule(q, a)], [-a]) and q in closure([rule(q, -a)], [-a])
    # An edit can change an answer even though every rule body is tested.
    short = [rule(a), rule(q, a, b)]
    altered = [rule(-a), rule(q, a, b)]
    assert seen(q, closure(short, [])) == seen(q, closure(altered, []))
    assert q in closure(short, [b]) and q not in closure(altered, [b])
    return {"tested_bodies_and_empty": len(samples), "minimal_separators": sorted(map(sorted, sep)),
            "conflict_outside_cone": True, "cross_world_proof_rejected": True,
            "single_fact_edit_separator_size": 1}


def symbolic_inputs(m):
    # One bit for each of the 3^m inputs with no *explicit* conflicting pair.
    # All other inputs are inadmissible by extensiveness of closure.
    size = 3 ** m
    full = (1 << size) - 1
    cols = {}
    for i in range(1, m + 1):
        span = 3 ** (i - 1)
        block = ((1 << span) - 1) << span
        # Repeat using doubling in base 3, avoiding quadratic big-integer division.
        for _ in range(m - i):
            block = block | (block << (3 * span)) | (block << (6 * span))
            span *= 3
        cols[i] = block
        cols[-i] = block << 3 ** (i - 1)
        assert cols[i].bit_count() == size // 3 and not cols[i] & cols[-i]
    return cols, full


def bit_closure(rules, cols, full):
    ans = cols.copy()
    while True:
        before = ans.copy()
        for body, h in rules:
            value = full
            for atom in body:
                value &= before[atom]
            ans[h] |= value
        if ans == before:
            return ans


def bit_compatibility(ans, full):
    for h in ans:
        if h > 0:
            full &= ~(ans[h] & ans[-h])
    return full


def budget_reduction():
    # One existential x and one universal y; psi encodes a table, goal is
    # exists x forall y NOT psi.  Only the pair of p-markers can be edited.
    a, pos, neg, trigger, x, y, start = range(1, 8)
    summary = Counter()
    for table in range(16):
        psi = lambda u, v: (table >> (2 * u + v)) & 1
        clauses = [(x, -x)] + [(-x if u else x, -y if v else y)
                                for u, v in product(range(2), repeat=2) if not psi(u, v)]
        q = start + len(clauses)
        fixed = [rule(a), rule(q, trigger, pos), rule(q, trigger, neg),
                 rule(start, pos, -x), rule(start, neg, x)]
        for step, clause in enumerate(clauses):
            fixed.extend(rule(start + step + 1, start + step, lit) for lit in clause)
        inputs, full = symbolic_inputs(q)
        failed = set()
        for z in range(4):
            world = fixed + [rule(pos, -a if z & 1 else a), rule(neg, -a if z & 2 else a)]
            model = bit_closure(world, inputs, full)
            if z == 0:
                base = model
                allowed = bit_compatibility(base, full)
                summary["consistent_original_inputs"] += allowed.bit_count()
            assert all(not (allowed & model[h] & ~base[h]) for h in model)
            if any(allowed & (base[h] ^ model[h]) for h in [q, -q]):
                failed.add(z)
            summary["world_input_pairs"] += full.bit_length()
            summary["allowed_pairs"] += allowed.bit_count()
        safe = {k for k in range(4) if all(k & z for z in failed)}
        expected = {3} | {1 if u else 2 for u in (0, 1)
                          if all(not psi(u, v) for v in (0, 1))}
        assert safe == expected
        summary["yes_tables"] += bool(safe - {3})
        summary["tables"] += 1
        summary["protection_sets"] += 4
    return dict(summary)


def growing_family():
    results = []
    for m in [1, 2, 3, 4, 5]:
        a, start, q = 1, m + 2, 2 * m + 2
        p = [rule(a), rule(start, a)]
        p += [rule(start + j, start + j - 1, j + 1) for j in range(1, m + 1)]
        v = [p[0], rule(start, -a), *p[2:]]
        inputs, full = symbolic_inputs(q)
        base = bit_closure(p, inputs, full)
        variant = bit_closure(v, inputs, full)
        allowed = bit_compatibility(base, full)
        diff = allowed & ((base[q] ^ variant[q]) | (base[-q] ^ variant[-q]))
        assert diff
        for j in range(2, m + 2):
            assert not diff & ~inputs[j]
        e = frozenset(range(2, m + 2))
        assert ok(closure(p, e)) and q in closure(p, e) and q not in closure(v, e)
        results.append({"m": m, "explicitly_consistent_inputs": full.bit_length(),
                        "allowed": allowed.bit_count(), "separating": diff.bit_count(),
                        "shortest": len(e)})
    return results


def main():
    cpu = limit_cpu()
    result = {"source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "cpu_index": cpu, "examples": examples(), "random": random_checks(),
              "chain": growing_family(), "budget": budget_reduction()}
    report = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    Path(__file__).with_suffix(".json").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()

