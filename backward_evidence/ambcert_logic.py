"""Boundary certificates for canonical, source-labelled positive Horn proofs.

Only the symbolic independence model of ambiguity_logic.Pending is considered.
All masks refer to original fragment boundary positions, not packed indices.
The solver never iterates over total bit assignments.
"""
from collections import Counter
from functools import lru_cache

from ambiguity_logic import forest, lattice


def positions(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def encode(known):
    return sum(1 << i for i, value in known.items() if value)


def reduce_sets(edges):
    """Ignore repeated constraints and supersets."""
    keep = []
    for edge in sorted(set(edges), key=lambda x: (x.bit_count(), x)):
        assert edge
        if not any((old & edge) == old for old in keep):
            keep.append(edge)
    return tuple(keep)


def hit_min(edges, op):
    """Exact minimum transversal. Singletons, packing bound, then branching."""
    @lru_cache(maxsize=None)
    def solve(family):
        op["hit_nodes"] += 1
        forced = 0
        for edge in family:
            if edge & (edge - 1):
                break
            forced |= edge
        if forced:
            rest = tuple(e for e in family if not (e & forced))
            return forced | (solve(rest) if rest else 0)
        if not family:
            return 0
        # A greedy maximal disjoint subfamily lower bounds any cover.
        occupied = lower = 0
        for e in family:
            if not occupied & e:
                occupied |= e
                lower += 1
        freq = Counter(i for e in family for i in positions(e))
        order = sorted(positions(family[0]), key=lambda i: (-freq[i], i))
        best = None
        for i in order:
            bit = 1 << i
            rest = tuple(e for e in family if not e & bit)
            trial = bit | (solve(rest) if rest else 0)
            if best is None or trial.bit_count() < best.bit_count():
                best = trial
                if best.bit_count() == lower:
                    break
        return best

    return solve(reduce_sets(edges))


def better(path, other):
    return path is not None and (other is None or path < other)


class Alternatives:
    """Compile segmentation literals only once per document.

    A proof that cannot assign a boundary consistently is split only on
    a conflicting bit. The two branches cover all feasible improvements.
    """
    def __init__(self, parts, fixed, op):
        self.op = op
        self.edges = lattice(parts, fixed)
        self.masks = {}
        for span, _, _, _, cond in self.edges:
            pos = sum(1 << i for i, v in cond if v)
            neg = sum(1 << i for i, v in cond if not v)
            assert not pos & neg
            self.masks[span] = pos, neg
        op["initial_units"] += len(self.edges)

    def compatible(self, edges, mask, values):
        if not mask:
            return edges
        zero, one = mask & ~values, mask & values
        return [e for e in edges if not (self.masks[e[0]][0] & zero or self.masks[e[0]][1] & one)]

    def conditions(self, path):
        pos = neg = 0
        if path:
            for span in path[1]:
                on, off = self.masks[span]
                pos |= on
                neg |= off
        return pos, neg

    def relax(self, edges, targets):
        self.op["forests"] += 1
        self.op["forest_units"] += len(edges)
        return forest(edges, targets)

    def separate(self, targets, truth, selected, actual):
        """Find feasible better trees, returning only their disagreeing bits.

        A search decision not required by the final proof must not be
        included in the witness. Each returned set is itself a sufficient
        flip relative to actual to invalidate at least one target.
        """
        def search(edges, qs, incumbent):
            candidates = self.relax(edges, qs)
            blockers = []
            conflict = 0
            unchecked, thresholds = [], []
            for q, bound, candidate in zip(qs, incumbent, candidates):
                if not better(candidate, bound):
                    continue
                pos, neg = self.conditions(candidate)
                if pos & neg:
                    conflict |= pos & neg
                    unchecked.append(q)
                    thresholds.append(bound)
                else:
                    flips = (pos & ~actual) | (neg & actual)
                    assert flips and not (flips & selected)
                    blockers.append(flips)
            if blockers or not conflict:
                return blockers
            self.op["conflict_splits"] += 1
            bit = conflict & -conflict
            for val in (actual, ~actual):
                found = search(self.compatible(edges, bit, val), unchecked, thresholds)
                if found:
                    return found
            return []

        return search(self.compatible(self.edges, selected, actual), targets, truth)

    def feasible_min(self, edges, targets, optimistic=None):
        """Optimistic feasible minimum for each target, separately.

        Unlike a posteriori separation, no unrevealed value is accessible.
        Different targets may attain their optimistic minima in different
        segmentations. A target is final only when its own literals are known.
        """
        if optimistic is None:
            optimistic = self.relax(edges, targets)
        failures = []
        conflict = 0
        for j, proof in enumerate(optimistic):
            pos, neg = self.conditions(proof)
            if pos & neg:
                failures.append(j)
                conflict |= pos & neg
        if not conflict:
            return optimistic
        self.op["conflict_splits"] += 1
        bit = conflict & -conflict
        qs = [targets[j] for j in failures]
        a, b = [self.feasible_min(self.compatible(edges, bit, val), qs) for val in (0, bit)]
        result = list(optimistic)
        for j, left, right in zip(failures, a, b):
            result[j] = left if better(left, right) else right
        return tuple(result)


def offline(pending, targets, op=None, seed_truth=None):
    """Minimum certificate at a known actual assignment, never an online budget."""
    if op is None:
        op = Counter()
    resolved = pending.resolve()
    if seed_truth is None:
        edges = lattice(pending.ps, resolved)
        truth = forest(edges, targets)
        op["reference_forests"] += 1
        op["reference_units"] += len(edges)
    else:
        truth = seed_truth
    if not pending.hidden:
        return truth, 0, 0, ()
    hard = sum(1 << i for i in pending.hidden)
    # A positive tree uniquely requires its interior joins and endpoint
    # splits. No full alternative lattice needed to obtain this lower bound.
    base = 0
    for path in truth:
        if path:
            for a, b in path[1]:
                # Include [a-1,b-1], then clip to the unknown boundaries.
                base |= ((1 << b) - (1 << max(0, a-1))) & hard
    if base == hard:
        op["base_covers_all"] += 1
        return truth, base, base, ()
    space = Alternatives(pending.ps, pending.init, op)
    actual = encode(resolved)
    chosen = base
    family = []
    while chosen != hard:
        op["separations"] += 1
        found = space.separate(targets, truth, chosen, actual)
        if not found:
            break
        family.extend(found)
        op["blocks_added"] += len(found)
        op["nonunit_added"] += sum(e.bit_count() > 1 for e in found)
        family = list(reduce_sets(family))
        chosen = base | hit_min(family, op)
        assert not chosen & ~hard
    return truth, base, chosen, tuple(family)


def online(pending, targets, op=None, strategy="defer"):
    """The only access to a hidden bit is via pending.reveal on demand."""
    if op is None:
        op = Counter()
    space = Alternatives(pending.ps, pending.init, op)
    mask = 0
    edges = space.edges
    assert strategy in {"defer", "compat", "relax"}
    while True:
        op["rounds"] += 1
        possible = space.relax(edges, targets)
        if strategy == "compat":
            possible = space.feasible_min(edges, targets, possible)
        counts = Counter()
        conflicted = False
        for proof in possible:
            pos, neg = space.conditions(proof)
            if strategy == "defer" and pos & neg:
                conflicted = True
                continue
            counts.update(positions((pos | neg) & ~mask))
        if not counts and conflicted:
            op["delayed_searches"] += 1
            possible = space.feasible_min(edges, targets, possible)
            for proof in possible:
                pos, neg = space.conditions(proof)
                counts.update(positions((pos | neg) & ~mask))
        if not counts:
            return possible, mask
        i = min(counts, key=lambda j: (-counts[j], j))
        bit = 1 << i
        assert not bit & mask
        value = pending.reveal(i)
        op["refined"] += 1
        mask |= bit
        edges = space.compatible(edges, bit, bit if value else 0)
