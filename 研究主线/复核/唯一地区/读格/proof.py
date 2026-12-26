#!/usr/bin/env python3
"""Exact exhaustive proof for the 45x3 binary table query problem.

Only the Python standard library is used.  The program reads bits.json and
writes proof.json in the current directory.  All feasibility tests are exact
integer/backtracking tests on the eight possible row types 000..111.
"""

import itertools
import json
import math
import time
from collections import defaultdict
from functools import lru_cache

INPUT_FILE = "bits.json"
OUTPUT_FILE = "proof.json"
MAX_COST = 5
COLUMN_NAMES = ("a", "b", "c")
COLUMN_BITS = (4, 2, 1)          # a,b,c are the three bits of a 3-bit integer
ALLOWED = {}
for _mask in range(8):
    for _value in range(8):
        if (_value & ~_mask) == 0:
            ALLOWED[(_mask, _value)] = tuple(
                t for t in range(8) if (t & _mask) == _value
            )


def bit_of(type_id, column_index):
    return (type_id >> (2 - column_index)) & 1


def read_input():
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        raw = json.load(f)
    rows = list(raw.keys())
    values = {name: int(raw[name], 2) for name in rows}
    return rows, values


def enumerate_tables(rows, values):
    """Enumerate all 8-cell 3-way tables with the observed 2-way margins."""
    n = len(rows)
    pair_margins = {}
    for i, j in ((0, 1), (0, 2), (1, 2)):
        counts = defaultdict(int)
        for v in values.values():
            counts[(bit_of(v, i), bit_of(v, j))] += 1
        for x in (0, 1):
            for y in (0, 1):
                pair_margins[(i, j, x, y)] = counts[(x, y)]

    tables = []
    for n000 in range(n + 1):
        table = [0] * 8
        table[0] = n000
        table[1] = pair_margins[(0, 1, 0, 0)] - n000       # 000 vs 001
        table[2] = pair_margins[(0, 2, 0, 0)] - n000       # 000 vs 010
        table[4] = pair_margins[(1, 2, 0, 0)] - n000       # 000 vs 100
        table[3] = pair_margins[(0, 1, 0, 1)] - table[2]   # 011
        table[5] = pair_margins[(1, 2, 0, 1)] - table[1]   # 101
        table[6] = pair_margins[(1, 2, 1, 0)] - table[2]   # 110
        table[7] = pair_margins[(0, 1, 1, 1)] - table[6]   # 111
        if any(x < 0 for x in table) or sum(table) != n:
            continue
        ok = True
        for i, j in ((0, 1), (0, 2), (1, 2)):
            for x in (0, 1):
                for y in (0, 1):
                    total = 0
                    for t, count in enumerate(table):
                        if bit_of(t, i) == x and bit_of(t, j) == y:
                            total += count
                    if total != pair_margins[(i, j, x, y)]:
                        ok = False
                        break
                if not ok:
                    break
            if not ok:
                break
        if ok:
            tables.append(table)
    tables.sort()
    return tables


def can_assign(profiles, capacities, forced_index=-1, forbidden_type=-1):
    """Can the queried rows be assigned types within table capacities?

    profiles is a tuple/list of (queried_mask, observed_value).  Rows not in
    profiles are unconstrained and can fill all leftover capacity afterwards.
    A queried row at forced_index may not receive forbidden_type.
    """
    profiles = tuple(profiles)
    n = len(profiles)

    @lru_cache(maxsize=None)
    def visit(i, remaining):
        if i == n:
            return True
        mask, value = profiles[i]
        for t in ALLOWED[(mask, value)]:
            if i == forced_index and t == forbidden_type:
                continue
            if remaining[t] > 0:
                nxt = list(remaining)
                nxt[t] -= 1
                if visit(i + 1, tuple(nxt)):
                    return True
        return False

    return visit(0, tuple(capacities))


def make_type_configurations(row_count, max_cost):
    """All multisets of nonempty queried-column masks for one true type.

    A configuration is (mask_counts, cost, used_rows, multiplicity), where
    mask_counts is a 7-tuple indexed by masks 1..7 and multiplicity is the
    number of ways to choose the actual distinct rows of this type.
    """
    configs = {}
    counts = [0] * 8

    def build(mask, remaining_cost, used_rows, cost):
        if mask == 8:
            mult = math.factorial(row_count) // math.factorial(
                row_count - used_rows
            )
            for m in range(1, 8):
                mult //= math.factorial(counts[m])
            configs[tuple(counts[1:])] = (cost, used_rows, mult)
            return
        size = mask.bit_count()
        max_count = min(row_count - used_rows, remaining_cost // size)
        for c in range(max_count + 1):
            counts[mask] = c
            build(
                mask + 1,
                remaining_cost - c * size,
                used_rows + c,
                cost + c * size,
            )
        counts[mask] = 0

    build(1, max_cost, 0, 0)
    return [(key,) + value for key, value in configs.items()]


def evaluate_properties(profiles, ssa_profile, ssa_index, tables):
    """Return (exactly-one-000, identity-of-original-000)."""
    exactly_one = True
    identity = True
    for capacities in tables:
        if not can_assign(profiles, capacities):
            continue
        if capacities[0] != 1:
            exactly_one = False
            identity = False
            break
        # This table has exactly one type-000 row.  Identity can still fail
        # if the original 000 row can be assigned a non-000 type.
        if identity:
            if ssa_profile is None:
                augmented = tuple(profiles) + ((0, 0),)
                swap_possible = can_assign(
                    augmented,
                    capacities,
                    forced_index=len(augmented) - 1,
                    forbidden_type=0,
                )
            else:
                swap_possible = can_assign(
                    profiles,
                    capacities,
                    forced_index=ssa_index,
                    forbidden_type=0,
                )
            if swap_possible:
                identity = False
    return exactly_one, identity


def run_search(rows, values, tables):
    rows_by_type = [[] for _ in range(8)]
    for name in rows:
        rows_by_type[values[name]].append(name)
    for names in rows_by_type:
        names.sort()
    n_by_type = [len(names) for names in rows_by_type]

    configs_by_type = [
        make_type_configurations(n_by_type[t], MAX_COST) for t in range(8)
    ]

    totals = [0] * (MAX_COST + 1)
    wins_count = [0] * (MAX_COST + 1)
    wins_identity = [0] * (MAX_COST + 1)
    recipes_count = [[] for _ in range(MAX_COST + 1)]
    recipes_identity = [[] for _ in range(MAX_COST + 1)]
    chosen = [None] * 8

    def dfs(t, cost, multiplicity, profiles, ssa_profile, ssa_index):
        if t == 8:
            totals[cost] += multiplicity
            ok_count, ok_identity = evaluate_properties(
                profiles, ssa_profile, ssa_index, tables
            )
            if ok_count:
                wins_count[cost] += multiplicity
                recipes_count[cost].append(
                    (tuple(chosen), tuple(profiles), ssa_profile, ssa_index, multiplicity)
                )
            if ok_identity:
                wins_identity[cost] += multiplicity
                recipes_identity[cost].append(
                    (tuple(chosen), tuple(profiles), ssa_profile, ssa_index, multiplicity)
                )
            return

        for key, config_cost, _used_rows, config_mult in configs_by_type[t]:
            if cost + config_cost > MAX_COST:
                continue
            new_profiles = list(profiles)
            new_ssa = ssa_profile
            new_ssa_index = ssa_index
            first_new_index = len(new_profiles)
            for mask, count in enumerate(key, start=1):
                if count == 0:
                    continue
                profile = (mask, t & mask)
                if t == 0 and new_ssa is None:
                    new_ssa = profile
                    new_ssa_index = first_new_index
                new_profiles.extend([profile] * count)
            chosen[t] = key
            dfs(
                t + 1,
                cost + config_cost,
                multiplicity * config_mult,
                new_profiles,
                new_ssa,
                new_ssa_index,
            )

    dfs(0, 0, 1, [], None, -1)
    return totals, wins_count, wins_identity, recipes_count, recipes_identity, rows_by_type


def expand_recipe(recipe, rows_by_type):
    """Expand one symmetry-reduced recipe into concrete query sets."""
    chosen, _profiles, _ssa_profile, _ssa_index, _multiplicity = recipe
    per_type_options = []

    for t in range(8):
        key = chosen[t]
        if sum(key) == 0:
            per_type_options.append([[]])
            continue
        names = tuple(rows_by_type[t])
        type_assignments = []

        def distribute(mask, remaining, assigned):
            if mask == 8:
                type_assignments.append(tuple(assigned))
                return
            count = key[mask - 1]
            if count == 0:
                distribute(mask + 1, remaining, assigned)
                return
            for picked in itertools.combinations(remaining, count):
                picked_set = set(picked)
                next_remaining = tuple(
                    name for name in remaining if name not in picked_set
                )
                next_assigned = list(assigned)
                for name in picked:
                    next_assigned.append((name, mask))
                distribute(mask + 1, next_remaining, next_assigned)

        distribute(1, names, [])
        per_type_options.append(type_assignments)

    expanded = []
    for combination in itertools.product(*per_type_options):
        cells = set()
        for type_cells in combination:
            for name, mask in type_cells:
                for col_index, col_bit in enumerate(COLUMN_BITS):
                    if mask & col_bit:
                        cells.add((name, COLUMN_NAMES[col_index]))
        ordered = tuple(sorted(cells))
        expanded.append(ordered)
    return expanded


def build_result(totals, wins, recipes, rows_by_type, max_cost):
    stop = None
    for cost in range(max_cost + 1):
        if wins[cost] > 0:
            stop = cost
            break
    if stop is None:
        stop = max_cost
        solutions = []
    elif wins[stop] > 1_000_000:
        # As requested, do not expand more than one million shortest sets.
        solutions = []
    else:
        expanded = []
        for recipe in recipes[stop]:
            expanded.extend(expand_recipe(recipe, rows_by_type))
        unique = sorted(set(expanded))
        if len(unique) != wins[stop]:
            raise AssertionError(
                f"expanded {len(unique)} solutions, expected {wins[stop]}"
            )
        solutions = [
            [[name, col] for name, col in query_set] for query_set in unique
        ]
    return {
        "totals": totals[: stop + 1],
        "wins": wins[: stop + 1],
        "solutions": solutions,
    }, stop


def main():
    started = time.perf_counter()
    rows, values = read_input()
    if len(rows) != 45 or len(set(values.values()) & {0}) == 0:
        # The checks below still work for any compatible input; these are only
        # sanity checks for the stated 45-region instance.
        pass
    tables = enumerate_tables(rows, values)
    if not tables:
        raise RuntimeError("no compatible 3-way table")
    total_cells = len(rows) * len(COLUMN_NAMES)
    (
        totals,
        wins_count,
        wins_identity,
        recipes_count,
        recipes_identity,
        rows_by_type,
    ) = run_search(rows, values, tables)

    for cost in range(MAX_COST + 1):
        expected = math.comb(total_cells, cost)
        if totals[cost] != expected:
            raise AssertionError(
                f"level {cost}: covered {totals[cost]}, expected {expected}"
            )

    count_result, stop_count = build_result(
        totals, wins_count, recipes_count, rows_by_type, MAX_COST
    )
    identity_result, stop_identity = build_result(
        totals, wins_identity, recipes_identity, rows_by_type, MAX_COST
    )

    output = {
        "tables": tables,
        "count": count_result,
        "identity": identity_result,
    }
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, separators=(",", ":"))
        f.write("\n")

    elapsed = time.perf_counter() - started
    print(f"elapsed_seconds={elapsed:.6f}")
    print(f"completed_cost_count={stop_count}")
    print(f"completed_cost_identity={stop_identity}")
    print("exceptions=none")


if __name__ == "__main__":
    main()
