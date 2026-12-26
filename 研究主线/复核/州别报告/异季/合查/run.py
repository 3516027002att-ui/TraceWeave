import itertools
import json

RANGES = ("all", "same", "rule")
TIES = ("one", "omit", "either")


def build_options(group, range_name, tie_name):
    sgn = group["sgn"]
    states = group["states"]

    if range_name == "all":
        in_range = set(states)
    elif range_name == "same":
        in_range = {st for st, (total, _) in states.items() if total * sgn > 0}
    else:  # rule
        if sgn > 0:
            in_range = {st for st, (total, _) in states.items() if total * sgn > 0}
        else:
            in_range = set(states)

    options = []
    for st, (_, contributions) in states.items():
        if st not in in_range:
            options.append((None,))
            continue

        scaled = [sgn * x for x in contributions]
        best = max(scaled)
        if best <= 0:
            options.append((None,))
            continue

        tied = [j for j, value in enumerate(scaled) if value == best]
        if len(tied) == 1:
            options.append((tied[0],))
        elif tie_name == "one":
            options.append(tuple(tied))
        elif tie_name == "omit":
            options.append((None,))
        else:  # either
            options.append(tuple(tied) + (None,))
    return options


def evaluate_failures(group, assignment, state_names):
    claims = group["claims"]
    winners = {}
    counts = {}
    for st, winner in zip(state_names, assignment):
        winners[st] = winner
        if winner is not None:
            counts[winner] = counts.get(winner, 0) + 1

    failed = []
    for idx, claim in enumerate(claims):
        _, industry, kind, value = claim
        if kind == "total":
            ok = counts.get(industry, 0) == value
        elif kind == "name":
            ok = winners.get(value) == industry
        else:
            raise ValueError("unknown claim kind: %r" % (kind,))
        if not ok:
            failed.append(idx)
    return failed


def inclusion_minimal(sets):
    ordered = sorted(set(sets), key=lambda s: (len(s), sorted(s)))
    minimal = []
    for candidate in ordered:
        cand = frozenset(candidate)
        if not any(prev < cand for prev in minimal):
            minimal.append(cand)
    return minimal


def minimal_hitting_sets(edges):
    hitting = [frozenset()]
    for edge in edges:
        nxt = []
        for hit in hitting:
            if hit & edge:
                nxt.append(hit)
            else:
                for atom in edge:
                    nxt.append(hit | {atom})
        hitting = inclusion_minimal(nxt)
    return hitting


def solve_group(group):
    state_names = list(group["states"].keys())
    n_claims = len(group["claims"])
    result = {}

    for range_name in RANGES:
        range_result = {}
        for tie_name in TIES:
            options = build_options(group, range_name, tie_name)
            choices = 1
            for opts in options:
                choices *= len(opts)

            joint = 0
            failed_sets = []
            for assignment in itertools.product(*options):
                failed = evaluate_failures(group, assignment, state_names)
                if not failed:
                    joint += 1
                failed_sets.append(frozenset(failed))

            repairs_sets = inclusion_minimal(failed_sets)
            if frozenset() in repairs_sets:
                conflicts_sets = []
            else:
                conflicts_sets = minimal_hitting_sets(repairs_sets)

            repairs = [sorted(s) for s in repairs_sets]
            repairs.sort(key=lambda s: (len(s), s))
            conflicts = [sorted(s) for s in conflicts_sets]
            conflicts.sort(key=lambda s: (len(s), s))

            range_result[tie_name] = {
                "choices": choices,
                "joint": joint,
                "repairs": repairs,
                "conflicts": conflicts,
            }
        result[range_name] = range_result
    return result


def main():
    with open("input.json", "r", encoding="utf-8") as fh:
        data = json.load(fh)

    output = {}
    for group_name, group in data.items():
        output[group_name] = solve_group(group)

    with open("result.json", "w", encoding="utf-8") as fh:
        json.dump(output, fh, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
