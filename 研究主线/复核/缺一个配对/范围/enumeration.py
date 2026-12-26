#!/usr/bin/env python3
"""Exhaustive enumeration of valid binary matrices for all listed sizes."""

import json
import time
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

SIZES = (
    (2, 2), (2, 3), (2, 4),
    (3, 2), (3, 3), (3, 4),
    (4, 2), (4, 3), (4, 4),
)
CONDITIONS = ("contrast", "total", "rows", "cols", "first", "axes")


def columns_have_both(rows, r, c):
    """Return True iff every column contains at least one 0 and one 1."""
    for j in range(c):
        seen0 = False
        seen1 = False
        for i in range(r):
            if rows[i][j] == "0":
                seen0 = True
            else:
                seen1 = True
            if seen0 and seen1:
                break
        if not (seen0 and seen1):
            return False
    return True


def contrast_value(s, r, c):
    """Compute all X_ij - X_i0 - X_0j + X_00 for i,j >= 1, row-major."""
    bits = [1 if ch == "1" else 0 for ch in s]
    b00 = bits[0]
    return tuple(
        bits[i * c + j] - bits[i * c] - bits[j] + b00
        for i in range(1, r)
        for j in range(1, c)
    )


def features_for_rows(rows, r, c):
    """Return the six grouping keys for a matrix represented by its rows."""
    s = "".join(rows)
    cols = tuple("".join(rows[i][j] for i in range(r)) for j in range(c))
    keys = {
        "contrast": contrast_value(s, r, c),
        "total": s.count("1"),
        "rows": tuple(row.count("1") for row in rows),
        "cols": tuple(col.count("1") for col in cols),
        "first": rows[0],
        "axes": (rows[0], cols[0]),
    }
    return keys, s


def features_from_string(s, r, c):
    """Independently reconstruct all grouping keys from a row-major string."""
    rows = tuple(s[i * c:(i + 1) * c] for i in range(r))
    return features_for_rows(rows, r, c)[0]


def is_valid_string(s, r, c):
    """Independent validity check for a row-major matrix string."""
    if len(s) != r * c or any(ch not in "01" for ch in s):
        return False
    for i in range(r):
        row = s[i * c:(i + 1) * c]
        if "0" not in row or "1" not in row:
            return False
    for j in range(c):
        col = "".join(s[i * c + j] for i in range(r))
        if "0" not in col or "1" not in col:
            return False
    return True


def enumerate_size(r, c):
    """Enumerate every valid r-by-c binary matrix and group it six ways."""
    # A valid row is any non-constant bit string of length c.
    row_patterns = [format(x, "0{}b".format(c)) for x in range(1, (1 << c) - 1)]
    groups = {cond: defaultdict(list) for cond in CONDITIONS}
    all_strings = []

    for rows in product(row_patterns, repeat=r):
        if not columns_have_both(rows, r, c):
            continue
        keys, s = features_for_rows(rows, r, c)
        all_strings.append(s)
        for cond in CONDITIONS:
            groups[cond][keys[cond]].append(s)

    if len(set(all_strings)) != len(all_strings):
        raise AssertionError("duplicate matrix generated for {}x{}".format(r, c))

    # Independently verify every generated member and every partition.
    all_set = set(all_strings)
    for s in all_strings:
        if not is_valid_string(s, r, c):
            raise AssertionError("invalid matrix generated: {}".format(s))
    for cond in CONDITIONS:
        members_seen = []
        for key, members in groups[cond].items():
            for s in members:
                if s not in all_set:
                    raise AssertionError("unknown member in group")
                if features_from_string(s, r, c)[cond] != key:
                    raise AssertionError(
                        "group key mismatch for {} {}: {}".format(cond, key, s)
                    )
                members_seen.append(s)
        if len(members_seen) != len(all_strings) or set(members_seen) != all_set:
            raise AssertionError("partition does not cover all matrices")

    # Required independent check: inside every contrast group, recompute the
    # four-cell differences and check pairwise that all members agree.
    for key, members in groups["contrast"].items():
        recomputed = [contrast_value(s, r, c) for s in members]
        for value in recomputed:
            if value != key:
                raise AssertionError(
                    "contrast key mismatch for {}: {}".format(key, value)
                )
        for a in range(len(recomputed) - 1):
            for b in range(a + 1, len(recomputed)):
                if recomputed[a] != recomputed[b]:
                    raise AssertionError(
                        "pairwise contrast mismatch in group {}".format(key)
                    )

    return groups, all_strings


def summarize(groups_map, r, c, condition):
    """Build the required statistics for one grouping condition."""
    total = sum(len(members) for members in groups_map.values())
    group_count = len(groups_map)
    size_freq = Counter(len(members) for members in groups_map.values())
    hist = {str(size): size_freq[size] for size in sorted(size_freq)}
    ambiguous = sum(
        len(members) for members in groups_map.values() if len(members) > 1
    )

    max_size = max(size_freq)
    chosen_key = None
    chosen_members = None
    for key, members in groups_map.items():
        if len(members) == max_size:
            chosen_key = key
            chosen_members = members
            break
    if chosen_members is None:
        raise AssertionError("no largest group found")

    witness = sorted(chosen_members)
    if len(witness) != max_size:
        raise AssertionError("witness size mismatch")
    if len(set(witness)) != len(witness):
        raise AssertionError("duplicate string in witness")
    for s in witness:
        if not is_valid_string(s, r, c):
            raise AssertionError("witness member is not a valid matrix: {}".format(s))
        if features_from_string(s, r, c)[condition] != chosen_key:
            raise AssertionError(
                "witness member is outside chosen largest group: {}".format(s)
            )

    return {
        "n": total,
        "groups": group_count,
        "hist": hist,
        "ambiguous": ambiguous,
        "witness": witness,
    }


def main():
    started = time.perf_counter()
    result = {}
    anomalies = []

    for r, c in SIZES:
        size_key = "{}x{}".format(r, c)
        groups, all_strings = enumerate_size(r, c)
        condition_results = {}
        for cond in CONDITIONS:
            stats = summarize(groups[cond], r, c, cond)
            if stats["n"] != len(all_strings):
                anomalies.append(
                    "{} {} n mismatch: {} != {}".format(
                        size_key, cond, stats["n"], len(all_strings)
                    )
                )
            condition_results[cond] = stats
        result[size_key] = condition_results
        print(
            "{}: valid={} contrast_groups={} max_contrast_group={}".format(
                size_key,
                len(all_strings),
                condition_results["contrast"]["groups"],
                max(condition_results["contrast"]["hist"]),
            )
        )

    output_path = Path("result.json")
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    elapsed = time.perf_counter() - started
    print("elapsed_sec={:.6f}".format(elapsed))
    print("anomalies={}".format(anomalies))


if __name__ == "__main__":
    main()
