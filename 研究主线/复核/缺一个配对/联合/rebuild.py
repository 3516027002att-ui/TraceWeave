#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Enumerate filtered binary matrices, group by joint D-based keys, and verify reconstruction."""

import json
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import product

OUT_PATH = "joint.json"
SIZES = (2, 3, 4)


def enumerate_candidates(r, c):
    candidates = []
    n_cells = r * c
    for bits in product((0, 1), repeat=n_cells):
        ok = True
        for i in range(r):
            row_ones = sum(bits[i * c:(i + 1) * c])
            if row_ones == 0 or row_ones == c:
                ok = False
                break
        if not ok:
            continue
        for j in range(c):
            col_ones = sum(bits[i * c + j] for i in range(r))
            if col_ones == 0 or col_ones == r:
                ok = False
                break
        if not ok:
            continue

        rows = tuple(bits[i * c:(i + 1) * c] for i in range(r))
        text = "".join("1" if bit else "0" for bit in bits)
        D = tuple(
            rows[i][j] - rows[i][0] - rows[0][j] + rows[0][0]
            for i in range(1, r)
            for j in range(1, c)
        )
        row_counts = tuple(sum(row) for row in rows)
        col_counts = tuple(sum(rows[i][j] for i in range(r)) for j in range(c))
        candidates.append({
            "text": text,
            "X": rows,
            "D": D,
            "row_counts": row_counts,
            "col_counts": col_counts,
            "total": sum(row_counts),
        })
    return candidates


def grouping_stats(candidates, key_func):
    counts = Counter(key_func(cand) for cand in candidates)
    hist = Counter(counts.values())
    return {
        "count": len(counts),
        "hist": {str(size): hist[size] for size in sorted(hist)},
        "max": max(counts.values()) if counts else 0,
    }


def fmt_number(value):
    if isinstance(value, Fraction):
        if value.denominator == 1:
            return str(value.numerator)
        return f"{value.numerator}/{value.denominator}"
    return str(value)


def check_reconstruction(cand, r, c):
    X = cand["X"]
    D = [[0] * c for _ in range(r)]
    k = 0
    for i in range(1, r):
        for j in range(1, c):
            D[i][j] = cand["D"][k]
            k += 1

    t = sum(X[0])
    E = [[Fraction(0) for _ in range(c)] for _ in range(r)]
    for i in range(r):
        row_sum_D = sum(D[i])
        ri = (t + row_sum_D) % c
        q = Fraction(ri - t - row_sum_D, c)
        for j in range(c):
            E[i][j] = Fraction(D[i][j]) + q

    rebuilt = [[Fraction(0) for _ in range(c)] for _ in range(r)]
    for j in range(c):
        col_min = min(E[i][j] for i in range(r))
        for i in range(r):
            rebuilt[i][j] = E[i][j] - col_min

    mismatches = []
    for i in range(r):
        for j in range(c):
            if rebuilt[i][j] != X[i][j]:
                mismatches.append([i, j, X[i][j], fmt_number(rebuilt[i][j])])
    return mismatches, rebuilt, t


def main():
    result = {}
    for r in SIZES:
        for c in SIZES:
            spec_name = f"{r}x{c}"
            candidates = enumerate_candidates(r, c)

            grouping_specs = [
                ("D", lambda cand: (cand["D"],)),
                ("total", lambda cand: (cand["D"], cand["total"])),
            ]
            for i in range(r):
                grouping_specs.append(
                    (f"row{i}", lambda cand, i=i: (cand["D"], cand["row_counts"][i]))
                )
            for j in range(c):
                grouping_specs.append(
                    (f"col{j}", lambda cand, j=j: (cand["D"], cand["col_counts"][j]))
                )

            groups = {
                name: grouping_stats(candidates, key_func)
                for name, key_func in grouping_specs
            }

            d_members = defaultdict(list)
            for cand in candidates:
                d_members[cand["D"]].append(cand["text"])
            ties = [
                sorted(d_members[d])
                for d in sorted(d_members)
                if len(d_members[d]) > 1
            ]

            errors = 0
            examples = []
            for cand in candidates:
                mismatches, rebuilt, t = check_reconstruction(cand, r, c)
                if mismatches:
                    errors += 1
                    if len(examples) < 3:
                        rebuilt_text = "".join(
                            fmt_number(rebuilt[i][j])
                            for i in range(r)
                            for j in range(c)
                        )
                        examples.append({
                            "matrix": cand["text"],
                            "D": list(cand["D"]),
                            "t": t,
                            "rebuilt": rebuilt_text,
                            "mismatches": mismatches,
                        })

            result[spec_name] = {
                "n": len(candidates),
                "groups": groups,
                "ties": ties,
                "errors": errors,
                "examples": examples,
            }
            print(
                f"{spec_name}: n={len(candidates)} "
                f"ties={len(ties)} groups={sum(len(g) for g in ties)} members "
                f"maxD={groups['D']['max']} errors={errors}"
            )

    with open(OUT_PATH, "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    print(f"wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
