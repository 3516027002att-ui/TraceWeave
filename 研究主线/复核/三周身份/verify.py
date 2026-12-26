import json
import sys

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp


def bits_of(pattern):
    return ((pattern >> 2) & 1, (pattern >> 1) & 1, pattern & 1)


def main():
    with open("data.json", "r", encoding="utf-8") as f:
        parks = json.load(f)

    results = []

    for park_id, N, a, b, c in parks:
        totals = (a, b, c)

        # Variables: L[0..7], H[0..7], ordered 000,001,010,011,100,101,110,111.
        nvars = 16
        rows = []
        lower = []
        upper = []

        def add_row(coeffs, lb, ub):
            rows.append(coeffs)
            lower.append(lb)
            upper.append(ub)

        # Both tables have total N.
        add_row([1.0] * 8 + [0.0] * 8, N, N)
        add_row([0.0] * 8 + [1.0] * 8, N, N)

        # L[011] = 0 (pattern index 3).
        row = [0.0] * nvars
        row[3] = 1.0
        add_row(row, 0, 0)

        # All 2x2 pairwise marginals must agree cell by cell.
        for i in range(3):
            for j in range(i + 1, 3):
                for bi in (0, 1):
                    for bj in (0, 1):
                        row = [0.0] * nvars
                        for p in range(8):
                            bp = bits_of(p)
                            if bp[i] == bi and bp[j] == bj:
                                row[p] += 1.0
                                row[8 + p] -= 1.0
                        add_row(row, 0, 0)

        # Weekly constraints: K <= T <= 5K for each table and each week.
        for offset in (0, 8):
            for w in range(3):
                k_row = [0.0] * nvars
                for p in range(8):
                    if bits_of(p)[w] == 1:
                        k_row[offset + p] = 1.0
                T = totals[w]
                # K <= T
                add_row(k_row, -np.inf, T)
                # T <= 5K
                add_row([5.0 * v for v in k_row], T, np.inf)

        A = np.array(rows, dtype=float)
        constraints = LinearConstraint(A, np.array(lower), np.array(upper))
        bounds = Bounds(np.zeros(nvars), np.full(nvars, float(N)))
        integrality = np.ones(nvars, dtype=int)
        objective = np.zeros(nvars)
        objective[8 + 3] = -1.0

        res = milp(
            c=objective,
            integrality=integrality,
            bounds=bounds,
            constraints=constraints,
        )

        if not res.success:
            print(res.message, file=sys.stderr)
            sys.exit(1)

        x = np.rint(res.x).astype(int)
        L = [int(v) for v in x[:8]]
        H = [int(v) for v in x[8:]]
        max_h011 = int(H[3])
        results.append([park_id, max_h011, L, H])

    with open("result.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False)


if __name__ == "__main__":
    main()
