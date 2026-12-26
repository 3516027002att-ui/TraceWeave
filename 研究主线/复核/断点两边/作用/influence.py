import json
from fractions import Fraction

import pandas as pd


def invert(matrix):
    n = len(matrix)
    aug = []
    for i, row in enumerate(matrix):
        aug.append(list(row) + [Fraction(1 if i == j else 0) for j in range(n)])

    for col in range(n):
        pivot = None
        for r in range(col, n):
            if aug[r][col] != 0:
                pivot = r
                break
        if pivot is None:
            raise ZeroDivisionError("singular matrix")
        if pivot != col:
            aug[col], aug[pivot] = aug[pivot], aug[col]

        pv = aug[col][col]
        aug[col] = [v / pv for v in aug[col]]

        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            if factor != 0:
                aug[r] = [
                    aug[r][c] - factor * aug[col][c]
                    for c in range(2 * n)
                ]

    return [row[n:] for row in aug]


def build_G(h, degree, counts):
    size = degree + 1
    G = [[Fraction(0) for _ in range(size)] for _ in range(size)]
    for x, count in counts.items():
        w = Fraction(count) * (h - x)
        if w <= 0:
            continue
        powers = [1]
        for _ in range(2 * degree):
            powers.append(powers[-1] * x)
        for i in range(size):
            for j in range(size):
                G[i][j] += w * powers[i + j]
    return G


def polyval(row, x):
    total = Fraction(0)
    power = 1
    for coeff in row:
        total += coeff * power
        power *= x
    return total


def frac_str(value):
    return str(Fraction(value))


def main():
    frame = pd.read_stata("hansen_dwi.dta", columns=["Alcohol1"])
    values = frame["Alcohol1"]
    value_counts = values[values >= 80].value_counts()
    counts = {int(v) - 80: int(c) for v, c in value_counts.items()}
    del frame, values, value_counts

    h_values = sorted([Fraction(173, 2), Fraction(347, 4), Fraction(87, 1)])
    b_values = [40, 65, 70, 72, 75, 80, 85, 87, 90, 95, 100, 110, 125, 150, 220, 400]
    x_bins = list(range(70, 87))
    n_bins = [counts.get(x, 0) for x in x_bins]

    b_data = []
    for b in b_values:
        inv3 = invert(build_G(Fraction(b), 3, counts))
        row3 = inv3[3]
        B_bins = []
        for x in x_bins:
            w = Fraction(b) - x
            if w <= 0:
                B_bins.append(Fraction(0))
            else:
                B_bins.append(w * polyval(row3, x))
        b_data.append((b, B_bins))

    rows = []
    for h in h_values:
        inv2 = invert(build_G(h, 2, counts))
        row0 = inv2[0]

        A_bins = []
        for x in x_bins:
            w = h - x
            if w <= 0:
                A_bins.append(Fraction(0))
            else:
                A_bins.append(w * polyval(row0, x))

        L = Fraction(0)
        for x, count in counts.items():
            w = h - x
            if w > 0:
                a = w * polyval(row0, x)
                L += count * a * (x ** 3)

        C_rows = []
        for b, B_bins in b_data:
            C_bins = [A_bins[i] - L * B_bins[i] for i in range(len(x_bins))]
            weighted = sum(
                n_bins[i] * C_bins[i] for i in range(len(x_bins))
            )
            C_rows.append([
                b,
                [frac_str(v) for v in C_bins],
                frac_str(weighted),
            ])

        rows.append({
            "h": frac_str(h),
            "L": frac_str(L),
            "A": [frac_str(v) for v in A_bins],
            "C": C_rows,
        })

    result = {
        "n": n_bins,
        "small": [
            sum(n_bins[:11]),
            sum(n_bins[:13]),
        ],
        "rows": rows,
    }

    with open("influence.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False)


if __name__ == "__main__":
    main()
