import os

for _env_name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[_env_name] = "1"

import csv
import json
from fractions import Fraction

import numpy as np


def load_data(path):
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))

    expected_header = ["year", "Q", "P", "D", "F", "A"]
    if not rows or [cell.strip() for cell in rows[0]] != expected_header:
        raise ValueError("unexpected data.csv header")

    data = []
    for row in rows[1:]:
        if not row or all(cell.strip() == "" for cell in row):
            continue
        if len(row) != 6:
            raise ValueError("unexpected data.csv row width")
        data.append(row)

    if len(data) != 20:
        raise ValueError("expected 20 data rows")
    return data


def solve_mean():
    # Q + (1/4)P = 193/2 + (3/10)D
    # Q - (3/20)P = 125/2 + (1/5)F + (9/25)A
    matrix = [
        [Fraction(1), Fraction(1, 4)],
        [Fraction(1), Fraction(-3, 20)],
    ]
    rhs = [
        [Fraction(193, 2), Fraction(3, 10), Fraction(0), Fraction(0)],
        [Fraction(125, 2), Fraction(0), Fraction(1, 5), Fraction(9, 25)],
    ]

    det = matrix[0][0] * matrix[1][1] - matrix[0][1] * matrix[1][0]
    inverse = [
        [matrix[1][1] / det, -matrix[0][1] / det],
        [-matrix[1][0] / det, matrix[0][0] / det],
    ]
    coeff = [
        [
            sum(inverse[i][k] * rhs[k][j] for k in range(2))
            for j in range(4)
        ]
        for i in range(2)
    ]
    return coeff


def compute_max_residual(coeff, data):
    max_q = Fraction(0)
    max_p = Fraction(0)
    for row in data:
        q_obs = Fraction(row[1])
        p_obs = Fraction(row[2])
        basis = [
            Fraction(1),
            Fraction(row[3]),
            Fraction(row[4]),
            Fraction(row[5]),
        ]
        q_hat = sum(coeff[0][j] * basis[j] for j in range(4))
        p_hat = sum(coeff[1][j] * basis[j] for j in range(4))
        max_q = max(max_q, abs(q_obs - q_hat))
        max_p = max(max_p, abs(p_obs - p_hat))
    return [float(max_q), float(max_p)]


def fit_two_stage(y, X, Z):
    projection_coeff = np.linalg.lstsq(Z, X, rcond=None)[0]
    H = Z @ projection_coeff
    b = np.linalg.lstsq(H, y, rcond=None)[0]

    r = y - X @ b
    s = y - H @ b

    n, k = X.shape
    sigma_r = float(np.sqrt(np.sum(r * r) / (n - k)))
    sigma_s = float(np.sqrt(np.sum(s * s) / (n - k)))

    hth_inverse = np.linalg.inv(H.T @ H)
    se_base = np.sqrt(np.diag(hth_inverse))
    se_r = (sigma_r * se_base).tolist()
    se_s = (sigma_s * se_base).tolist()

    levels = [0.0, 0.25, 0.5, 0.75, 1.0]
    q_r = np.quantile(r, levels).tolist()
    q_s = np.quantile(s, levels).tolist()

    return {
        "b": b.tolist(),
        "r": {
            "values": r.tolist(),
            "sigma": sigma_r,
            "se": se_r,
            "q": q_r,
        },
        "s": {
            "values": s.tolist(),
            "sigma": sigma_s,
            "se": se_s,
            "q": q_s,
        },
    }


def main():
    data = load_data("data.csv")
    mean_coeff = solve_mean()
    max_resid = compute_max_residual(mean_coeff, data)

    q = np.array([float(row[1]) for row in data], dtype=float)
    p = np.array([float(row[2]) for row in data], dtype=float)
    d = np.array([float(row[3]) for row in data], dtype=float)
    f = np.array([float(row[4]) for row in data], dtype=float)
    a = np.array([float(row[5]) for row in data], dtype=float)
    ones = np.ones(len(data), dtype=float)

    Z = np.column_stack((ones, d, f, a))
    X_demand = np.column_stack((ones, p, d))
    X_supply = np.column_stack((ones, p, f, a))

    result = {
        "mean": {
            "Q": [str(value) for value in mean_coeff[0]],
            "P": [str(value) for value in mean_coeff[1]],
        },
        "maxresid": max_resid,
        "demand": fit_two_stage(q, X_demand, Z),
        "supply": fit_two_stage(q, X_supply, Z),
    }

    with open("solve.json", "w", encoding="utf-8", newline="\n") as f_out:
        json.dump(result, f_out, ensure_ascii=False, indent=2, allow_nan=False)
        f_out.write("\n")


if __name__ == "__main__":
    main()
