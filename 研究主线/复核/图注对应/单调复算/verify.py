import json
import sys

from scipy.optimize import linprog


with open("data.json", "r", encoding="utf-8") as fh:
    data = json.load(fh)


def paired_rows(rows):
    return [
        [(rows[2 * i][j] - rows[2 * i + 1][j]) / 2.0 for j in range(3)]
        for i in range(4)
    ]


def solve_case(rows, theta_bounds, E_bounds, c_theta, c_E):
    xs = [row[0] for row in rows]
    uniq = sorted(set(xs) | {0.0})
    pos = {x: i for i, x in enumerate(uniq)}
    n_f = len(uniq)
    i_theta, i_E = n_f, n_f + 1

    bounds = [(None, None)] * n_f
    bounds[pos[0.0]] = (0.0, 0.0)
    bounds.extend([theta_bounds, E_bounds])

    A_ub, b_ub = [], []
    for x, y, s in rows:
        upper = [0.0] * (n_f + 2)
        lower = [0.0] * (n_f + 2)
        upper[pos[x]], lower[pos[x]] = -1.0, 1.0
        upper[i_theta], lower[i_theta] = -float(s), float(s)
        upper[i_E] = lower[i_E] = -1.0
        A_ub.extend([upper, lower])
        b_ub.extend([-float(y), float(y)])

    for k in range(n_f - 1):
        row = [0.0] * (n_f + 2)
        row[k], row[k + 1] = 1.0, -1.0
        A_ub.append(row)
        b_ub.append(0.0)

    c = [0.0] * (n_f + 2)
    c[i_theta], c[i_E] = c_theta, c_E
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(res.message)

    E, theta = float(res.x[i_E]), float(res.x[i_theta])
    f_values = [float(res.x[pos[x]]) for x in xs]

    violation = max(
        [abs(float(y) - f_values[i] - float(s) * theta) - E for i, (x, y, s) in enumerate(rows)]
        + [float(res.x[k] - res.x[k + 1]) for k in range(n_f - 1)]
        + [-E, abs(float(res.x[pos[0.0]]))]
    )
    if violation > 1e-7:
        raise RuntimeError(f"non-feasible solution, max violation {violation!r}")

    return [E, theta, f_values]


def solve_all(rows):
    out, errors = [], []

    def run(lp, theta_bounds, E_bounds, c_theta, c_E):
        try:
            out.append(solve_case(rows, theta_bounds, E_bounds, c_theta, c_E))
            return True
        except Exception as exc:
            errors.append({"lp": lp, "message": str(exc)})
            return False

    if not run(1, (None, None), (0.0, None), 0.0, 1.0):
        return out, errors
    E1 = out[0][0]
    if not run(2, (0.0, 0.0), (0.0, None), 0.0, 1.0):
        return out, errors
    if not run(3, (None, None), (E1, E1), 1.0, 0.0):
        return out, errors
    run(4, (None, None), (E1, E1), -1.0, 0.0)
    return out, errors


result = {"raw": [], "paired": [], "errors": []}
for name, rows in (("raw", data), ("paired", paired_rows(data))):
    values, errors = solve_all(rows)
    result[name] = values
    result["errors"].extend({"input": name, **error} for error in errors)

with open("result.json", "w", encoding="utf-8") as fh:
    json.dump(result, fh, ensure_ascii=False, allow_nan=False)

if result["errors"]:
    for error in result["errors"]:
        print(f"ERROR {error['input']} LP{error['lp']}: {error['message']}", file=sys.stderr)
    sys.exit(1)
