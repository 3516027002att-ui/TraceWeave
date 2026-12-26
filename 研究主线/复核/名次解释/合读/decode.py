import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
INPUT_PATH = BASE_DIR / "input.json"
OUTPUT_PATH = BASE_DIR / "decoded.json"

PICK_MARGIN = 1e-4
ZERO_SUM_LIMIT = 1e-12
P_SYMMETRY_TOL = 1e-12


def normalize_pair(row0, row1):
    total = 0.0
    for value in row0:
        total += abs(float(value))
    for value in row1:
        total += abs(float(value))
    if total <= ZERO_SUM_LIMIT:
        return [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]
    return (
        [float(value) / total for value in row0],
        [float(value) / total for value in row1],
    )


def compute_b(a):
    a0, a1, a2, a3 = a
    all_mean = (a0 + a1 + a2 + a3) / 4.0
    rank5_mean = (a0 + a1) / 2.0
    rank6_mean = (a2 + a3) / 2.0
    major_mean = (a0 + a2) / 2.0
    finance_mean = (a1 + a3) / 2.0
    return [
        rank5_mean + major_mean - all_mean,
        rank5_mean + finance_mean - all_mean,
        rank6_mean + major_mean - all_mean,
        rank6_mean + finance_mean - all_mean,
    ]


def pick_best(values):
    best = max(values)
    index = values.index(best)
    for other_index, other in enumerate(values):
        if other_index != index and not (best - other > PICK_MARGIN):
            return -1
    return index


def pick_p(p):
    if p[0] - p[1] > PICK_MARGIN:
        return 0
    if p[1] - p[0] > PICK_MARGIN:
        return 1
    return -1


def main():
    with INPUT_PATH.open("r", encoding="utf-8") as file:
        rows = json.load(file)

    if not isinstance(rows, list):
        raise ValueError("input.json must contain a JSON list")

    groups = {}
    for row in rows:
        group_key = (row["key"], row["style"], row["arr"], row["c"], row["ask"])
        h = row["h"]
        if h not in (0, 1):
            raise ValueError("h must be 0 or 1")
        if group_key not in groups:
            groups[group_key] = {}
        if h in groups[group_key]:
            raise ValueError("duplicate h in a group")
        a = row["a"]
        if not isinstance(a, list) or len(a) != 4:
            raise ValueError("a must contain four values")
        groups[group_key][h] = [float(value) for value in a]

    result = []
    anomalies = []

    for group_key in sorted(groups):
        pair = groups[group_key]
        if set(pair) != {0, 1}:
            raise ValueError("each group must contain h=0 and h=1")

        a0, a1 = normalize_pair(pair[0], pair[1])
        b0 = compute_b(a0)
        b1 = compute_b(a1)

        l_values = [a0[j] + a1[3 - j] for j in range(4)]
        n_values = [b0[j] + b1[3 - j] for j in range(4)]
        p_values = [l_values[j] - n_values[j] for j in range(4)]
        h_values = [
            a0[j] - a1[j] - a0[3 - j] + a1[3 - j]
            for j in range(4)
        ]

        if (
            abs(p_values[0] - p_values[3]) > P_SYMMETRY_TOL
            or abs(p_values[1] - p_values[2]) > P_SYMMETRY_TOL
        ):
            anomalies.append(group_key)

        result.append(
            {
                "key": group_key[0],
                "style": group_key[1],
                "arr": group_key[2],
                "c": group_key[3],
                "ask": group_key[4],
                "L": l_values,
                "N": n_values,
                "P": p_values,
                "H": h_values,
                "pick": [
                    pick_best(l_values),
                    pick_best(n_values),
                    pick_p(p_values),
                ],
            }
        )

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, separators=(",", ":"), allow_nan=False)

    if anomalies:
        raise RuntimeError(
            "P symmetry validation failed for {} groups".format(len(anomalies))
        )


if __name__ == "__main__":
    main()
