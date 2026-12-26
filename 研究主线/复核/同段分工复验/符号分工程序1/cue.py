import json
import math
import itertools


def dot(a, b):
    return math.fsum(x * y for x, y in zip(a, b))


def build_level(rows):
    grid = {}
    for x, y, z, vector in rows:
        u = x ^ y
        v = y
        w = -1 if z < 0 else x ^ z
        key = (u, v, w)
        if key in grid:
            raise ValueError("duplicate grid point")
        grid[key] = vector

    expected = set(itertools.product((0, 1), (0, 1), (-1, 0, 1)))
    if set(grid) != expected:
        raise ValueError("grid mismatch")

    d = {}
    U = {}
    R = {}
    for w in (-1, 0, 1):
        d0 = [
            (a - b) / 2.0
            for a, b in zip(grid[(0, 0, w)], grid[(1, 0, w)])
        ]
        d1 = [
            (a - b) / 2.0
            for a, b in zip(grid[(0, 1, w)], grid[(1, 1, w)])
        ]
        d[w] = (d0, d1)
        U[w] = [(a + b) / 2.0 for a, b in zip(d0, d1)]
        R[w] = [(a - b) / 2.0 for a, b in zip(d0, d1)]

    by_w = []
    for w in (-1, 0, 1):
        d0, d1 = d[w]
        by_w.append([
            dot(U[w], U[w]),
            dot(R[w], R[w]),
            -dot(d0, d1),
        ])

    r_norm = {
        w: math.sqrt(dot(R[w], R[w]))
        for w in (-1, 0, 1)
    }
    cross = []
    for a, b in itertools.combinations((-1, 0, 1), 2):
        r_ab = dot(R[a], R[b])
        if r_norm[a] == 0.0 or r_norm[b] == 0.0:
            cosine = None
        else:
            cosine = r_ab / (r_norm[a] * r_norm[b])
        cross.append([r_ab, cosine])

    transfer = []
    for w in (0, 1):
        for v in (0, 1):
            diff = [
                a - b
                for a, b in zip(grid[(v, v, w)], grid[(1 - v, v, w)])
            ]
            transfer.append(dot(R[-1], diff))

    return [by_w, cross, transfer]


def main():
    with open("in.json", "r", encoding="utf-8") as f:
        models = json.load(f)

    output = [
        [build_level(level) for level in model]
        for model in models
    ]

    with open("cues.json", "x", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, allow_nan=False)


if __name__ == "__main__":
    main()
