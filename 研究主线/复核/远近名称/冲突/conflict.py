#!/usr/bin/env python3
import json
from itertools import combinations, permutations

MODEL_LAYERS = (
    ("dec", "12"),
    ("qwen", "12"),
    ("bloom", "12"),
    ("smol", "16"),
)
THRESHOLD = 1e-8


def min_cycle_averages(w):
    best2 = min(
        (w[a][b] + w[b][a]) / 2.0
        for a in range(4)
        for b in range(a + 1, 4)
    )
    best3 = min(
        (w[x][y] + w[y][z] + w[z][x]) / 3.0
        for a, b, c in combinations(range(4), 3)
        for x, y, z in ((a, b, c), (a, c, b))
    )
    best4 = min(
        (w[0][p[0]] + w[p[0]][p[1]] + w[p[1]][p[2]] + w[p[2]][0]) / 4.0
        for p in permutations((1, 2, 3))
    )
    return best2, best3, best4


def group_weights(ctxs, indices):
    inf = float("inf")
    w = [[inf] * 4 for _ in range(4)]
    for i in range(4):
        w[i][i] = 0.0
    for idx in indices:
        rows = ctxs[idx][3]
        for i in range(4):
            d = rows[i]
            di = d[i]
            wi = w[i]
            for k in range(4):
                if k != i:
                    v = d[k] - di
                    if v < wi[k]:
                        wi[k] = v
    return w


def analyze_model(raw, names_rows, all_names, pair_to_name):
    context_rows = {}
    for row in raw:
        m, j, r, p, d = row
        key = (m, j, r)
        rows = context_rows.get(key)
        if rows is None:
            rows = [None, None, None, None]
            context_rows[key] = rows
        rows[p] = d

    name_contexts = {name: [] for name in all_names}
    for (m, j, r), rows in context_rows.items():
        if any(x is None for x in rows):
            raise ValueError("context does not contain p=0..3: %r" % ((m, j, r),))
        name = pair_to_name[(m, j)]
        name_contexts[name].append((m, j, r, rows))

    result = {}
    for name in all_names:
        ctxs = name_contexts[name]
        ctxs.sort(key=lambda x: (x[0], x[1], x[2]))

        minimal_failures = []
        found_sets = []
        n = len(ctxs)
        for size in range(1, 5):
            for comb in combinations(range(n), size):
                comb_set = set(comb)
                skip = False
                for failed in found_sets:
                    if all(i in comb_set for i in failed):
                        skip = True
                        break
                if skip:
                    continue

                w = group_weights(ctxs, comb)
                b2, b3, b4 = min_cycle_averages(w)
                if b2 <= THRESHOLD or b3 <= THRESHOLD or b4 <= THRESHOLD:
                    minimal_failures.append((comb, b2, b3, b4))
                    found_sets.append(comb)

        minimal_failures.sort(key=lambda t: (len(t[0]), t[0]))
        result[name] = {
            "contexts": [[m, j, r] for m, j, r, _ in ctxs],
            "bad": [
                [list(comb), b2, b3, b4]
                for comb, b2, b3, b4 in minimal_failures
            ],
        }
    return result


def main():
    with open("ref.json", "r", encoding="utf-8") as f:
        ref = json.load(f)
    with open("names.json", "r", encoding="utf-8") as f:
        names_rows = json.load(f)

    pair_to_name = {}
    for m, j, name in names_rows:
        pair_to_name[(m, int(j))] = name
    all_names = sorted({name for _, _, name in names_rows})

    output = {}
    for model, layer in MODEL_LAYERS:
        output[model] = analyze_model(
            ref[model][layer]["raw"], names_rows, all_names, pair_to_name
        )

    with open("conflict.json", "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, allow_nan=False)
        f.write("\n")

    total_bad = sum(
        len(item["bad"])
        for model_result in output.values()
        for item in model_result.values()
    )
    total_contexts = sum(
        len(item["contexts"])
        for model_result in output.values()
        for item in model_result.values()
    )
    print(
        "OK models=%d names=%d contexts=%d bad_items=%d"
        % (
            len(output),
            sum(len(v) for v in output.values()),
            total_contexts,
            total_bad,
        )
    )


if __name__ == "__main__":
    main()
