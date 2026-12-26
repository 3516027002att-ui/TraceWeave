import json


DENOMINATOR_EPS = 1e-12
GAP_THRESHOLD = 1e-4
PICK_KEYS = ("free", "rank", "same", "opposite", "first0", "first1")


def build_candidate_indices():
    candidates = {key: [] for key in PICK_KEYS}
    for j in range(4):
        qj, rj = divmod(j, 2)
        for k in range(4):
            qk, rk = divmod(k, 2)
            idx = 4 * j + k
            candidates["free"].append(idx)
            if qj != qk:
                candidates["rank"].append(idx)
                if rj == rk:
                    candidates["same"].append(idx)
                else:
                    candidates["opposite"].append(idx)
                if qj == 0 and qk == 1:
                    candidates["first0"].append(idx)
                elif qj == 1 and qk == 0:
                    candidates["first1"].append(idx)
    return candidates


CANDIDATES = build_candidate_indices()


def solve_matrix(matrix):
    denominator = sum(abs(x) for row in matrix for x in row)
    zero_fallback = denominator <= DENOMINATOR_EPS
    if zero_fallback:
        a = [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]
    else:
        a = [[x / denominator for x in row] for row in matrix]

    vals = [a[0][j] + a[1][k] for j in range(4) for k in range(4)]

    adv = []
    for j in range(4):
        for k in range(4):
            idx = 4 * j + k
            row0_before_after = vals[idx] - vals[4 * (j ^ 1) + k]
            row1_before_after = vals[idx] - vals[4 * j + (k ^ 1)]
            adv.append([row0_before_after, row1_before_after])

    pick = {}
    for key in PICK_KEYS:
        indices = CANDIDATES[key]
        ordered_scores = sorted((vals[i] for i in indices), reverse=True)
        gap = ordered_scores[0] - ordered_scores[1]
        if gap > GAP_THRESHOLD:
            best_index = max(indices, key=lambda i: vals[i])
        else:
            best_index = -1
        pick[key] = [best_index, gap]

    return {"vals": vals, "adv": adv, "pick": pick}, zero_fallback


def main():
    with open("scores.json", "r", encoding="utf-8") as f:
        matrices = json.load(f)

    output = []
    zero_denominator_count = 0
    for matrix in matrices:
        result, zero_fallback = solve_matrix(matrix)
        if zero_fallback:
            zero_denominator_count += 1
        output.append(result)

    with open("solved.json", "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, separators=(",", ":"), allow_nan=True)

    unpicked = {
        key: sum(1 for item in output if item["pick"][key][0] == -1)
        for key in PICK_KEYS
    }
    print("records={} zero_denominator={} unpicked={}".format(
        len(output), zero_denominator_count, unpicked
    ))


if __name__ == "__main__":
    main()
