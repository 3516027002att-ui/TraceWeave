import os

for _name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_name] = "1"

import json
import sys
import traceback

import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
EPS = 1e-8
METHODS = ("b_T", "b_Tqwen0", "b_Tqwen12")


def valid_target(slot, m):
    j = slot.get("j")
    return (
        isinstance(j, int)
        and not isinstance(j, bool)
        and 0 <= j < m
    )


def main():
    with open(os.path.join(BASE, "answers.json"), encoding="utf-8") as f:
        answers = json.load(f)
    with open(os.path.join(BASE, "reader.json"), encoding="utf-8") as f:
        reader_data = json.load(f)

    output = {}
    total_rows = 0
    total_same = 0

    with np.load(os.path.join(BASE, "scores.npz"), allow_pickle=False) as scores_npz:
        for article, article_data in answers.items():
            m = int(article_data["m"])
            slots = article_data["slots"]
            n = len(slots)
            readers = {
                int(item["index"]): item
                for item in reader_data[article]
            }
            scores = [
                np.asarray(scores_npz[f"{article}_{method}"], dtype=np.float64)
                for method in METHODS
            ]
            for score in scores:
                if score.shape != (n, m):
                    raise ValueError(
                        f"shape mismatch for {article}: {score.shape} != {(n, m)}"
                    )

            article_rows = []
            for i in range(n):
                si = slots[i]
                if not valid_target(si, m):
                    continue
                a = int(si["j"])
                p_i = si["p"]
                for j in range(i + 1, n):
                    sj = slots[j]
                    if sj["p"] != p_i or not valid_target(sj, m):
                        continue
                    b = int(sj["j"])
                    same = bool(a == b)
                    safe = bool(
                        (not bool(si["risk"]))
                        and (not bool(sj["risk"]))
                        and (float(sj["at"]) - float(si["at"]) >= 8)
                    )
                    ri = readers[i]
                    rj = readers[j]
                    reader_both = bool(
                        (ri["choice"] == a) and (rj["choice"] == b)
                    )

                    method_results = []
                    for score in scores:
                        original = float(score[i, a]) + float(score[j, b])
                        swapped = float(score[i, b]) + float(score[j, a])
                        win_diff = original - swapped
                        if win_diff > EPS:
                            win = 1
                        elif win_diff < -EPS:
                            win = -1
                        else:
                            win = 0

                        preferences = 0
                        if float(score[i, a]) - float(score[i, b]) > EPS:
                            preferences += 1
                        if float(score[j, b]) - float(score[j, a]) > EPS:
                            preferences += 1

                        pick_i = int(np.argmax(score[i]))
                        pick_j = int(np.argmax(score[j]))
                        hits = int(pick_i == a) + int(pick_j == b)
                        picked_same = bool(pick_i == pick_j)

                        method_results.append(
                            [win, preferences, hits, picked_same]
                        )

                    article_rows.append(
                        [
                            i,
                            j,
                            same,
                            safe,
                            reader_both,
                            method_results[0],
                            method_results[1],
                            method_results[2],
                        ]
                    )
                    total_rows += 1
                    if same:
                        total_same += 1

            output[article] = article_rows

    with open(os.path.join(BASE, "repeat.json"), "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
        f.write("\n")

    print(f"rows={total_rows}")
    print(f"same_pairs={total_same}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        tb = traceback.format_exc()
        with open(os.path.join(BASE, "repeat.error.txt"), "w", encoding="utf-8") as f:
            f.write(tb)
        print(tb, file=sys.stderr)
        sys.exit(1)
