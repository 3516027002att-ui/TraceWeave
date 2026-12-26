import json
import time
from collections import defaultdict


EPS = 0.0001


def main():
    started = time.perf_counter()

    with open("verified.json", "r", encoding="utf-8") as handle:
        verified = json.load(handle)

    rows = []
    anomalies = 0

    for model, model_data in verified.items():
        details = sorted(model_data["details"], key=lambda item: item["g"])

        for detail in details:
            g = detail["g"]
            truth = detail["truth"]
            scores = detail["scores"]

            if len(truth) != 8 or len(scores) != 8:
                raise ValueError(f"{model} g={g}: expected 8 rows for truth and scores")
            if any(len(row) != 6 for row in truth):
                raise ValueError(f"{model} g={g}: expected truth with 6 columns")
            if any(len(row) != 8 for row in scores):
                raise ValueError(f"{model} g={g}: expected scores with 8 columns")

            if any(
                truth[row_index][col] != truth[row_index][col + 3]
                for row_index in range(8)
                for col in range(3)
            ):
                anomalies += 1

            pairs_by_candidate = {}

            for candidate in range(3):
                other_columns = [col for col in range(3) if col != candidate]
                groups = defaultdict(list)

                for row_index, truth_row in enumerate(truth):
                    bit = truth_row[candidate]
                    if bit not in (0, 1):
                        raise ValueError(f"{model} g={g}: non-binary truth value")
                    group_key = (
                        truth_row[other_columns[0]],
                        truth_row[other_columns[1]],
                    )
                    groups[group_key].append((bit, row_index))

                if len(groups) != 4 or any(len(items) != 2 for items in groups.values()):
                    raise ValueError(
                        f"{model} g={g} candidate={candidate}: "
                        "grouping does not form exactly four pairs"
                    )

                pairs = []
                for group_key in sorted(groups):
                    ordered = sorted(groups[group_key])
                    (low_bit, low_row), (high_bit, high_row) = ordered
                    if low_bit != 0 or high_bit != 1:
                        raise ValueError(
                            f"{model} g={g} candidate={candidate}: "
                            "pair does not contain one low and one high row"
                        )
                    pairs.append((low_row, high_row))

                pairs_by_candidate[candidate] = pairs

            for q in range(8):
                for candidate in range(3):
                    deltas = []
                    up_count = 0
                    cross_count = 0

                    for low_row, high_row in pairs_by_candidate[candidate]:
                        low_score = scores[low_row][q]
                        high_score = scores[high_row][q]
                        delta = high_score - low_score
                        deltas.append(delta)

                        if delta > EPS:
                            up_count += 1
                        if low_score < -EPS and high_score > EPS:
                            cross_count += 1

                    squares = sum(delta * delta for delta in deltas) / 4.0
                    rows.append(
                        {
                            "model": model,
                            "g": g,
                            "q": q,
                            "i": candidate,
                            "squares": squares,
                            "up": up_count,
                            "cross": cross_count,
                        }
                    )

    with open("singles.json", "x", encoding="utf-8") as handle:
        json.dump(rows, handle, ensure_ascii=False, separators=(",", ":"))

    elapsed = time.perf_counter() - started
    print(
        json.dumps(
            {"count": len(rows), "anomalies": anomalies, "seconds": elapsed},
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
