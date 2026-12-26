import json
import sys
import time

THRESHOLD = 5


def common_suffix_count(left, right):
    n = len(left)
    m = len(right)
    limit = n if n < m else m
    count = 0
    while count < limit and left[n - 1 - count] == right[m - 1 - count]:
        count += 1
    return count


def common_prefix_count(left, right):
    n = len(left)
    m = len(right)
    limit = n if n < m else m
    count = 0
    while count < limit and left[count] == right[count]:
        count += 1
    return count


def update_best(best, candidate_id, score):
    if score > best[0]:
        best[0] = score
        best[1] = [candidate_id]
    elif score == best[0]:
        best[1].append(candidate_id)


def finalize(best):
    score, ids = best
    if score < 0:
        return [0, []]
    if score >= THRESHOLD:
        return [score, sorted(ids)]
    return [score, []]


def main():
    started = time.perf_counter()
    comparisons = 0
    threshold_targets = 0
    error = None
    try:
        with open("words.json", "r", encoding="utf-8") as handle:
            data = json.load(handle)

        t_pool = data["t"]
        pools = {"a": data["a"], "b": data["b"]}
        result = {"a": {}, "b": {}}

        for target_id, target_pair in t_pool.items():
            target_left, target_right = target_pair
            target_reached = False

            for pool_name in ("a", "b"):
                candidates = pools[pool_name]
                best_l = [-1, []]
                best_r = [-1, []]
                best_lr = [-1, []]

                for candidate_id, candidate_pair in candidates.items():
                    candidate_left, candidate_right = candidate_pair
                    l_score = common_suffix_count(target_left, candidate_left)
                    r_score = common_prefix_count(target_right, candidate_right)
                    lr_score = l_score + r_score
                    comparisons += 1

                    update_best(best_l, candidate_id, l_score)
                    update_best(best_r, candidate_id, r_score)
                    update_best(best_lr, candidate_id, lr_score)

                l_entry = finalize(best_l)
                r_entry = finalize(best_r)
                lr_entry = finalize(best_lr)
                result[pool_name][target_id] = {
                    "L": l_entry,
                    "R": r_entry,
                    "LR": lr_entry,
                }

                if max(l_entry[0], r_entry[0], lr_entry[0]) >= THRESHOLD:
                    target_reached = True

            if target_reached:
                threshold_targets += 1

        with open("matched.json", "w", encoding="utf-8") as handle:
            json.dump(result, handle, ensure_ascii=False, separators=(",", ":"))
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"

    elapsed = time.perf_counter() - started
    print(f"comparisons={comparisons}")
    print(f"threshold_targets={threshold_targets}")
    print(f"elapsed_seconds={elapsed:.6f}")
    print(f"exception={error if error is not None else 'none'}")

    if error is not None:
        sys.exit(1)


if __name__ == "__main__":
    main()
