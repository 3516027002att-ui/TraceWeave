# cue.py
import json
import collections
import numpy as np

_KEYS = ("actual", "top_shared", "top_free", "allowed_free", "all_free")
_BOOT = 20000
_SEED = 241224


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _check_proposed(pair):
    assert pair is None or (
        isinstance(pair, list)
        and len(pair) == 2
        and (pair[0] is None or isinstance(pair[0], str))
        and (pair[1] is None or _is_int(pair[1]))
    )
    return pair


def _is_correct(prediction, target):
    if prediction is None:
        return False
    code, decision = prediction
    if code is None or decision is None:
        return False
    return code == target[0] and decision == target[1]


def _parse_item(raw):
    assert isinstance(raw, list) and len(raw) == 5
    pack, target, choices, baseline, actual = raw
    assert _is_int(pack)

    assert isinstance(target, list) and len(target) == 2
    assert isinstance(target[0], str) and _is_int(target[1])
    target_pair = (target[0], target[1])

    assert isinstance(choices, list)
    codes = set()
    signature = []
    for choice in choices:
        assert isinstance(choice, list) and len(choice) == 4
        code, decision, allowed, top = choice
        assert isinstance(code, str)
        assert decision is None or _is_int(decision)
        assert isinstance(allowed, bool)
        assert isinstance(top, bool)
        assert not top or allowed
        assert code not in codes
        codes.add(code)
        signature.append((code, decision, allowed, top))

    assert isinstance(baseline, list) and len(baseline) == 5
    for proposal in baseline:
        _check_proposed(proposal)
    _check_proposed(actual)

    return pack, target_pair, tuple(signature), baseline, actual


def _choice_sets(signature):
    top_pairs = set()
    allowed_pairs = set()
    all_pairs = set()
    for code, decision, allowed, top in signature:
        if decision is None:
            continue
        pair = (code, decision)
        all_pairs.add(pair)
        if allowed:
            allowed_pairs.add(pair)
        if top:
            top_pairs.add(pair)
    return top_pairs, allowed_pairs, all_pairs


def _resample_means(rate_vector, indices):
    rows, cols = indices.shape
    result = np.empty(rows, dtype=np.float64)
    rates = np.asarray(rate_vector, dtype=np.float64)
    step = max(1, min(rows, 4_000_000 // max(cols, 1)))
    for start in range(0, rows, step):
        stop = min(rows, start + step)
        result[start:stop] = rates[indices[start:stop]].mean(axis=1)
    return result


def _process_experiment(experiment):
    assert isinstance(experiment, list) and len(experiment) > 0

    seen_group_ids = set()
    paper_total = collections.defaultdict(int)

    total_correct = {key: 0 for key in _KEYS}
    qualifying_groups = {key: [] for key in _KEYS}
    qualifying_counts = {key: collections.defaultdict(int) for key in _KEYS}
    baseline_qualifying_counts = [
        collections.defaultdict(int) for _ in range(5)
    ]

    for raw_group in experiment:
        assert isinstance(raw_group, list) and len(raw_group) == 3
        paper, group_id, raw_items = raw_group
        assert _is_int(paper) and _is_int(group_id)
        assert group_id not in seen_group_ids
        seen_group_ids.add(group_id)
        assert isinstance(raw_items, list)

        paper_total[paper] += 1

        packs = collections.defaultdict(list)
        for raw_item in raw_items:
            pack, target, signature, baseline, actual = _parse_item(raw_item)
            packs[pack].append((target, signature, baseline, actual))

        group_correct = {key: 0 for key in _KEYS}
        group_ok = {key: True for key in _KEYS}
        baseline_group_ok = [True] * 5

        for rows in packs.values():
            signature0 = rows[0][1]
            for row in rows[1:]:
                assert row[1] == signature0

            top_pairs, allowed_pairs, all_pairs = _choice_sets(signature0)
            target_counts = collections.Counter()

            for target, _signature, baseline, actual in rows:
                target_counts[target] += 1

                if _is_correct(actual, target):
                    group_correct["actual"] += 1
                else:
                    group_ok["actual"] = False

                if target in top_pairs:
                    group_correct["top_free"] += 1
                else:
                    group_ok["top_free"] = False

                if target in allowed_pairs:
                    group_correct["allowed_free"] += 1
                else:
                    group_ok["allowed_free"] = False

                if target in all_pairs:
                    group_correct["all_free"] += 1
                else:
                    group_ok["all_free"] = False

                for b in range(5):
                    if not _is_correct(baseline[b], target):
                        baseline_group_ok[b] = False

            pack_best = 0
            for pair in top_pairs:
                count = target_counts.get(pair, 0)
                if count > pack_best:
                    pack_best = count
            group_correct["top_shared"] += pack_best

            if len(target_counts) == 1:
                sole_target = next(iter(target_counts))
                if sole_target not in top_pairs:
                    group_ok["top_shared"] = False
            else:
                group_ok["top_shared"] = False

        for key in _KEYS:
            total_correct[key] += group_correct[key]
            if group_ok[key]:
                qualifying_groups[key].append(group_id)
                qualifying_counts[key][paper] += 1

        for b in range(5):
            if baseline_group_ok[b]:
                baseline_qualifying_counts[b][paper] += 1

    papers = sorted(paper_total.keys())
    P = len(papers)
    assert P > 0

    rates = {}
    for key in _KEYS:
        rates[key] = [
            float(qualifying_counts[key][paper]) / paper_total[paper]
            for paper in papers
        ]

    baseline_rates = []
    for b in range(5):
        baseline_rates.append([
            float(baseline_qualifying_counts[b][paper]) / paper_total[paper]
            for paper in papers
        ])

    baseline_means = [sum(values) / P for values in baseline_rates]
    best = float(max(baseline_means))

    result = {}
    baseline_best_resampled = None

    for key in _KEYS:
        rng = np.random.default_rng(_SEED)
        indices = rng.integers(P, size=(_BOOT, P))

        if baseline_best_resampled is None:
            best_resampled = None
            for b in range(5):
                means = _resample_means(baseline_rates[b], indices)
                if best_resampled is None:
                    best_resampled = means
                else:
                    best_resampled = np.maximum(best_resampled, means)
            baseline_best_resampled = best_resampled

        key_resampled = _resample_means(rates[key], indices)
        differences = key_resampled - baseline_best_resampled
        low, high = np.quantile(differences, [0.025, 0.975])

        result[key] = {
            "n": int(total_correct[key]),
            "groups": sorted(int(group_id) for group_id in qualifying_groups[key]),
            "rates": [float(value) for value in rates[key]],
            "best": best,
            "interval": [float(low), float(high)],
        }

    return result


def main():
    with open("data.json", "r", encoding="utf-8") as source:
        experiments = json.load(source)

    assert isinstance(experiments, list)

    output = [_process_experiment(experiment) for experiment in experiments]

    with open("cues.json", "x", encoding="utf-8") as destination:
        json.dump(output, destination, ensure_ascii=False)


if __name__ == "__main__":
    main()
