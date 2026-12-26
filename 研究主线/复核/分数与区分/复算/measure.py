import json
from pathlib import Path


MODELS = ("dec", "qwen", "bloom", "smol")
LABELED_SETS = ("", "c", "j", "cj", "cjf", "cjr", "cjfr")
BLIND_SETS = ("", "c", "cj")
SMALL_DIFF_LIMIT = 1e-8


def label_for(t, f, m, r):
    if t == 0:          # A
        return f == 0
    if t == 1:          # B
        return m == 0
    if t == 2:          # C
        return m == 0 or r == 1
    return m == 1 and r == 1  # D


def true_masks():
    masks = []
    for t in range(4):
        mask = 0
        for f in range(2):
            for m in range(2):
                for r in range(2):
                    if label_for(t, f, m, r):
                        mask |= 1 << (4 * f + 2 * m + r)
        masks.append(mask)
    return masks


def fixed_key(b, f, m, r, index_set):
    c, j = divmod(b, 6)
    out = []
    for ch in index_set:
        if ch == "c":
            out.append(c)
        elif ch == "j":
            out.append(j)
        elif ch == "f":
            out.append(f)
        elif ch == "r":
            out.append(r)
    return tuple(out)


def records_for_q(scores, q):
    records = []
    for b in range(12):
        c, j = divmod(b, 6)
        for f in range(2):
            for m in range(2):
                for r in range(2):
                    value = float(scores[b][q][f][m][r])
                    records.append((b, c, j, f, m, r, value))
    return records


def build_labeled(data, true_by_q):
    labeled = []
    min_gap_by_q = []
    small_count_by_q = []
    min_gap_by_q_set = {s: [] for s in LABELED_SETS}

    for q in range(8):
        t = q % 4
        records = records_for_q(data, q)
        q_labeled = {}
        q_min_positive = None
        q_small_count = 0
        set_min_positive = {s: None for s in LABELED_SETS}

        for index_set in LABELED_SETS:
            groups = {}
            for rec in records:
                b, c, j, f, m, r, value = rec
                key = fixed_key(b, f, m, r, index_set)
                groups.setdefault(key, []).append(rec)

            items = []
            for key in sorted(groups):
                group = groups[key]
                min_pos = None
                min_pos_addr = None
                max_neg = None
                max_neg_addr = None

                for b, c, j, f, m, r, value in group:
                    if label_for(t, f, m, r):
                        if min_pos is None or value < min_pos:
                            min_pos = value
                            min_pos_addr = [b, f, m, r]
                    else:
                        if max_neg is None or value > max_neg:
                            max_neg = value
                            max_neg_addr = [b, f, m, r]

                if min_pos is None:
                    item = [None, max_neg, None, None, max_neg_addr]
                elif max_neg is None:
                    item = [min_pos, None, None, min_pos_addr, None]
                else:
                    diff = min_pos - max_neg
                    item = [min_pos, max_neg, diff, min_pos_addr, max_neg_addr]
                    if diff > 0.0:
                        if q_min_positive is None or diff < q_min_positive:
                            q_min_positive = diff
                        if set_min_positive[index_set] is None or diff < set_min_positive[index_set]:
                            set_min_positive[index_set] = diff
                        if diff <= SMALL_DIFF_LIMIT:
                            q_small_count += 1
                items.append(item)
            q_labeled[index_set] = items

        labeled.append(q_labeled)
        min_gap_by_q.append(q_min_positive)
        small_count_by_q.append(q_small_count)
        for index_set in LABELED_SETS:
            min_gap_by_q_set[index_set].append(set_min_positive[index_set])

    stats = {
        "min_positive_gap_by_q": min_gap_by_q,
        "small_positive_gap_by_q": small_count_by_q,
        "small_positive_gap_total": sum(small_count_by_q),
        "min_positive_gap_by_q_and_index_set": min_gap_by_q_set,
    }
    return labeled, stats


def group_masks(items):
    total = [0] * 8
    for value, bit in items:
        total[bit] += 1

    ordered = sorted(items, key=lambda x: x[0], reverse=True)
    yes = [0] * 8
    masks = {0}  # all-no threshold
    i = 0
    n = len(ordered)
    while i < n:
        value = ordered[i][0]
        while i < n and ordered[i][0] == value:
            yes[ordered[i][1]] += 1
            i += 1

        valid = True
        for p in range(8):
            if yes[p] != 0 and yes[p] != total[p]:
                valid = False
                break
        if valid:
            mask = 0
            for p in range(8):
                if total[p] > 0 and yes[p] == total[p]:
                    mask |= 1 << p
            masks.add(mask)
    return masks


def blind_masks_for_q(data, q):
    records = records_for_q(data, q)
    result = {}
    for index_set in BLIND_SETS:
        groups = {}
        for b, c, j, f, m, r, value in records:
            key = fixed_key(b, f, m, r, index_set)
            bit = 4 * f + 2 * m + r
            groups.setdefault(key, []).append((value, bit))

        common = None
        for key in groups:
            candidate = group_masks(groups[key])
            if common is None:
                common = set(candidate)
            else:
                common &= candidate
        result[index_set] = sorted(common if common is not None else set())
    return result


def fixed_summary(triples):
    if not triples:
        empty = {"always_1": None, "always_0": None}
        return {
            "B": dict(empty),
            "C": dict(empty),
            "D": dict(empty),
            "all_questions": dict(empty),
        }

    per_mask = []
    for idx in range(3):
        always_1 = 0xFF
        always_0 = 0xFF
        for triple in triples:
            value = triple[idx]
            always_1 &= value
            always_0 &= (~value) & 0xFF
        per_mask.append((always_1, always_0))

    all_always_1 = 0xFF
    all_always_0 = 0xFF
    for triple in triples:
        for value in triple:
            all_always_1 &= value
            all_always_0 &= (~value) & 0xFF

    return {
        "B": {"always_1": per_mask[0][0], "always_0": per_mask[0][1]},
        "C": {"always_1": per_mask[1][0], "always_0": per_mask[1][1]},
        "D": {"always_1": per_mask[2][0], "always_0": per_mask[2][1]},
        "all_questions": {
            "always_1": all_always_1,
            "always_0": all_always_0,
        },
    }


def collection_object(triples, true_triple):
    ordered = sorted(triples)
    return {
        "all": [list(t) for t in ordered],
        "count": len(ordered),
        "contains_true": true_triple in ordered,
        "fixed": fixed_summary(ordered),
    }


def build_blind(data, true_quad):
    true_a, true_b, true_c, true_d = true_quad
    true_triple = (true_b, true_c, true_d)
    blind = {}

    masks_by_q_all_sets = {s: [] for s in BLIND_SETS}
    for q in range(8):
        per_q = blind_masks_for_q(data, q)
        for s in BLIND_SETS:
            masks_by_q_all_sets[s].append(per_q[s])

    for s in BLIND_SETS:
        by_q = masks_by_q_all_sets[s]
        by_t = [
            sorted(set(by_q[t]) & set(by_q[t + 4]))
            for t in range(4)
        ]

        laws = []
        for b_mask in by_t[1]:
            for c_mask in by_t[2]:
                if (b_mask & c_mask) != b_mask:
                    continue
                for d_mask in by_t[3]:
                    if d_mask == (c_mask & (~b_mask & 0xFF)):
                        laws.append((b_mask, c_mask, d_mask))
        laws = sorted(set(laws))

        support = [
            triple for triple in laws
            if triple[0] != 0 and triple[2] != 0 and triple[1] != 0xFF
        ]
        sizes = [
            triple for triple in support
            if bin(triple[0]).count("1") == 4
            and bin(triple[1]).count("1") == 6
            and bin(triple[2]).count("1") == 2
        ]

        blind[s] = {
            "by_q": by_q,
            "by_t": by_t,
            "laws": collection_object(laws, true_triple),
            "support": collection_object(support, true_triple),
            "sizes": collection_object(sizes, true_triple),
            "true_masks": [true_a, true_b, true_c, true_d],
            "true_masks_by_t": {
                "A": true_a,
                "B": true_b,
                "C": true_c,
                "D": true_d,
            },
        }
    return blind


def main():
    base = Path(__file__).resolve().parent
    input_path = base / "scores.json"
    output_path = base / "result.json"

    with input_path.open("r", encoding="utf-8") as fh:
        scores = json.load(fh)

    true_quad = true_masks()
    result = {}
    for model in MODELS:
        data = scores[model]
        labeled, gap_stats = build_labeled(data, true_quad)
        blind = build_blind(data, true_quad)
        result[model] = {
            "labeled": labeled,
            "blind": blind,
            "gap_statistics": gap_stats,
        }

    with output_path.open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2, allow_nan=False)
        fh.write("\n")

    print(str(output_path))
    for model in MODELS:
        entry = result[model]
        laws_counts = [
            entry["blind"][s]["laws"]["count"]
            for s in BLIND_SETS
        ]
        support_counts = [
            entry["blind"][s]["support"]["count"]
            for s in BLIND_SETS
        ]
        sizes_counts = [
            entry["blind"][s]["sizes"]["count"]
            for s in BLIND_SETS
        ]
        labeled_entries = sum(
            len(entry["labeled"][q][s])
            for q in range(8)
            for s in LABELED_SETS
        )
        print(
            model,
            "labeled_entries={}".format(labeled_entries),
            "small_positive_gap_total={}".format(
                entry["gap_statistics"]["small_positive_gap_total"]
            ),
            "laws={}".format(laws_counts),
            "support={}".format(support_counts),
            "sizes={}".format(sizes_counts),
        )


if __name__ == "__main__":
    main()
