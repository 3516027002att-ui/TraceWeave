import json
from functools import lru_cache


def sign(x):
    return (x > 0) - (x < 0)


def nearest_k(import_d):
    # The filter excludes ties (abs(d) % 100 == 50), so this is exact.
    return (import_d + 50) // 100


def process_group(items):
    # items are (export_line, import_line, export_D, import_D),
    # already sorted by export_line ascending.
    n = len(items)
    rows = [[it[0], it[1]] for it in items]
    e = [it[2] for it in items]
    v = [it[3] for it in items]

    s = [[sign(v[j] - e[i]) for j in range(n)] for i in range(n)]
    truth = [s[i][i] for i in range(n)]

    # Single transposition of import assignments.
    changes = []
    for i in range(n):
        for j in range(i + 1, n):
            if s[i][j] != truth[i] or s[j][i] != truth[j]:
                changes.append([i, j])

    # Indices whose own symbol can change under some bijection.
    uncertain = []
    for i in range(n):
        if any(s[i][j] != truth[i] for j in range(n)):
            uncertain.append(i)

    # All inclusion-minimal subsets fixed with p[i] = i so that every
    # remaining bijection leaves all remaining symbols unchanged.
    valid_masks = []
    for mask in range(1 << n):
        ok = True
        for i in range(n):
            if (mask >> i) & 1:
                continue
            ti = truth[i]
            for j in range(n):
                if (mask >> j) & 1:
                    continue
                if s[i][j] != ti:
                    ok = False
                    break
            if not ok:
                break
        if ok:
            valid_masks.append(mask)

    masks = []
    for mask in valid_masks:
        minimal = True
        for sub in valid_masks:
            if sub != mask and (sub & mask) == sub:
                minimal = False
                break
        if minimal:
            masks.append(mask)

    # Adaptive query game.  State (I, J): unmatched export and import masks.
    # Returns (only-export queries, only-import queries, mixed queries).
    @lru_cache(maxsize=None)
    def solve(I, J):
        base = True
        ii = I
        while ii:
            lb_i = ii & -ii
            i = lb_i.bit_length() - 1
            ii ^= lb_i
            ref = None
            jj = J
            while jj:
                lb_j = jj & -jj
                j = lb_j.bit_length() - 1
                jj ^= lb_j
                val = s[i][j]
                if ref is None:
                    ref = val
                elif val != ref:
                    base = False
                    break
            if not base:
                break
        if base:
            return (0, 0, 0)

        I_list = []
        ii = I
        while ii:
            lb = ii & -ii
            I_list.append(lb.bit_length() - 1)
            ii ^= lb
        J_list = []
        jj = J
        while jj:
            lb = jj & -jj
            J_list.append(lb.bit_length() - 1)
            jj ^= lb

        best_i = 10 ** 9
        best_mix_from_i = 10 ** 9
        for i in I_list:
            ni = I ^ (1 << i)
            worst_i = -1
            worst_mix = -1
            for j in J_list:
                ci, cj, cm = solve(ni, J ^ (1 << j))
                if ci > worst_i:
                    worst_i = ci
                if cm > worst_mix:
                    worst_mix = cm
            cand_i = 1 + worst_i
            if cand_i < best_i:
                best_i = cand_i
            cand_mix = 1 + worst_mix
            if cand_mix < best_mix_from_i:
                best_mix_from_i = cand_mix

        best_j = 10 ** 9
        best_mix_from_j = 10 ** 9
        for j in J_list:
            nj = J ^ (1 << j)
            worst_j = -1
            worst_mix = -1
            for i in I_list:
                ci, cj, cm = solve(I ^ (1 << i), nj)
                if cj > worst_j:
                    worst_j = cj
                if cm > worst_mix:
                    worst_mix = cm
            cand_j = 1 + worst_j
            if cand_j < best_j:
                best_j = cand_j
            cand_mix = 1 + worst_mix
            if cand_mix < best_mix_from_j:
                best_mix_from_j = cand_mix

        return (best_i, best_j, min(best_mix_from_i, best_mix_from_j))

    full = (1 << n) - 1
    only_i, only_j, mixed_adaptive = solve(full, full)
    solve.cache_clear()

    # Non-adaptive preselect A (export queries) and B (import queries).
    # For a fixed p, the unqueried export set can be any r-subset of I\A
    # and the unqueried import set any r-subset of J\B, where
    # r = n - max(|A|, |B|).  If r <= 1 all signs are forced; otherwise
    # every row i not in A must be constant on all columns j not in B.
    best_pre = n
    for A in range(1 << n):
        a = A.bit_count()
        if a >= best_pre:
            continue
        for B in range(1 << n):
            b = B.bit_count()
            cost = a + b
            if cost >= best_pre:
                continue
            r = n - max(a, b)
            if r <= 1:
                valid = True
            else:
                valid = True
                for i in range(n):
                    if (A >> i) & 1:
                        continue
                    ref = None
                    for j in range(n):
                        if (B >> j) & 1:
                            continue
                        val = s[i][j]
                        if ref is None:
                            ref = val
                        elif val != ref:
                            valid = False
                            break
                    if not valid:
                        break
            if valid:
                best_pre = cost

    return {
        "rows": rows,
        "truth": truth,
        "changes": changes,
        "uncertain": uncertain,
        "masks": masks,
        "costs": [only_i, only_j, mixed_adaptive, best_pre],
    }


def main():
    with open("pairs.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    pairs = data["pairs"]
    groups = {}

    input_rows = len(pairs)
    same_not_true = 0
    non_int_d = 0
    import_rule_excluded = 0

    for row in pairs:
        month, ex_line, im_line, ex_parent, im_parent, same, ed, id_, other = row
        both_int = type(ed) is int and type(id_) is int
        if same is not True:
            same_not_true += 1
        if not both_int:
            non_int_d += 1
        if same is True and both_int and not (abs(id_) > 50 and abs(id_) % 100 != 50):
            import_rule_excluded += 1

        if same is True and both_int and abs(id_) > 50 and abs(id_) % 100 != 50:
            k = nearest_k(id_)
            key = (month, ex_parent, im_parent, k)
            groups.setdefault(key, []).append((ex_line, im_line, ed, id_))

    audit = []
    item_count = 0
    groups_over_7 = 0
    duplicate_lines = 0

    for key in sorted(groups):
        items = sorted(groups[key], key=lambda t: t[0])
        n = len(items)
        item_count += n
        if n > 7:
            groups_over_7 += 1
        ex_lines = [it[0] for it in items]
        im_lines = [it[1] for it in items]
        if len(ex_lines) != len(set(ex_lines)) or len(im_lines) != len(set(im_lines)):
            duplicate_lines += 1

        res = process_group(items)
        audit.append({
            "key": [key[0], key[1], key[2], key[3]],
            "rows": res["rows"],
            "truth": res["truth"],
            "changes": res["changes"],
            "uncertain": res["uncertain"],
            "masks": res["masks"],
            "costs": res["costs"],
        })

    with open("audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, separators=(",", ":"))

    missing = data.get("missing")
    missing_total = None
    missing_months = None
    if isinstance(missing, dict):
        missing_months = len(missing)
        if all(type(v) is int for v in missing.values()):
            missing_total = sum(missing.values())

    summary = {
        "groups": len(audit),
        "items": item_count,
        "input_rows": input_rows,
        "filtered_rows": item_count,
        "excluded_rows": input_rows - item_count,
        "anomalies": {
            "same_not_true": same_not_true,
            "non_int_D": non_int_d,
            "import_D_rule_excluded": import_rule_excluded,
            "groups_over_7": groups_over_7,
            "duplicate_lines_within_group": duplicate_lines,
            "missing_metadata_months": missing_months,
            "missing_metadata_total": missing_total,
        },
    }
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
