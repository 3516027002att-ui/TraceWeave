import json


def build_orientation_lists():
    orient = {}
    for i in range(8):
        for j in range(8):
            if i == j:
                continue
            orient[(i, j)] = [
                y for y in range(256)
                if ((y >> i) & 1) == 1 and ((y >> j) & 1) == 0
            ]
    return orient


def min_cover(group_masks, full_mask):
    all_mask = (1 << 256) - 1
    universe = all_mask ^ full_mask
    if universe == 0:
        return []

    n = len(group_masks)
    elims = [all_mask ^ m for m in group_masks]

    suffix = [0] * (n + 1)
    for idx in range(n - 1, -1, -1):
        suffix[idx] = suffix[idx + 1] | elims[idx]

    def pc(x):
        return bin(x).count("1")

    def dfs(start, remaining, covered):
        if covered == universe:
            return []
        if remaining == 0:
            return None
        if (covered | suffix[start]) != universe:
            return None

        uncovered = universe & ~covered
        max_gain = 0
        for idx in range(start, n):
            gain = pc(elims[idx] & uncovered)
            if gain > max_gain:
                max_gain = gain
        if max_gain == 0:
            return None
        if (pc(uncovered) + max_gain - 1) // max_gain > remaining:
            return None

        for idx in range(start, n):
            new_covered = covered | elims[idx]
            if new_covered == covered:
                continue
            if (new_covered | suffix[idx + 1]) != universe:
                continue
            if remaining == 1:
                if new_covered == universe:
                    return [idx]
                continue
            sub = dfs(idx + 1, remaining - 1, new_covered)
            if sub is not None:
                return [idx] + sub
        return None

    for length in range(1, n + 1):
        ans = dfs(0, length, 0)
        if ans is not None:
            return ans
    return None


def main():
    with open("scores.json", "r", encoding="utf-8") as f:
        scores = json.load(f)

    pop = [bin(x).count("1") for x in range(8)]
    pairs_by_k = {}
    for k in (1, 2, 3):
        pairs = []
        for i in range(8):
            for j in range(i + 1, 8):
                d = pop[i ^ j]
                if 1 <= d <= k:
                    pairs.append((i, j))
        pairs_by_k[k] = pairs

    orient = build_orientation_lists()
    out = {}

    for model, model_data in scores.items():
        err_cache = {}
        allowed_bits = {}

        for b in range(12):
            for q in range(8):
                arr = model_data[b][q]
                sc = []
                for i in range(8):
                    f = (i >> 2) & 1
                    m = (i >> 1) & 1
                    r = i & 1
                    sc.append(arr[f][m][r])

                for k in (1, 2, 3):
                    E = [0] * 256
                    for (i, j) in pairs_by_k[k]:
                        si = sc[i]
                        sj = sc[j]
                        if si <= sj:
                            for y in orient[(i, j)]:
                                E[y] += 1
                        if sj <= si:
                            for y in orient[(j, i)]:
                                E[y] += 1
                    err_cache[(b, q, k)] = E

                    if k == 1:
                        mask = 0
                        for y in range(256):
                            if E[y] == 0:
                                mask |= 1 << y
                        allowed_bits[(b, q)] = mask

        model_out = {}
        allowed_store = {}

        for t in range(4):
            t_out = {}
            for w in range(3):
                w_out = {}
                if w == 0:
                    group_specs = [(b, t) for b in range(12)]
                elif w == 1:
                    group_specs = [(b, t + 4) for b in range(12)]
                else:
                    group_specs = [(b, t) for b in range(12)] + [
                        (b, t + 4) for b in range(12)
                    ]

                for k in (1, 2, 3):
                    E_total = [0] * 256
                    for (b, q) in group_specs:
                        Eg = err_cache[(b, q, k)]
                        for y in range(256):
                            E_total[y] += Eg[y]

                    allowed = [y for y in range(256) if E_total[y] == 0]
                    obj = {"allowed": allowed, "errors": E_total}

                    if w == 2 and k == 1:
                        group_masks = []
                        for g in range(24):
                            if g < 12:
                                b = g
                                q = t
                            else:
                                b = g - 12
                                q = t + 4
                            group_masks.append(allowed_bits[(b, q)])

                        full_mask = (1 << 256) - 1
                        for gm in group_masks:
                            full_mask &= gm
                        obj["minimum"] = min_cover(group_masks, full_mask)

                        universe_solutions = [
                            y for y in allowed if y != 0 and y != 255
                        ]
                        edges = []
                        for i in range(8):
                            for j in range(i + 1, 8):
                                if pop[i ^ j] == 1:
                                    vals = sorted(set(
                                        ((y >> j) & 1) - ((y >> i) & 1)
                                        for y in universe_solutions
                                    ))
                                    edges.append([i, j, vals])
                        obj["edges"] = edges

                    w_out[str(k)] = obj

                    if w == 2:
                        allowed_store[(t, k)] = allowed

                t_out[str(w)] = w_out
            model_out[str(t)] = t_out

        joint = {}
        for k in (1, 2, 3):
            A1 = allowed_store[(1, k)]
            A2 = allowed_store[(2, k)]
            A3set = set(allowed_store[(3, k)])
            triples = []
            for B in A1:
                if B == 0:
                    continue
                for C in A2:
                    if C == 255:
                        continue
                    if (B & C) != B:
                        continue
                    D = C ^ B
                    if D == 0:
                        continue
                    if D in A3set:
                        triples.append([B, C, D])
            triples.sort()
            joint[str(k)] = triples

        model_out["joint"] = joint
        out[model] = model_out

    with open("near.json", "x", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, allow_nan=False)


if __name__ == "__main__":
    main()
