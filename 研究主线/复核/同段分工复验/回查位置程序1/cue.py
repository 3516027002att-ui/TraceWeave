import json

INF = 10 ** 9


def _reject_constant(value):
    raise ValueError("invalid JSON constant: " + value)


def validate_anon(data):
    if type(data) is not list or len(data) != 408:
        raise ValueError("anon.json must be a list of 408 paragraphs")

    total_mentions = 0

    for paragraph in data:
        if type(paragraph) is not list or len(paragraph) != 3:
            raise ValueError("invalid paragraph")

        n, ids, six = paragraph

        if type(n) is not int or not (2 <= n <= 24):
            raise ValueError("invalid n")

        if type(ids) is not list or not (1 <= len(ids) <= 18):
            raise ValueError("invalid ids")

        seen = set()
        next_gid = 0

        for gid in ids:
            if type(gid) is not int:
                raise ValueError("invalid group id")
            if gid in seen:
                continue
            if gid != next_gid or next_gid >= 5:
                raise ValueError("invalid dense group ids")
            seen.add(gid)
            next_gid += 1

        g = next_gid
        if not (1 <= g <= 5) or g > n:
            raise ValueError("invalid group count")

        r = len(ids)
        total_mentions += r

        if type(six) is not list or len(six) != 6:
            raise ValueError("invalid six variants")

        for variant in six:
            if type(variant) is not list or len(variant) != r:
                raise ValueError("invalid variant length")

            for allowed in variant:
                if type(allowed) is not list or not allowed:
                    raise ValueError("invalid allowed list")

                prev = -1
                for col in allowed:
                    if type(col) is not int or not (0 <= col < n):
                        raise ValueError("invalid column id")
                    if col <= prev:
                        raise ValueError("allowed list not sorted unique")
                    prev = col

    if total_mentions != 637:
        raise ValueError("total mentions must be 637")


def make_budget(mincost, budget, size):
    bad = []

    for S in range(1, size):
        if mincost[S] <= budget:
            minimal = True
            for B in bad:
                if (B & S) == B:
                    minimal = False
                    break
            if minimal:
                bad.append(S)

    if not bad:
        return [[], [0]]

    best = None
    audit = []

    for M in range(1, size):
        pc = M.bit_count()
        if best is not None and pc > best:
            continue

        hits = True
        for S in bad:
            if (M & S) == 0:
                hits = False
                break

        if hits:
            if best is None or pc < best:
                best = pc
                audit = [M]
            else:
                audit.append(M)

    if bad != sorted(set(bad)):
        raise RuntimeError("bad masks are not sorted distinct")
    if audit != sorted(set(audit)):
        raise RuntimeError("audit masks are not sorted distinct")
    if not audit:
        raise RuntimeError("audit is empty")

    for M in audit:
        if M.bit_count() != best:
            raise RuntimeError("audit cardinality mismatch")
        for S in bad:
            if (M & S) == 0:
                raise RuntimeError("audit mask misses a bad mask")

    for M in range(1, size):
        if M.bit_count() < best:
            for S in bad:
                if (M & S) == 0:
                    break
            else:
                raise RuntimeError("audit is not minimum cardinality")

    return [bad, audit]


def solve_variant(n, ids, variant, g):
    costs = [[0] * n for _ in range(g)]

    for i in range(len(ids)):
        row = costs[ids[i]]
        for c in range(n):
            row[c] += 1
        for c in variant[i]:
            row[c] -= 1

    size = 1 << g
    full = size - 1

    dp = [INF] * size
    cnt = [0] * size
    dp[0] = 0
    cnt[0] = 1

    preds = []

    for c in range(n):
        pred = [-1] * size

        for mask in range(full - 1, -1, -1):
            base = dp[mask]
            if base == INF:
                continue

            base_cnt = cnt[mask]
            rem = full ^ mask

            while rem:
                bit = rem & -rem
                gid = bit.bit_length() - 1
                nm = mask | bit
                val = base + costs[gid][c]
                old = dp[nm]

                if val < old:
                    dp[nm] = val
                    cnt[nm] = base_cnt
                    pred[nm] = gid
                elif val == old:
                    cnt[nm] += base_cnt

                rem ^= bit

        preds.append(pred)

    m = dp[full]
    t = cnt[full]

    if t != 1:
        return [m, t, None, None, None]

    x = [0] * g
    mask = full

    for c in range(n - 1, -1, -1):
        gid = preds[c][mask]
        if gid != -1:
            x[gid] = c
            mask ^= 1 << gid

    if mask != 0:
        raise RuntimeError("witness reconstruction failed")
    if len(set(x)) != g or any(c < 0 or c >= n for c in x):
        raise RuntimeError("invalid witness columns")
    if sum(costs[gid][x[gid]] for gid in range(g)) != m:
        raise RuntimeError("witness cost mismatch")

    orig = [-1] * n
    for gid in range(g):
        orig[x[gid]] = gid

    dp2 = [INF] * (size * size)
    dp2[0] = 0

    for c in range(n):
        oc = orig[c]

        for ass in range(full - 1, -1, -1):
            rem = full ^ ass
            base_ass = ass * size
            chg = ass

            while True:
                base = dp2[base_ass + chg]

                if base != INF:
                    rb = rem

                    while rb:
                        bit = rb & -rb
                        gid = bit.bit_length() - 1
                        nass = ass | bit

                        if gid == oc:
                            nchg = chg
                        else:
                            nchg = chg | bit

                        idx = nass * size + nchg
                        val = base + costs[gid][c]

                        if val < dp2[idx]:
                            dp2[idx] = val

                        rb ^= bit

                if chg == 0:
                    break
                chg = (chg - 1) & ass

    base_full = full * size
    mincost = dp2[base_full:base_full + size]

    if mincost[0] != m:
        raise RuntimeError("changed-set DP verification failed")

    for S in range(1, size):
        if mincost[S] <= m:
            raise RuntimeError("non-unique minimizer detected")

    A = make_budget(mincost, m + 1, size)
    B = make_budget(mincost, m + 2, size)

    return [m, 1, x, A, B]


def main():
    with open("anon.json", "r", encoding="utf-8") as f:
        data = json.load(f, parse_constant=_reject_constant)

    validate_anon(data)

    output = []

    for paragraph in data:
        n, ids, six = paragraph
        g = max(ids) + 1
        output.append([solve_variant(n, ids, variant, g) for variant in six])

    with open("cues.json", "x", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
