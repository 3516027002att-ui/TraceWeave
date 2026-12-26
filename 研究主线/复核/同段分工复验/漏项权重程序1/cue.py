import json
import math
from itertools import combinations, permutations


def validate_input(data):
    assert isinstance(data, list) and len(data) == 408
    total_mentions = 0
    for para in data:
        assert isinstance(para, list) and len(para) == 3
        n, ids, six = para
        assert isinstance(n, int) and not isinstance(n, bool)
        assert 2 <= n <= 24
        assert isinstance(ids, list) and 1 <= len(ids) <= 18
        r = len(ids)
        total_mentions += r
        g = 0
        seen = set()
        for x in ids:
            assert isinstance(x, int) and not isinstance(x, bool)
            assert 0 <= x <= 4
            if x not in seen:
                assert x == g
                seen.add(x)
                g += 1
            else:
                assert x < g
        assert 1 <= g <= 5 and g <= n
        assert isinstance(six, list) and len(six) == 6
        for variant in six:
            assert isinstance(variant, list) and len(variant) == r
            for cand in variant:
                assert isinstance(cand, list) and len(cand) >= 1
                prev = -1
                for c in cand:
                    assert isinstance(c, int) and not isinstance(c, bool)
                    assert 0 <= c < n
                    assert c > prev
                    prev = c
    assert total_mentions == 637


def build_group_data(r, ids, g):
    group_inds = [[] for _ in range(g)]
    for i, gi in enumerate(ids):
        group_inds[gi].append(i)
    low_bits = min(r, 9)
    high_bits = r - low_bits
    low_size = 1 << low_bits
    high_size = 1 << high_bits
    low_maps = []
    high_maps = []
    for gi in range(g):
        local_bit = [0] * r
        for j, pos in enumerate(group_inds[gi]):
            local_bit[pos] = 1 << j
        lo = [0] * low_size
        for m in range(1, low_size):
            lsb = m & -m
            idx = lsb.bit_length() - 1
            lo[m] = lo[m ^ lsb] | local_bit[idx]
        hi = [0] * high_size
        for m in range(1, high_size):
            lsb = m & -m
            idx = lsb.bit_length() - 1
            hi[m] = hi[m ^ lsb] | local_bit[low_bits + idx]
        low_maps.append(lo)
        high_maps.append(hi)
    return group_inds, low_bits, low_maps, high_maps


def count_and_choices(allowed, n, g, state_field_masks, field_col_bits):
    states = 1 << g
    dp = [0] * states
    dp[0] = 1
    upacked = [0] * states
    group_bits = [1 << i for i in range(g)]
    for c in range(n):
        colbit = 1 << c
        avail = []
        for i in range(g):
            if allowed[i] & colbit:
                avail.append(i)
        if not avail:
            continue
        ndp = dp[:]
        nupacked = upacked[:]
        for s in range(states):
            cnt = dp[s]
            if cnt == 0:
                continue
            for i in avail:
                gb = group_bits[i]
                if s & gb:
                    continue
                t = s | gb
                ndp[t] += cnt
                val = (upacked[s] & state_field_masks[s]) | field_col_bits[i][c]
                nupacked[t] |= val
        dp = ndp
        upacked = nupacked
    full = states - 1
    cnt = dp[full]
    packed = upacked[full]
    field_mask = (1 << n) - 1
    choices = []
    for i in range(g):
        bits = (packed >> (i * n)) & field_mask
        choices.append([c for c in range(n) if (bits >> c) & 1])
    return cnt, choices


def solve_variant_standard(r, n, g, variant, group_inds, low_bits,
                           low_maps, high_maps, sub_prev, sub_idx, sub_pop,
                           state_field_masks, field_col_bits):
    allmask = (1 << n) - 1
    low_mask = (1 << low_bits) - 1
    cand_masks = []
    for cand in variant:
        cm = 0
        for c in cand:
            cm |= 1 << c
        cand_masks.append(cm)
    tabs = []
    full_locals = []
    for gi in range(g):
        inds = group_inds[gi]
        rg = len(inds)
        size = 1 << rg
        tab = [0] * size
        tab[0] = allmask
        for m in range(1, size):
            lsb = m & -m
            j = lsb.bit_length() - 1
            tab[m] = tab[m ^ lsb] & cand_masks[inds[j]]
        tabs.append(tab)
        full_locals.append(size - 1)
    states = 1 << g
    mins = []
    results = []
    bit_values = [1 << i for i in range(r)]
    hall_unions = [0] * states
    for k in range(r + 1):
        for combo in combinations(range(r), k):
            mask = 0
            for i in combo:
                mask |= bit_values[i]
            skipped = False
            for known in mins:
                if (mask & known) == known:
                    skipped = True
                    break
            if skipped:
                continue
            low = mask & low_mask
            high = mask >> low_bits
            allowed = [0] * g
            for gi in range(g):
                lm = low_maps[gi][low] | high_maps[gi][high]
                allowed[gi] = tabs[gi][full_locals[gi] ^ lm]
            feasible = True
            for s in range(1, states):
                u = hall_unions[sub_prev[s]] | allowed[sub_idx[s]]
                if u.bit_count() < sub_pop[s]:
                    feasible = False
                    break
                hall_unions[s] = u
            if not feasible:
                continue
            cnt, choices = count_and_choices(
                allowed, n, g, state_field_masks, field_col_bits
            )
            assert cnt > 0
            result = [mask, cnt, choices]
            results.append(result)
            if mask == 0:
                return [result]
            mins.append(mask)
    results.sort(key=lambda x: x[0])
    return results


def solve_variant_perm(r, n, g, ids, variant, perms):
    cand_masks = []
    for cand in variant:
        cm = 0
        for c in cand:
            cm |= 1 << c
        cand_masks.append(cm)
    counts = {}
    choice_masks = {}
    for perm in perms:
        mask = 0
        for i in range(r):
            if not ((cand_masks[i] >> perm[ids[i]]) & 1):
                mask |= 1 << i
        counts[mask] = counts.get(mask, 0) + 1
        ch = choice_masks.get(mask)
        if ch is None:
            ch = [0] * g
            choice_masks[mask] = ch
        for gi in range(g):
            ch[gi] |= 1 << perm[gi]
    achievable = list(counts)
    minimal = []
    for m in achievable:
        is_minimal = True
        for s in achievable:
            if s != m and (s & m) == s:
                is_minimal = False
                break
        if is_minimal:
            minimal.append(m)
    minimal.sort()
    results = []
    for m in minimal:
        chmask = choice_masks[m]
        choices = []
        for gi in range(g):
            bits = chmask[gi]
            choices.append([c for c in range(n) if (bits >> c) & 1])
        results.append([m, counts[m], choices])
    return results


def process_paragraph(para):
    n, ids, six = para
    r = len(ids)
    g = max(ids) + 1
    if r > 10 and math.perm(n, g) <= 60:
        perms = list(permutations(range(n), g))
        out = []
        for variant in six:
            out.append(solve_variant_perm(r, n, g, ids, variant, perms))
        return out
    group_inds, low_bits, low_maps, high_maps = build_group_data(r, ids, g)
    states = 1 << g
    sub_prev = [0] * states
    sub_idx = [0] * states
    sub_pop = [0] * states
    for s in range(1, states):
        lsb = s & -s
        idx = lsb.bit_length() - 1
        sub_prev[s] = s ^ lsb
        sub_idx[s] = idx
        sub_pop[s] = sub_pop[s >> 1] + (s & 1)
    field_mask = (1 << n) - 1
    state_field_masks = [0] * states
    for s in range(1, states):
        lsb = s & -s
        idx = lsb.bit_length() - 1
        state_field_masks[s] = (
            state_field_masks[s ^ lsb] | (field_mask << (idx * n))
        )
    field_col_bits = [
        [1 << (gi * n + c) for c in range(n)] for gi in range(g)
    ]
    out = []
    for variant in six:
        out.append(
            solve_variant_standard(
                r, n, g, variant, group_inds, low_bits, low_maps, high_maps,
                sub_prev, sub_idx, sub_pop, state_field_masks, field_col_bits
            )
        )
    return out


def validate_output(data, output):
    assert isinstance(output, list) and len(output) == 408
    assert len(output) == len(data)
    for para, para_out in zip(data, output):
        n, ids, six = para
        r = len(ids)
        g = max(ids) + 1
        assert isinstance(para_out, list) and len(para_out) == 6
        for entry in para_out:
            assert isinstance(entry, list) and len(entry) >= 1
            masks = []
            for item in entry:
                assert isinstance(item, list) and len(item) == 3
                mask, cnt, choices = item
                assert isinstance(mask, int) and not isinstance(mask, bool)
                assert 0 <= mask < (1 << r)
                assert isinstance(cnt, int) and not isinstance(cnt, bool)
                assert cnt > 0
                assert isinstance(choices, list) and len(choices) == g
                for ch in choices:
                    assert isinstance(ch, list) and 1 <= len(ch) <= n
                    prev = -1
                    for c in ch:
                        assert isinstance(c, int) and not isinstance(c, bool)
                        assert 0 <= c < n
                        assert c > prev
                        prev = c
                masks.append(mask)
            assert masks == sorted(masks)
            assert len(masks) == len(set(masks))
            for i in range(len(masks)):
                for j in range(i + 1, len(masks)):
                    a = masks[i]
                    b = masks[j]
                    assert (a & b) != a
                    assert (a & b) != b


def main():
    with open("anon.json", "r", encoding="utf-8") as f:
        data = json.load(f)
    validate_input(data)
    output = []
    for para in data:
        output.append(process_paragraph(para))
    validate_output(data, output)
    with open("cues.json", "x", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, separators=(",", ":"))


if __name__ == "__main__":
    main()
