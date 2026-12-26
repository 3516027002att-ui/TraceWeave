import json
from fractions import Fraction
from math import comb, gcd

import psutil


AVAILABLE_MIN_BYTES = 2100 * 1024 * 1024
WORKING_SET_MAX_BYTES = 450 * 1024 * 1024
DEPTH_SCALE = 12


def check_memory():
    if psutil.virtual_memory().available < AVAILABLE_MIN_BYTES:
        raise RuntimeError("available memory below 2100 MiB")
    proc = psutil.Process()
    mem = proc.memory_info()
    working_set = getattr(mem, "wset", mem.rss)
    if working_set > WORKING_SET_MAX_BYTES:
        raise RuntimeError("working set exceeds 450 MiB")


def det3(m):
    a, b, c = m[0]
    d, e, f = m[1]
    g, h, i = m[2]
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)


def values_to_scaled_bernstein(values):
    # Values at t = 0, 1/4, 1/2, 3/4, 1 of a polynomial of degree at most 4.
    q = [Fraction(v) for v in values]

    deltas = []
    cur = q
    while cur:
        deltas.append(cur[0])
        cur = [cur[i + 1] - cur[i] for i in range(len(cur) - 1)]

    # Newton form P(t) = sum_i delta_i * binom(4t, i), converted to power basis.
    power = [Fraction(0) for _ in range(5)]
    basis = [Fraction(1)]
    for i in range(5):
        di = deltas[i]
        for j, coef in enumerate(basis):
            power[j] += di * coef
        if i < 4:
            nxt = [Fraction(0) for _ in range(len(basis) + 1)]
            denom = i + 1
            for j, coef in enumerate(basis):
                nxt[j] += Fraction(-i, denom) * coef
                nxt[j + 1] += Fraction(4, denom) * coef
            basis = nxt

    # Power basis to degree-4 Bernstein coefficients on [0, 1].
    bern = []
    for k in range(5):
        s = Fraction(0)
        for j in range(k + 1):
            s += power[j] * Fraction(comb(k, j), comb(4, j))
        bern.append(s)

    common_den = 1
    for v in bern:
        common_den = common_den * v.denominator // gcd(common_den, v.denominator)

    scale = common_den << DEPTH_SCALE
    return [v.numerator * (scale // v.denominator) for v in bern]


def is_excluded(coeffs):
    first = coeffs[0]
    if first > 0:
        return all(v > 0 for v in coeffs[1:])
    if first < 0:
        return all(v < 0 for v in coeffs[1:])
    return False


def main():
    check_memory()

    with open("n.json", "r", encoding="utf-8") as f:
        n = json.load(f)

    T = len(n) - 1
    targets = list(range(70, 87))

    # Prefix sums Q[k][j] = sum_{y=0}^j n_y * y^k, for k = 0..7.
    Q = []
    for k in range(8):
        arr = [0] * (T + 1)
        total = 0
        for y, ny in enumerate(n):
            total += ny * (y ** k)
            arr[y] = total
        Q.append(arr)

    # G_2(h) = K / 4 with h = 347/4 and integer Hankel K.
    limit_h = min(86, T)
    S = [0] * 5
    for x in range(limit_h + 1):
        nx = n[x]
        if nx == 0:
            continue
        factor = nx * (347 - 4 * x)
        p = 1
        for k in range(5):
            S[k] += factor * p
            p *= x

    S0, S1, S2, S3, S4 = S
    adj00 = S2 * S4 - S3 * S3
    adj01 = S2 * S3 - S1 * S4
    adj02 = S1 * S3 - S2 * S2
    detK = S0 * adj00 + S1 * adj01 + S2 * adj02

    # A_x = alpha_x / detK.
    alpha = [0] * max(T + 1, 87)
    for x in range(87):
        rnum = adj00 + adj01 * x + adj02 * x * x
        alpha[x] = (347 - 4 * x) * rnum

    # L = lambda / detK.
    lam = 0
    for x in range(limit_h + 1):
        nx = n[x]
        if nx:
            lam += nx * alpha[x] * (x ** 3)

    leaves = []
    empty_count = 0
    multiple_count = 0
    segments = 0

    def process(j, depth, left_k, active):
        nonlocal empty_count, multiple_count

        remaining = []
        active_remaining = []
        for x, coeffs in active:
            if not is_excluded(coeffs):
                remaining.append(x)
                active_remaining.append((x, coeffs))

        count = len(remaining)
        if count == 0:
            empty_count += 1
            return
        if count == 1 or depth == DEPTH_SCALE:
            leaves.append([j, depth, left_k, remaining])
            if count >= 2:
                multiple_count += 1
            return

        left_active = []
        right_active = []
        for x, coeffs in active_remaining:
            b0, b1, b2, b3, b4 = coeffs
            c0 = (b0 + b1) // 2
            c1 = (b1 + b2) // 2
            c2 = (b2 + b3) // 2
            c3 = (b3 + b4) // 2
            d0 = (c0 + c1) // 2
            d1 = (c1 + c2) // 2
            d2 = (c2 + c3) // 2
            e0 = (d0 + d1) // 2
            e1 = (d1 + d2) // 2
            f = (e0 + e1) // 2
            left_active.append((x, [b0, c0, d0, e0, f]))
            right_active.append((x, [f, e1, d2, c3, b4]))

        process(j, depth + 1, 2 * left_k, left_active)
        process(j, depth + 1, 2 * left_k + 1, right_active)

    for j in range(70, T + 1):
        check_memory()
        segments += 1
        is_last = (j == T)

        if not is_last:
            A = [
                [j * Q[r + c][j] - Q[r + c + 1][j] for c in range(4)]
                for r in range(4)
            ]
            B = [[Q[r + c][j] for c in range(4)] for r in range(4)]
        else:
            A = [[T * Q[r + c][T] for c in range(4)] for r in range(4)]
            B = [[-Q[r + c + 1][T] for c in range(4)] for r in range(4)]

        values = [[] for _ in targets]

        for m in range(5):
            H = [[4 * A[r][c] + m * B[r][c] for c in range(4)] for r in range(4)]

            adj_last = [0] * 4
            for jj in range(4):
                rows = [r for r in range(4) if r != jj]
                minor_mat = [[H[r][c] for c in (0, 1, 2)] for r in rows]
                minor = det3(minor_mat)
                adj_last[jj] = -minor if ((jj + 3) & 1) else minor

            detH = (
                H[0][3] * adj_last[0]
                + H[1][3] * adj_last[1]
                + H[2][3] * adj_last[2]
                + H[3][3] * adj_last[3]
            )

            for idx, x in enumerate(targets):
                if is_last:
                    weight_factor = 4 * T - x * m
                elif x <= j:
                    weight_factor = 4 * (j - x) + m
                else:
                    weight_factor = 0

                x2 = x * x
                v_dot = (
                    adj_last[0]
                    + adj_last[1] * x
                    + adj_last[2] * x2
                    + adj_last[3] * x2 * x
                )
                value = alpha[x] * detH - lam * weight_factor * v_dot
                values[idx].append(value)

        active = []
        for idx, x in enumerate(targets):
            active.append((x, values_to_scaled_bernstein(values[idx])))

        process(j, 0, 0, active)

    result = {
        "segments": segments,
        "empty": empty_count,
        "leaves": leaves,
        "multiple": multiple_count,
    }
    with open("exclusion.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, separators=(",", ":"))


if __name__ == "__main__":
    main()
