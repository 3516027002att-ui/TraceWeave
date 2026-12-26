import json
import sys


ALL = 127
QS = (1, 2, 4, 8, 16, 32)
BS = (3, 5)


def main():
    pairs = {}

    with open("audit.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            idx, domain, prec, recs = row[0], row[1], row[2], row[3]
            if prec == 0 and domain in (0, 2):
                if domain in pairs.setdefault(idx, {}):
                    raise RuntimeError(f"duplicate record for idx={idx}, domain={domain}")
                pairs[idx][domain] = recs

    idxs = sorted(pairs)
    for idx in idxs:
        if set(pairs[idx]) != {0, 2}:
            raise RuntimeError(f"unpaired idx={idx}: domains={sorted(pairs[idx])}")

    calc_cache = {}

    def calc(M, N, b):
        key = (M, N, b)
        cached = calc_cache.get(key)
        if cached is not None:
            return cached

        o = 5 if b == 3 else 3
        m_ds = [d for d in range(1, 8) if M & (1 << (d - 1))]
        w1 = 0
        w2 = 0

        for d in range(1, 8):
            bit = 1 << (d - 1)
            if not (N & bit):
                continue
            if not (d & b):
                continue

            F = 7 if (d & o) == 0 else b
            any_s = False
            any_exact_one = False
            s = F
            while True:
                ok = True
                for md in m_ds:
                    if (s & md) == 0:
                        ok = False
                        break
                if ok:
                    any_s = True
                    if (s & d).bit_count() == 1:
                        any_exact_one = True
                if s == 0:
                    break
                s = (s - 1) & F

            if any_s:
                w2 |= bit
            if any_exact_one:
                w1 |= bit

        if w1 & ~w2:
            raise RuntimeError(f"w1 not subset of w2 for M={M}, N={N}, b={b}: {w1}, {w2}")

        result = (w1, w2)
        calc_cache[key] = result
        return result

    sig_cache = {}

    def solve_signature(lT, lQ, uT, uQ, uO, b):
        key = (lT, lQ, uT, uQ, uO, b)
        cached = sig_cache.get(key)
        if cached is not None:
            return cached

        if (lT & ~uT) or (lQ & ~uQ):
            raise RuntimeError(
                f"subset violation lT={lT}, lQ={lQ}, uT={uT}, uQ={uQ}"
            )

        Lw1, Lw2 = calc(lT, lQ, b)
        Uw1, Uw2 = calc(uT, uQ, b)

        all1 = ALL
        all2 = ALL
        fail1 = -1
        fail2 = -1

        for M in range(128):
            if (M & lT) != lT or (M & (ALL ^ uT)) != 0:
                continue
            N = lQ | (M & (ALL ^ uO))
            w1, w2 = calc(M, N, b)
            all1 &= w1
            all2 &= w2
            if w1 == 0 and fail1 == -1:
                fail1 = M
            if w2 == 0 and fail2 == -1:
                fail2 = M

        if (Lw1 & ~Lw2) or (Uw1 & ~Uw2) or (all1 & ~all2):
            raise RuntimeError(
                f"w1 subset check failed for signature {key}: "
                f"L=({Lw1},{Lw2}) U=({Uw1},{Uw2}) all=({all1},{all2})"
            )

        result = (Lw1, Uw1, all1, fail1, Lw2, Uw2, all2, fail2)
        sig_cache[key] = result
        return result

    out_count = 0
    expected_count = len(idxs) * sum(2 * t.bit_count() for t in range(1, 64))

    with open("stable.jsonl", "w", encoding="utf-8", newline="\n") as out:
        for idx in idxs:
            recL = [(d, r) for d, r, _n in pairs[idx][0] if 1 <= d <= 7]
            recU = [(d, r) for d, r, _n in pairs[idx][2] if 1 <= d <= 7]

            for t in range(1, 64):
                lT = 0
                uT = 0
                for d, r in recL:
                    if r & t:
                        lT |= 1 << (d - 1)
                for d, r in recU:
                    if r & t:
                        uT |= 1 << (d - 1)

                for q in QS:
                    if (q & t) == 0:
                        continue

                    lQ = 0
                    uQ = 0
                    uO = 0
                    for d, r in recL:
                        if r & q:
                            lQ |= 1 << (d - 1)
                    for d, r in recU:
                        if r & q:
                            uQ |= 1 << (d - 1)
                        if (r & t) and not (r & q):
                            uO |= 1 << (d - 1)

                    for b in BS:
                        Lw1, Uw1, all1, fail1, Lw2, Uw2, all2, fail2 = (
                            solve_signature(lT, lQ, uT, uQ, uO, b)
                        )
                        output_row = [
                            idx,
                            t,
                            q,
                            b,
                            lT,
                            lQ,
                            uT,
                            uQ,
                            uO,
                            [Lw1, Uw1, all1, fail1],
                            [Lw2, Uw2, all2, fail2],
                        ]
                        out.write(json.dumps(output_row, separators=(",", ":")) + "\n")
                        out_count += 1

    if out_count != expected_count:
        raise RuntimeError(
            f"output line count mismatch: got {out_count}, expected {expected_count}"
        )

    print(f"lines={out_count} exceptions=0")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"exceptions=1 {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
