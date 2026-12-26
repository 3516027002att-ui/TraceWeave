import itertools
import json


def main():
    with open("inputs.json", "r", encoding="utf-8") as f:
        inputs = json.load(f)
    with open("encoding.json", "r", encoding="utf-8") as f:
        encodings = json.load(f)

    keys = ["value", "char", "dec", "qwen", "bloom", "smol"]
    perms = list(itertools.permutations(range(3)))
    cache = {}

    def result_json(L, pairs):
        cache_key = (L, pairs)
        if cache_key in cache:
            return cache[cache_key]

        full = (1 << (3 * L)) - 1
        loss = [0] * (full + 1)
        for S in range(full + 1):
            value = 0
            for dm, dq in pairs:
                if not (dm & S):
                    value |= dq
            loss[S] = value

        field_masks = [((1 << L) - 1) << (i * L) for i in range(3)]
        out = []

        for q in range(16):
            if loss[full] & q:
                out.append(None)
                continue

            minimal = []
            for S in range(full + 1):
                if loss[S] & q:
                    continue
                bits = S
                ok = True
                while bits:
                    b = bits & -bits
                    if not (loss[S ^ b] & q):
                        ok = False
                        break
                    bits ^= b
                if ok:
                    minimal.append(S)

            field_results = [[0, 0, 0, 0] for _ in range(3)]

            for S in minimal:
                observed = [S & fm for fm in field_masks]
                for i in range(3):
                    if not observed[i]:
                        continue

                    fm = field_masks[i]

                    cat1 = 0
                    bits = observed[i]
                    while bits:
                        b = bits & -bits
                        cat1 |= loss[S ^ b] & q
                        bits ^= b

                    without_i = S & (full ^ fm)
                    cat2 = loss[without_i] & q

                    s3 = without_i
                    for j in range(3):
                        if j != i and observed[j]:
                            s3 |= field_masks[j]
                    cat3 = loss[s3] & q

                    s4 = full ^ fm
                    cat4 = loss[s4] & q

                    arr = field_results[i]
                    arr[0] |= cat1
                    arr[1] |= cat2
                    arr[2] |= cat3
                    arr[3] |= cat4

            out.append([
                len(minimal),
                field_results[0],
                field_results[1],
                field_results[2],
            ])

        encoded = json.dumps(out, separators=(",", ":"))
        cache[cache_key] = encoded
        return encoded

    with open("fine.json", "w", encoding="utf-8") as out:
        out.write("{")
        first_key = True

        for key in keys:
            if not first_key:
                out.write(",")
            first_key = False
            out.write(json.dumps(key) + ":[")

            enc = encodings[key]
            first_entry = True

            for group, e, v in inputs:
                n = len(e)
                for ids in itertools.permutations(range(n), 3):
                    x0 = e[ids[0]]
                    x1 = e[ids[1]]
                    y0 = v[ids[0]]
                    y1 = v[ids[1]]
                    y2 = v[ids[2]]
                    y = (y0, y1, y2)

                    seqs = (enc[str(y0)], enc[str(y1)], enc[str(y2)])
                    L = max(len(seqs[0]), len(seqs[1]), len(seqs[2]))
                    padded = [
                        [None] * (L - len(seq)) + list(seq)
                        for seq in seqs
                    ]

                    orig0 = y2 > x0
                    orig1 = y0 > x0
                    orig2 = y2 > x1

                    pdata = []
                    for p in perms:
                        dm = 0
                        for i in range(3):
                            si = padded[p[i]]
                            oi = padded[i]
                            for pos in range(L):
                                if si[pos] != oi[pos]:
                                    dm |= 1 << (i * L + pos)

                        a0 = y[p[2]] > x0
                        a1 = y[p[0]] > x0
                        a2 = y[p[2]] > x1
                        a3 = p[1] == 1

                        dq = 0
                        if a0 != orig0:
                            dq |= 1
                        if a1 != orig1:
                            dq |= 2
                        if a2 != orig2:
                            dq |= 4
                        if a3 != True:
                            dq |= 8

                        permitted_b1 = (y[p[0]] > x1) == (y0 > x1)
                        pdata.append((dm, dq, permitted_b1))

                    for background in (0, 1):
                        pair_set = set()
                        for dm, dq, permitted_b1 in pdata:
                            if dq and (background == 0 or permitted_b1):
                                pair_set.add((dm, dq))
                        pairs = tuple(sorted(pair_set))
                        res_json = result_json(L, pairs)

                        if not first_entry:
                            out.write(",")
                        first_entry = False
                        out.write(
                            f"[{group},[{ids[0]},{ids[1]},{ids[2]}],"
                            f"{background},{res_json}]"
                        )

            out.write("]")

        out.write("}\n")


if __name__ == "__main__":
    main()
