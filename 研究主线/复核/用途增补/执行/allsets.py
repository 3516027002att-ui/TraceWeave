import itertools
import json


def main():
    with open("inputs.json", "r", encoding="utf-8") as f:
        groups = json.load(f)

    def legal_records(x, y, bg):
        perms = list(itertools.permutations((0, 1, 2)))
        if bg == 0:
            return perms
        threshold = x[1]
        base = y[0] > threshold
        return [p for p in perms if (y[p[0]] > threshold) == base]

    def answers(x, y, p):
        return (
            y[p[2]] > x[0],
            y[p[0]] > x[0],
            y[p[2]] > x[1],
            p[1] == 1,
        )

    all_rows = []
    perms012 = list(itertools.permutations((0, 1, 2)))
    actual = (0, 1, 2)

    for item in groups:
        group_id, e, v = item
        n = len(e)

        for ids in itertools.permutations(range(n), 3):
            x = (e[ids[0]], e[ids[1]], e[ids[2]])
            y = (v[ids[0]], v[ids[1]], v[ids[2]])

            for bg in (0, 1):
                legal = legal_records(x, y, bg)
                actual_ans = answers(x, y, actual)

                pdata = []
                for p in legal:
                    obs = 0
                    for i in range(3):
                        if p[i] == i:
                            obs |= 1 << i
                    pdata.append((p, answers(x, y, p), obs))

                results = []
                for q in range(16):
                    q_bits = [t for t in range(4) if (q >> t) & 1]

                    sufficient = [False] * 8
                    for S in range(8):
                        ok = True
                        for _, ans, obs in pdata:
                            if (obs & S) == S:
                                for t in q_bits:
                                    if ans[t] != actual_ans[t]:
                                        ok = False
                                        break
                                if not ok:
                                    break
                        sufficient[S] = ok

                    minimal = []
                    for S in range(8):
                        if not sufficient[S]:
                            continue
                        is_minimal = True
                        for i in range(3):
                            if (S >> i) & 1:
                                if sufficient[S & ~(1 << i)]:
                                    is_minimal = False
                                    break
                        if is_minimal:
                            minimal.append(S)

                    r = [0, 0, 0]
                    for i in range(3):
                        bit_i = 1 << i
                        candidate_S = [S for S in minimal if S & bit_i]
                        if not candidate_S:
                            continue
                        mask = 0
                        for t in q_bits:
                            changed = False
                            for S in candidate_S:
                                required = S & ~bit_i
                                for _, ans, obs in pdata:
                                    if (obs & required) == required and ans[t] != actual_ans[t]:
                                        changed = True
                                        break
                                if changed:
                                    break
                            if changed:
                                mask |= 1 << t
                        r[i] = mask

                    results.append([minimal, r[0], r[1], r[2]])

                all_rows.append([group_id, list(ids), bg, len(legal), results])

    lines = [
        json.dumps(row, ensure_ascii=False, separators=(",", ":"))
        for row in all_rows
    ]
    payload = "[\n" + ",\n".join(lines) + "\n]\n"
    with open("result.json", "w", encoding="utf-8") as f:
        f.write(payload)
    print(len(all_rows))


if __name__ == "__main__":
    main()
