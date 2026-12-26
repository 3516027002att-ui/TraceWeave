import json
import math

INF = 10**18

TRANSITIONS = {}
for _r in range(1, 6):
    _size = 1 << _r
    _table = []
    for _mask in range(_size):
        _moves = []
        for _bit in range(_r):
            if not (_mask & (1 << _bit)):
                _moves.append((_mask | (1 << _bit), _bit))
        _table.append(tuple(_moves))
    TRANSITIONS[_r] = tuple(_table)


def solve_rows(rows, n, skipped_col):
    r = len(rows)
    if r == 0:
        return 0
    if r == 1:
        row = rows[0]
        best = INF
        for col in range(n):
            if col != skipped_col:
                value = row[col]
                if value < best:
                    best = value
        return best

    size = 1 << r
    full = size - 1
    dp = [INF] * size
    dp[0] = 0
    trans = TRANSITIONS[r]

    for col in range(n):
        if col == skipped_col:
            continue
        ndp = dp.copy()
        for mask in range(full):
            base = dp[mask]
            if base == INF:
                continue
            for nm, bit in trans[mask]:
                value = base + rows[bit][col]
                if value < ndp[nm]:
                    ndp[nm] = value
        dp = ndp

    return dp[full]


def main():
    with open("scores.json", "r", encoding="utf-8") as f:
        records = json.load(f)
    with open("groups.json", "r", encoding="utf-8") as f:
        group_ids = json.load(f)

    assert isinstance(records, list)
    assert isinstance(group_ids, list)
    assert len(records) == 637
    assert len(group_ids) == 637

    paragraphs = {}

    for rec, gid in zip(records, group_ids):
        assert isinstance(rec, list) and len(rec) == 6
        doc, p, m, b, L, reads = rec
        assert isinstance(doc, str)
        assert isinstance(p, int) and not isinstance(p, bool)
        assert isinstance(m, int) and not isinstance(m, bool)
        assert isinstance(gid, int) and not isinstance(gid, bool) and gid >= 0
        assert isinstance(reads, list) and len(reads) == 6

        row = reads[3]
        assert isinstance(row, list) and len(row) == 6
        e, end_char, ok, h0_scores, h12_scores, text_scores = row
        assert e == min(b + 16, L)

        key = (doc, p)
        if key not in paragraphs:
            paragraphs[key] = []
        paragraphs[key].append((m, gid, text_scores, h0_scores, h12_scores))

    assert len(paragraphs) == 408
    assert sum(1 for ms in paragraphs.values() if len(ms) > 1) == 130

    result = []

    for key, mentions in paragraphs.items():
        doc, p = key
        raw_to_dense = {}
        dense_groups = []
        score_tuples = []
        n_ref = None

        for local_m, (m, gid, text_scores, h0_scores, h12_scores) in enumerate(mentions):
            assert m == local_m
            assert isinstance(text_scores, list)
            assert isinstance(h0_scores, list)
            assert isinstance(h12_scores, list)

            n = len(text_scores)
            assert 2 <= n <= 24
            if n_ref is None:
                n_ref = n
            else:
                assert n == n_ref

            for arr in (text_scores, h0_scores, h12_scores):
                assert isinstance(arr, list) and len(arr) == n
                for value in arr:
                    assert isinstance(value, (int, float)) and not isinstance(value, bool)
                    assert math.isfinite(value)

            if gid not in raw_to_dense:
                raw_to_dense[gid] = len(raw_to_dense)
            dense_groups.append(raw_to_dense[gid])
            score_tuples.append((text_scores, h0_scores, h12_scores))

        n = n_ref
        g = len(raw_to_dense)
        assert 1 <= g <= 5
        assert g <= n

        variants = []

        for src_idx in range(3):
            for k in (1, 2):
                lists = []

                for score_tuple in score_tuples:
                    scores = score_tuple[src_idx]
                    kth = sorted(scores, reverse=True)[k - 1]
                    limit = kth - 1e-8
                    ids = []
                    for j in range(n):
                        if scores[j] >= limit:
                            ids.append(j)
                    lists.append(ids)

                counts = [0] * g
                hits = [[0] * n for _ in range(g)]

                for a, ids in zip(dense_groups, lists):
                    counts[a] += 1
                    for j in ids:
                        hits[a][j] += 1

                c = []
                for a in range(g):
                    count_a = counts[a]
                    hit_a = hits[a]
                    c.append([count_a - hit_a[j] for j in range(n)])

                m0 = solve_rows(c, n, -1)

                M = [[0] * n for _ in range(g)]
                if g == 1:
                    M[0] = c[0][:]
                else:
                    for a in range(g):
                        remaining_rows = [c[b] for b in range(g) if b != a]
                        cost_a = c[a]
                        row_m = M[a]
                        for j in range(n):
                            row_m[j] = cost_a[j] + solve_rows(remaining_rows, n, j)

                for a in range(g):
                    assert min(M[a]) == m0

                variants.append([lists, c, m0, M])

        result.append([doc, p, variants])

    assert len(result) == 408

    with open("cues.json", "x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, allow_nan=False)


if __name__ == "__main__":
    main()
