#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import sys
import os
import time
import json
import math
import gc
from itertools import combinations_with_replacement
from collections import defaultdict

SPECS = [(4, 4), (4, 5), (4, 6), (4, 7), (4, 8), (5, 5)]


def build_data(r, c):
    n = r - 1
    full = (1 << r) - 1
    raw = []
    for x in range(1, full):
        b0 = x & 1
        v = tuple(((x >> i) & 1) - b0 for i in range(1, r))
        raw.append((v, x, x.bit_count(), b0))
    raw.sort(key=lambda z: z[0])
    Vv = [z[0] for z in raw]
    Vx = [z[1] for z in raw]
    Vones = [z[2] for z in raw]
    Vfirst = [z[3] for z in raw]
    v_to_idx = {v: i for i, v in enumerate(Vv)}
    assert len(Vv) == (1 << r) - 2
    assert len(v_to_idx) == len(Vv)
    fact = [math.factorial(i) for i in range(c + 1)]
    char_rows = [
        ['1' if ((Vx[idx] >> row) & 1) else '0' for idx in range(len(Vx))]
        for row in range(r)
    ]
    return {
        'r': r,
        'c': c,
        'n': n,
        'N': len(Vv),
        'Vv': Vv,
        'Vx': Vx,
        'Vones': Vones,
        'Vfirst': Vfirst,
        'v_to_idx': v_to_idx,
        'full': full,
        'fact': fact,
        'char_rows': char_rows,
    }


def run_pass(data, mode):
    r = data['r']
    c = data['c']
    n = data['n']
    N = data['N']
    Vv = data['Vv']
    Vx = data['Vx']
    Vones = data['Vones']
    Vfirst = data['Vfirst']
    full = data['full']
    fact = data['fact']
    factc = fact[c]

    sums = {}
    total_weight = 0
    for combo in combinations_with_replacement(range(N), c):
        or1 = 0
        or0 = 0
        total = 0
        row0 = 0
        for idx in combo:
            x = Vx[idx]
            or1 |= x
            or0 |= full ^ x
            total += Vones[idx]
            row0 += Vfirst[idx]
        if or1 != full or or0 != full:
            continue

        denom = 1
        prev = combo[0]
        cnt = 1
        for idx in combo[1:]:
            if idx == prev:
                cnt += 1
            else:
                denom *= fact[cnt]
                prev = idx
                cnt = 1
        denom *= fact[cnt]
        weight = factc // denom
        total_weight += weight

        v0 = Vv[combo[0]]
        ba = bytearray(c * n)
        p = 0
        for idx in combo:
            v = Vv[idx]
            for k in range(n):
                ba[p] = v[k] - v0[k] + 2
                p += 1
        K = bytes(ba)

        if mode == 0:
            key = K
        elif mode == 1:
            key = K + bytes((total,))
        else:
            key = K + bytes((row0,))
        sums[key] = sums.get(key, 0) + weight

    hist = {}
    reps = {}
    for key, size in sums.items():
        hist[size] = hist.get(size, 0) + 1
        if size not in reps:
            reps[size] = key
    del sums
    gc.collect()
    return hist, reps, total_weight


def hist_json(hist):
    return json.dumps(
        {str(k): hist[k] for k in sorted(hist)},
        separators=(',', ':')
    )


def compute_spec(r, c):
    data = build_data(r, c)
    d_hist, d_reps, n_d = run_pass(data, 0)
    t_hist, t_reps, n_t = run_pass(data, 1)
    r_hist, r_reps, n_r = run_pass(data, 2)
    n = n_d
    assert n_t == n and n_r == n
    for h in (d_hist, t_hist, r_hist):
        assert sum(k * v for k, v in h.items()) == n
    return data, n, d_hist, t_hist, r_hist, d_reps, t_reps, r_reps


def canonical_key_from_table(table, r, c, check_valid=True):
    n = r - 1
    rows = [table[i * c:(i + 1) * c] for i in range(r)]
    if check_valid:
        for row in rows:
            if ('0' not in row) or ('1' not in row):
                raise AssertionError('constant row')
        for j in range(c):
            col = ''.join(rows[i][j] for i in range(r))
            if ('0' not in col) or ('1' not in col):
                raise AssertionError('constant column')

    diffs = [tuple([0] * n)]
    r0 = rows[0]
    b00 = ord(r0[0]) - 48
    col0 = [ord(rows[i][0]) - 48 for i in range(r)]
    for j in range(1, c):
        b0j = ord(r0[j]) - 48
        vec = tuple(
            (ord(rows[i][j]) - 48) - col0[i] - b0j + b00
            for i in range(1, r)
        )
        diffs.append(vec)
    diffs.sort()
    base = diffs[0]
    out = bytearray(c * n)
    p = 0
    for vec in diffs:
        for k in range(n):
            val = vec[k] - base[k] + 2
            if not (0 <= val <= 4):
                raise AssertionError('key range error')
            out[p] = val
            p += 1
    return bytes(out), table.count('1'), r0.count('1')


def verify_member(table, data, K, cond_mode, cond_val):
    r = data['r']
    c = data['c']
    if len(table) != r * c:
        raise AssertionError('table length')
    key, total, row0 = canonical_key_from_table(table, r, c, check_valid=True)
    if key != K:
        raise AssertionError('D key mismatch')
    if cond_mode == 'total':
        if total != cond_val:
            raise AssertionError('total mismatch')
    elif cond_mode == 'row0':
        if row0 != cond_val:
            raise AssertionError('row0 mismatch')


def iter_unique_seqs(counts_items, c):
    m = len(counts_items)
    idxs = [it[0] for it in counts_items]
    cnts = [it[1] for it in counts_items]
    seq = [0] * c

    def rec(pos):
        if pos == c:
            yield tuple(seq)
            return
        for i in range(m):
            if cnts[i]:
                cnts[i] -= 1
                seq[pos] = idxs[i]
                yield from rec(pos + 1)
                cnts[i] += 1

    return rec(0)


def build_table_string(seq, r, char_rows):
    parts = []
    for row in range(r):
        cr = char_rows[row]
        parts.extend(cr[idx] for idx in seq)
    return ''.join(parts)


def class_member_tables(data, K, cond_mode, cond_val, expected_size):
    r = data['r']
    c = data['c']
    n = data['n']
    Vv = data['Vv']
    Vx = data['Vx']
    Vones = data['Vones']
    Vfirst = data['Vfirst']
    v_to_idx = data['v_to_idx']
    full = data['full']
    fact = data['fact']
    factc = fact[c]
    char_rows = data['char_rows']

    if len(K) != c * n:
        raise AssertionError('K length')
    diffs = [tuple(K[i * n + k] - 2 for k in range(n)) for i in range(c)]

    translations = []
    for s in Vv:
        ids = []
        ok = True
        for d in diffs:
            w = tuple(s[k] + d[k] for k in range(n))
            idx = v_to_idx.get(w)
            if idx is None:
                ok = False
                break
            ids.append(idx)
        if not ok:
            continue
        or1 = 0
        or0 = 0
        total = 0
        row0 = 0
        for idx in ids:
            x = Vx[idx]
            or1 |= x
            or0 |= full ^ x
            total += Vones[idx]
            row0 += Vfirst[idx]
        if or1 != full or or0 != full:
            continue
        if cond_mode == 'total' and total != cond_val:
            continue
        if cond_mode == 'row0' and row0 != cond_val:
            continue

        cntmap = {}
        for idx in ids:
            cntmap[idx] = cntmap.get(idx, 0) + 1
        denom = 1
        for cnt in cntmap.values():
            denom *= fact[cnt]
        weight = factc // denom
        translations.append((cntmap, weight))

    total_members = sum(t[1] for t in translations)
    if total_members != expected_size:
        raise AssertionError(
            'class size mismatch %d != %d' % (total_members, expected_size)
        )

    produced = 0
    for cntmap, weight in translations:
        counts_items = sorted(cntmap.items())
        for seq in iter_unique_seqs(counts_items, c):
            table = build_table_string(seq, r, char_rows)
            verify_member(table, data, K, cond_mode, cond_val)
            yield table
            produced += 1
    if produced != expected_size:
        raise AssertionError('produced mismatch %d != %d' % (produced, expected_size))


def write_examples_category(f, name, reps, data, r, c):
    f.write(json.dumps(name) + ':{')
    first_size = True
    for size in sorted(reps.keys()):
        if not first_size:
            f.write(',')
        first_size = False
        f.write(json.dumps(str(size)) + ':[')
        fullkey = reps[size]
        if name == 'D':
            K = fullkey
            cond_mode = None
            cond_val = None
        elif name == 'total':
            K = fullkey[:-1]
            cond_mode = 'total'
            cond_val = fullkey[-1]
        else:
            K = fullkey[:-1]
            cond_mode = 'row0'
            cond_val = fullkey[-1]

        first_member = True
        buf = []
        count = 0
        for table in class_member_tables(data, K, cond_mode, cond_val, size):
            buf.append('"' + table + '"')
            count += 1
            if len(buf) >= 2048:
                if not first_member:
                    f.write(',')
                f.write(','.join(buf))
                first_member = False
                buf.clear()
        if buf:
            if not first_member:
                f.write(',')
            f.write(','.join(buf))
        f.write(']')
        if count != size:
            raise AssertionError('example count mismatch')
    f.write('}')


def write_full(specs, path):
    with open(path, 'w', encoding='utf-8', buffering=1024 * 1024) as f:
        f.write('{')
        first_spec = True
        for r, c in specs:
            if not first_spec:
                f.write(',')
            first_spec = False
            t0 = time.time()
            data, n, d_hist, t_hist, r_hist, d_reps, t_reps, r_reps = compute_spec(r, c)
            f.write(json.dumps('%dx%d' % (r, c)) + ':{')
            f.write('"n":' + str(n) + ',')
            f.write('"D":' + hist_json(d_hist) + ',')
            f.write('"total":' + hist_json(t_hist) + ',')
            f.write('"row0":' + hist_json(r_hist) + ',')
            f.write('"examples":{')
            write_examples_category(f, 'D', d_reps, data, r, c)
            f.write(',')
            write_examples_category(f, 'total', t_reps, data, r, c)
            f.write(',')
            write_examples_category(f, 'row0', r_reps, data, r, c)
            f.write('}')
            f.write('}')
            f.flush()
            del data, d_reps, t_reps, r_reps
            gc.collect()
            print(
                '%dx%d n=%d classes D=%d total=%d row0=%d time=%.2fs' % (
                    r, c, n, len(d_hist), len(t_hist), len(r_hist),
                    time.time() - t0
                ),
                flush=True
            )
        f.write('}')


def selftest_4x4():
    r = c = 4
    data, n, d_hist, t_hist, r_hist, d_reps, t_reps, r_reps = compute_spec(r, c)
    dmap = defaultdict(list)
    tmap = defaultdict(list)
    rmap = defaultdict(list)
    total_valid = 0
    row_full = (1 << c) - 1
    col_full = (1 << r) - 1
    for x in range(1 << (r * c)):
        ok = True
        for i in range(r):
            rowmask = (x >> (i * c)) & row_full
            if rowmask == 0 or rowmask == row_full:
                ok = False
                break
        if not ok:
            continue
        for j in range(c):
            colmask = 0
            for i in range(r):
                if (x >> (i * c + j)) & 1:
                    colmask |= 1 << i
            if colmask == 0 or colmask == col_full:
                ok = False
                break
        if not ok:
            continue
        total_valid += 1
        table = ''.join('1' if ((x >> p) & 1) else '0' for p in range(r * c))
        K, total, row0 = canonical_key_from_table(table, r, c, check_valid=True)
        dmap[K].append(table)
        tmap[K + bytes((total,))].append(table)
        rmap[K + bytes((row0,))].append(table)

    if total_valid != n:
        raise AssertionError('selftest n mismatch %d != %d' % (total_valid, n))

    for name, mp, hist, reps in (
        ('D', dmap, d_hist, d_reps),
        ('total', tmap, t_hist, t_reps),
        ('row0', rmap, r_hist, r_reps),
    ):
        bh = {}
        for key, members in mp.items():
            sz = len(members)
            bh[sz] = bh.get(sz, 0) + 1
        if bh != hist:
            raise AssertionError('selftest hist mismatch ' + name)
        if sum(k * v for k, v in hist.items()) != n:
            raise AssertionError('selftest weighted sum mismatch')
        for size in sorted(hist.keys()):
            fullkey = reps[size]
            if name == 'D':
                K = fullkey
                cond_mode = None
                cond_val = None
            elif name == 'total':
                K = fullkey[:-1]
                cond_mode = 'total'
                cond_val = fullkey[-1]
            else:
                K = fullkey[:-1]
                cond_mode = 'row0'
                cond_val = fullkey[-1]
            gen = list(class_member_tables(data, K, cond_mode, cond_val, size))
            if len(gen) != size:
                raise AssertionError('selftest generated count')
            if set(gen) != set(mp[fullkey]):
                raise AssertionError('selftest members mismatch %s %d' % (name, size))
            if len(gen) != len(set(gen)):
                raise AssertionError('selftest duplicate members')
    print(
        'selftest 4x4 ok n=%d D=%s total=%s row0=%s' % (
            n, hist_json(d_hist), hist_json(t_hist), hist_json(r_hist)
        )
    )


def main():
    if len(sys.argv) > 1 and sys.argv[1] == '--selftest-4x4':
        selftest_4x4()
        return
    write_full(SPECS, 'counts.json')


if __name__ == '__main__':
    main()
