#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import gc
import json
import math
import sys
import time
from collections import defaultdict
from itertools import combinations_with_replacement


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
        'fact': [math.factorial(i) for i in range(c + 1)],
        'char_rows': char_rows,
    }


def combo_weight(combo, fact, c):
    denom = 1
    run = 1
    prev = combo[0]
    for idx in combo[1:]:
        if idx == prev:
            run += 1
        else:
            denom *= fact[run]
            prev = idx
            run = 1
    denom *= fact[run]
    return fact[c] // denom


def make_key(combo, data):
    n = data['n']
    c = data['c']
    Vv = data['Vv']
    v0 = Vv[combo[0]]
    ba = bytearray(c * n)
    p = 0
    for idx in combo:
        v = Vv[idx]
        for k in range(n):
            val = v[k] - v0[k] + 2
            if not (0 <= val <= 4):
                raise AssertionError('key byte range')
            ba[p] = val
            p += 1
    return bytes(ba)


def hist_add(hist, size, count):
    hist[size] = hist.get(size, 0) + count


def reconstruct_reps(data, K):
    r = data['r']
    c = data['c']
    n = data['n']
    Vv = data['Vv']
    Vx = data['Vx']
    Vones = data['Vones']
    Vfirst = data['Vfirst']
    v_to_idx = data['v_to_idx']
    full = data['full']

    if len(K) != c * n:
        raise AssertionError('K length')
    diffs = [
        tuple(K[j * n + k] - 2 for k in range(n))
        for j in range(c)
    ]
    if diffs[0] != (0,) * n:
        raise AssertionError('K first diff is not zero')
    for j in range(1, c):
        if diffs[j - 1] > diffs[j]:
            raise AssertionError('K diffs not sorted')

    reps = []
    for t_idx, t in enumerate(Vv):
        ids = []
        ok = True
        for d in diffs:
            wv = tuple(t[k] + d[k] for k in range(n))
            idx = v_to_idx.get(wv)
            if idx is None:
                ok = False
                break
            ids.append(idx)
        if not ok:
            continue
        if ids[0] != t_idx:
            raise AssertionError('first translated column mismatch')
        for j in range(1, c):
            if ids[j - 1] > ids[j]:
                raise AssertionError('translated columns not sorted')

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
        reps.append((ids, total, row0))
    return diffs, reps


def build_table(ids, data):
    r = data['r']
    char_rows = data['char_rows']
    parts = []
    for row in range(r):
        cr = char_rows[row]
        parts.extend(cr[idx] for idx in ids)
    return ''.join(parts)


def direct_d(table, r, c):
    vals = [1 if ch == '1' else 0 for ch in table]
    if len(vals) != r * c:
        raise AssertionError('table length')
    b00 = vals[0]
    out = []
    for j in range(1, c):
        b0j = vals[j]
        for i in range(1, r):
            out.append(vals[i * c + j] - vals[i * c] - b0j + b00)
    return tuple(out)


def validate_table(table, r, c):
    if len(table) != r * c:
        raise AssertionError('table length')
    for ch in table:
        if ch != '0' and ch != '1':
            raise AssertionError('table character')
    for i in range(r):
        row = table[i * c:(i + 1) * c]
        if '0' not in row or '1' not in row:
            raise AssertionError('constant row')
    for j in range(c):
        col = table[j::c]
        if '0' not in col or '1' not in col:
            raise AssertionError('constant column')


def build_examples(data, selections, mode):
    r = data['r']
    c = data['c']
    n = data['n']
    result = {}
    for size in sorted(selections):
        K, cond_val, expected_m = selections[size]
        diffs, reps = reconstruct_reps(data, K)
        if len(reps) != expected_m:
            raise AssertionError(
                'reconstructed representative count %d != %d'
                % (len(reps), expected_m)
            )

        if mode == 'D':
            selected = reps
        elif mode == 'total':
            selected = [item for item in reps if item[1] == cond_val]
        elif mode == 'row0':
            selected = [item for item in reps if item[2] == cond_val]
        else:
            raise AssertionError('example mode')
        if len(selected) != size:
            raise AssertionError('selected member count mismatch')

        expected_d = tuple(
            diffs[j][k]
            for j in range(1, c)
            for k in range(n)
        )
        tables = []
        d_ref = None
        seen = set()
        for ids, total, row0 in selected:
            table = build_table(ids, data)
            validate_table(table, r, c)
            d_now = direct_d(table, r, c)
            if d_now != expected_d:
                raise AssertionError('direct D differs from key')
            if d_ref is None:
                d_ref = d_now
            elif d_now != d_ref:
                raise AssertionError('direct D mismatch among members')
            if mode == 'total':
                if total != cond_val or table.count('1') != cond_val:
                    raise AssertionError('total mismatch among members')
            elif mode == 'row0':
                if row0 != cond_val or table[:c].count('1') != cond_val:
                    raise AssertionError('row0 mismatch among members')
            if table in seen:
                raise AssertionError('duplicate example member')
            seen.add(table)
            tables.append(table)
        if mode == 'D':
            if len(tables) != expected_m:
                raise AssertionError('D example size')
        result[str(size)] = tables
    return result


def compute_spec(r, c):
    data = build_data(r, c)
    n_dim = data['n']
    Vv = data['Vv']
    Vx = data['Vx']
    Vones = data['Vones']
    Vfirst = data['Vfirst']
    full = data['full']
    fact = data['fact']
    N = data['N']

    groups = {}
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

        w = combo_weight(combo, fact, c)
        total_weight += w
        K = make_key(combo, data)
        entry = groups.get(K)
        if entry is None:
            groups[K] = [w, total, row0]
        else:
            if entry[0] != w:
                raise AssertionError('permutation weight differs under key')
            entry.append(total)
            entry.append(row0)

    n = total_weight
    d_hist = {}
    t_hist = {}
    r_hist = {}
    d_sel = {}
    t_sel = {}
    r_sel = {}

    for K, entry in groups.items():
        w = entry[0]
        if (len(entry) - 1) % 2 != 0:
            raise AssertionError('group entry shape')
        m = (len(entry) - 1) // 2
        hist_add(d_hist, m, w)
        if m > 1 and m not in d_sel:
            d_sel[m] = (K, None, m)

        tf = {}
        rf = {}
        for p in range(1, len(entry), 2):
            total = entry[p]
            row0 = entry[p + 1]
            tf[total] = tf.get(total, 0) + 1
            rf[row0] = rf.get(row0, 0) + 1
        for total, cnt in tf.items():
            hist_add(t_hist, cnt, w)
            if cnt > 1 and cnt not in t_sel:
                t_sel[cnt] = (K, total, m)
        for row0, cnt in rf.items():
            hist_add(r_hist, cnt, w)
            if cnt > 1 and cnt not in r_sel:
                r_sel[cnt] = (K, row0, m)

    del groups
    gc.collect()

    for hist in (d_hist, t_hist, r_hist):
        if sum(size * count for size, count in hist.items()) != n:
            raise AssertionError('histogram weighted sum mismatch')
    for hist, sel in (
        (d_hist, d_sel),
        (t_hist, t_sel),
        (r_hist, r_sel),
    ):
        for size in hist:
            if size > 1 and size not in sel:
                raise AssertionError('missing example selection')

    d_examples = build_examples(data, d_sel, 'D')
    t_examples = build_examples(data, t_sel, 'total')
    r_examples = build_examples(data, r_sel, 'row0')

    if set(d_examples) != {str(k) for k in d_hist if k > 1}:
        raise AssertionError('D example sizes')
    if set(t_examples) != {str(k) for k in t_hist if k > 1}:
        raise AssertionError('total example sizes')
    if set(r_examples) != {str(k) for k in r_hist if k > 1}:
        raise AssertionError('row0 example sizes')

    del data
    gc.collect()
    return n, d_hist, t_hist, r_hist, d_examples, t_examples, r_examples


def hist_json(hist):
    return {str(size): hist[size] for size in sorted(hist)}


def write_full(path):
    with open(path, 'w', encoding='utf-8', buffering=1024 * 1024) as f:
        f.write('{')
        first_spec = True
        for r, c in SPECS:
            if not first_spec:
                f.write(',')
            first_spec = False
            t0 = time.time()
            (
                n,
                d_hist,
                t_hist,
                r_hist,
                d_examples,
                t_examples,
                r_examples,
            ) = compute_spec(r, c)
            obj = {
                'n': n,
                'D': hist_json(d_hist),
                'total': hist_json(t_hist),
                'row0': hist_json(r_hist),
                'examples': {
                    'D': d_examples,
                    'total': t_examples,
                    'row0': r_examples,
                },
            }
            f.write(json.dumps('%dx%d' % (r, c)))
            f.write(':')
            f.write(json.dumps(obj, separators=(',', ':')))
            f.flush()
            print(
                '%dx%d n=%d D=%d total=%d row0=%d time=%.2fs'
                % (
                    r,
                    c,
                    n,
                    len(d_hist),
                    len(t_hist),
                    len(r_hist),
                    time.time() - t0,
                ),
                flush=True,
            )
            del (
                d_hist,
                t_hist,
                r_hist,
                d_examples,
                t_examples,
                r_examples,
                obj,
            )
            gc.collect()
        f.write('}')


def hist_from_map(mp):
    hist = {}
    for members in mp.values():
        size = len(members)
        hist[size] = hist.get(size, 0) + 1
    return hist


def validate_examples_bruteforce(name, examples, mp, hist, r, c):
    expected_sizes = {str(k) for k in hist if k > 1}
    if set(examples) != expected_sizes:
        raise AssertionError('selftest example sizes ' + name)
    for size_s, members in examples.items():
        size = int(size_s)
        if len(members) != size:
            raise AssertionError('selftest example length ' + name)
        if len(set(members)) != size:
            raise AssertionError('selftest duplicate example ' + name)
        keys = []
        for table in members:
            validate_table(table, r, c)
            d_key = direct_d(table, r, c)
            if name == 'D':
                key = d_key
                cond = None
            elif name == 'total':
                cond = table.count('1')
                key = (d_key, cond)
            else:
                cond = table[:c].count('1')
                key = (d_key, cond)
            keys.append((key, cond))
        first_key = keys[0][0]
        if any(key != first_key for key, cond in keys):
            raise AssertionError('selftest example keys differ ' + name)
        if name != 'D':
            first_cond = keys[0][1]
            if any(cond != first_cond for key, cond in keys):
                raise AssertionError('selftest example condition differ ' + name)
        if first_key not in mp:
            raise AssertionError('selftest example key missing ' + name)
        if set(members) != set(mp[first_key]):
            raise AssertionError('selftest example is not full class ' + name)


def selftest_4x4():
    r = c = 4
    n, d_hist, t_hist, r_hist, d_ex, t_ex, r_ex = compute_spec(r, c)
    total_valid = 0
    dmap = defaultdict(list)
    tmap = defaultdict(list)
    rmap = defaultdict(list)
    for mask in range(1 << (r * c)):
        table = ''.join(
            '1' if ((mask >> p) & 1) else '0'
            for p in range(r * c)
        )
        ok = True
        for i in range(r):
            row = table[i * c:(i + 1) * c]
            if '0' not in row or '1' not in row:
                ok = False
                break
        if not ok:
            continue
        for j in range(c):
            col = table[j::c]
            if '0' not in col or '1' not in col:
                ok = False
                break
        if not ok:
            continue
        total_valid += 1
        d_key = direct_d(table, r, c)
        dmap[d_key].append(table)
        tmap[(d_key, table.count('1'))].append(table)
        rmap[(d_key, table[:c].count('1'))].append(table)

    if total_valid != n:
        raise AssertionError('selftest n mismatch')
    bd = hist_from_map(dmap)
    bt = hist_from_map(tmap)
    br = hist_from_map(rmap)
    if bd != d_hist or bt != t_hist or br != r_hist:
        raise AssertionError('selftest histogram mismatch')
    validate_examples_bruteforce('D', d_ex, dmap, d_hist, r, c)
    validate_examples_bruteforce('total', t_ex, tmap, t_hist, r, c)
    validate_examples_bruteforce('row0', r_ex, rmap, r_hist, r, c)
    for hist in (d_hist, t_hist, r_hist):
        if sum(size * count for size, count in hist.items()) != n:
            raise AssertionError('selftest weighted sum')
    print(
        'selftest 4x4 ok n=%d D=%s total=%s row0=%s'
        % (
            n,
            json.dumps(hist_json(d_hist), separators=(',', ':')),
            json.dumps(hist_json(t_hist), separators=(',', ':')),
            json.dumps(hist_json(r_hist), separators=(',', ':')),
        )
    )


def main():
    if len(sys.argv) > 1 and sys.argv[1] == '--selftest-4x4':
        selftest_4x4()
        return
    write_full('counts.json')


if __name__ == '__main__':
    main()
