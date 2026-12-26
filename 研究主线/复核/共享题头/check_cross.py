"""Reconstruct observed, crossed-heading and independent-field alternatives directly from workbooks.
Validate the submitted minimal families and recover *joint* dependence from adverse alternatives.
"""
from check_shared import ROOT, cli, read, verify, records, union, aggregate
from itertools import product
from functools import lru_cache
from collections import defaultdict, Counter
from decimal import Decimal, ROUND_HALF_UP
import json

questions = (1, 2, 4, 8, 16, 32)
fields = (1, 2, 4)
entries = (1, 2)


def sign(x):
    return (x > 0) - (x < 0)


@lru_cache(None)
def coarse(v):
    return int((Decimal(v) / 100).quantize(Decimal(1), rounding=ROUND_HALF_UP))


def answer(h, a, b):
    return h, sign(a), sign(b), sign(a-b), h == 8 and a > 0, h == 8 and b > 0


def counts(worlds, actual, dom):
    src = [(h, a, b) for m, h, i, j, a, b in worlds]
    if dom == 1:
        src = [(s, a, b) for _, a, b in src for s in (7, 8)]
    if dom == 2:
        src = product((7, 8), sorted({x[1] for x in src}), sorted({x[2] for x in src}))
    g, x, y = actual[1], actual[4], actual[5]
    ans = answer(g, x, y)
    hist = [Counter() for _ in range(3)]
    for h, a, b in src:
        r = sum(q for q, s, t in zip(questions, ans, answer(h, a, b)) if s != t)
        d = int(g != h)
        hist[0][d + 2*(x != a) + 4*(y != b), r] += 1
        hist[1][d + 2*(coarse(x) != coarse(a)) + 4*(coarse(y) != coarse(b)), r] += 1
        hist[2][d + 2*(sign(x) != sign(a)) + 4*(sign(y) != sign(b)), r] += 1
    return hist


def intersection_failures(out):
    """Zeta transform over the agreement sets. Retain possible differences, even if unselected."""
    fail = [0]*8
    for (d,r) in out:
        fail[7-d] |= r
    for i in fields:
        for s in range(8):
            if not i & s:
                fail[s] |= fail[s | i]
    return tuple(fail)


def parts(s):
    return [j for j in range(8) if not j & ~s]


def family(L, T, coarse_group):
    expand = union if coarse_group else lambda x: x
    bits = entries if coarse_group else fields
    out = []
    for c in range(1 << len(bits)):
        if L[expand(c)] & T or any(not L[expand(j)] & T for j in parts(c) if j != c):
            continue
        out.append([c, *[L[expand(c & ~i)] & T for i in bits]])
    return out


@lru_cache(maxsize=6000)
def analyze(L, changes, t):
    if L[7] & t:
        return None, ()
    small = family(L, t, False)
    big = family(L, t, True)
    stats = []
    for i in entries:
        direct = touched = covered = erased = paired = cert = one = 0
        for row in big:
            direct |= row[i]
        for s, *_ in small:
            c = aggregate(s)
            if c & i:
                touched |= L[union(c ^ i)] & t
            for cover in range(1, 4):
                if not cover & i or s & ~union(cover):
                    continue
                if any(not (s & ~union(g)) for g in parts(cover) if g != cover):
                    continue
                other = union(cover ^ i)
                covered |= L[other] & t
                erased |= L[other & ~union(i)] & t
                for d, r in changes:
                    if not d & other and (s & d).bit_count() == 1:
                        paired |= r & t
        for d, r in changes:
            if not (r & t and d & union(i)):
                continue
            safe = union(3 - aggregate(d))
            movable = union(i) & d
            strong = (safe | union(i)) & ~d
            if L[strong | movable] & t:
                continue
            cert |= r & t
            # With only two fields per record the minimum simultaneous requirement is 1 or 2.
            if any(not L[strong | j] & t for j in fields if movable & j):
                one |= r & t
        assert direct == covered == cert and paired == one
        assert not touched & ~direct and not direct & ~erased and not one & ~direct
        stats.append((direct, direct & ~touched, erased & ~direct, direct & ~one))
    return [small, big], tuple(stats)


def report(row):
    r = defaultdict(int, row)
    return {k:r[k] for k in ('sets','unreadable','checks','direct','miss','extra','joint',
                    'direction_checks','direction_miss','direction_extra','joint_import','alias_a','alias_b',
                    'pair_has_miss','pair_has_extra','pair_has_joint')}


def main():
    verify(ROOT/'换题头前.json')
    verify(ROOT/'换题头封存.json')
    first = read(ROOT/'执行/shared.json')
    old = read(ROOT/'共享核对.json')
    totals = defaultdict(Counter)
    details = {}
    examples = {}
    with (ROOT/'换题头/audit.jsonl').open(encoding='utf8') as fp:
        for idx, (where, worlds, names, _) in enumerate(records()):
            assert first[idx][:6] == where + [worlds]
            [actual] = [z for z in worlds if (z[0], z[1]) == (where[0], where[2])]
            for domain in range(3):
                for precision, hist in enumerate(counts(worlds, actual, domain)):
                    n, g, p, bins, fail, given = json.loads(next(fp))
                    L = intersection_failures(hist)
                    assert (n, g, p) == (idx, domain, precision)
                    assert bins == [[d, r, hist[d,r]] for d,r in sorted(hist)]
                    assert tuple(fail) == L and len(given) == 64
                    if g == p == 0:
                        assert given[:16] == first[n][6]
                    changes = tuple(sorted((d,r) for d,r in hist if r))
                    if domain:
                        assert L[6] & 1 and L[2] & 1 and L[4] & 1
                    for limit in (16,64):
                        key = f'{domain}-{precision}-{limit}'
                        c = Counter(sets=limit, alias_a=int(not L[2]&1), alias_b=int(not L[4]&1))
                        for t in range(limit):
                            ref, stats = analyze(L, changes, t)
                            assert ref == given[t], (n,g,p,t)
                            if ref is None:
                                c['unreadable'] += 1
                                continue
                            for i, stat in enumerate(stats):
                                c['checks'] += t.bit_count()
                                c['direction_checks'] += t & 1
                                for label, value in zip(('direct','miss','extra','joint'),stat):
                                    c[label] += value.bit_count()
                                    if not value or label == 'direct':
                                        continue
                                    c['direction_'+label] += value & 1
                                    if label == 'joint':
                                        c['joint_import'] += (value & 48).bit_count()
                                    example_key = f'{key}-{label}'
                                    examples.setdefault(example_key,[where,names,actual,t,i,value,ref])
                        for label in ('miss','extra','joint'):
                            c['pair_has_'+label] = int(c[label]>0)
                        totals[key].update(c)
                        details.setdefault(key,[]).append([n,c['unreadable'], c['direct'], c['miss'], c['extra'], c['joint']])
                    if where == ['2024-07',13,7,17,21] and precision == 0:
                        examples[f'july-{domain}'] = {str(t):given[t] for t in (1,3,7,19)}
        assert next(fp,None) is None
    assert len(first)==idx+1==396
    assert all(totals['0-0-16'][k] == old['total'][k] for k in ('checks','direct'))
    for key,c in totals.items():
        print(key, *report(c).values())
    return dict(totals={k:report(v) for k,v in totals.items()}, examples=examples, rows=details)


if __name__ == '__main__':
    cli(main)
