import json
import math
from pathlib import Path

N = 637
EPS = 1e-8
OMIT = {477, 478}
IV = tuple(range(N + 1))


def find(p, x):
    while p[x] != x:
        p[x] = p[p[x]]
        x = p[x]
    return x


def union(p, a, b):
    a = find(p, a)
    b = find(p, b)
    if a != b:
        if a < b:
            p[b] = a
        else:
            p[a] = b


def read_json(name):
    with Path(name).open("r", encoding="utf-8") as f:
        return json.load(f)


old = read_json("old.json")
assert isinstance(old, list) and len(old) == N

docs = []
par = []
for row in old:
    d = row["doc"]
    pv = row["p"]
    assert isinstance(d, str)
    assert type(pv) is int
    docs.append(d)
    par.append(pv)

sims = read_json("sims.json")
sites = sims["sites"]
pairs = sims["pairs"]
assert len(sites) == N

last = []
pref = []
grp = []
gm = {}
for idx, site in enumerate(sites):
    desc = site[0]
    assert len(desc) == 3
    tids, lt, ok = desc
    key = (docs[idx], tuple(tids))
    g = gm.get(key)
    if g is None:
        g = len(gm)
        gm[key] = g
    grp.append(g)
    last.append(lt)
    pref.append(bool(ok))

byg = {}
for i in range(N):
    if pref[i]:
        byg.setdefault(grp[i], []).append(i)

cand = 0
for vs in byg.values():
    m = len(vs)
    if m < 2:
        continue
    pc = {}
    for v in vs:
        pv = par[v]
        pc[pv] = pc.get(pv, 0) + 1
    cand += m * (m - 1) // 2 - sum(c * (c - 1) // 2 for c in pc.values())

allowed = []
for entry in pairs:
    i, j, s, _ = entry
    if s is None:
        continue
    assert type(i) is int and type(j) is int and 0 <= i < j < N
    assert isinstance(s, list) and len(s) == 4 and all(math.isfinite(x) for x in s)
    if grp[i] == grp[j] and pref[i] and pref[j] and par[i] != par[j]:
        sc = (
            s[0],
            s[1],
            s[2],
            s[3],
            -abs(par[i] - par[j]),
            -abs(i - j),
            -abs(last[i] - last[j]),
        )
        allowed.append((i, j, sc))

allowed.sort(key=lambda e: (e[0], e[1]))
for k in range(1, len(allowed)):
    assert (allowed[k - 1][0], allowed[k - 1][1]) < (allowed[k][0], allowed[k][1])
assert len(allowed) == cand

del old, sims, sites, pairs, docs, grp, last, pref, gm, byg, par

all_inc = [True] * N
clear_inc = [v not in OMIT for v in range(N)]
clear_edges = [e for e in allowed if clear_inc[e[0]] and clear_inc[e[1]]]


def write_scope(edges, mask, f):
    M = len(edges)
    ei = [e[0] for e in edges]
    ej = [e[1] for e in edges]
    scs = [e[2] for e in edges]

    inc = [[] for _ in range(N)]
    for e in range(M):
        inc[ei[e]].append(e)
        inc[ej[e]].append(e)

    base = [v if mask[v] else -1 for v in range(N)]
    verts = [v for v in range(N) if mask[v]]

    RI = [[0] * M for _ in range(7)]
    RJ = [[0] * M for _ in range(7)]
    flags_all = []
    comps = []

    for k in range(7):
        f1 = bytearray(M)
        rik = RI[k]
        rjk = RJ[k]

        for v in verts:
            ids = inc[v]
            d = len(ids)
            if d == 0:
                continue
            items = [(scs[e][k], e) for e in ids]
            items.sort(reverse=True)
            t = -1
            for pos, (sc, e) in enumerate(items):
                if t < pos:
                    t = pos
                lim = sc - EPS
                while t + 1 < d and items[t + 1][0] >= lim:
                    t += 1
                r = t + 1
                if pos == 0 and r == 1:
                    f1[e] = 1
                rr = IV[r]
                if ei[e] == v:
                    rik[e] = rr
                else:
                    rjk[e] = rr

        flags = bytearray(M)
        p1 = base[:]
        p2 = base[:]
        for e in range(M):
            a = f1[e]
            i = ei[e]
            j = ej[e]
            if a:
                union(p1, i, j)
            b2 = rik[e] <= 2 and rjk[e] <= 2
            if b2:
                flags[e] = a | 2
                union(p2, i, j)
            else:
                flags[e] = a
        flags_all.append(flags)

        c1 = [-1] * N
        c2 = [-1] * N
        for v in verts:
            c1[v] = find(p1, v)
            c2[v] = find(p2, v)
        comps.append([c1, c2])

    assert len(RI) == 7 and len(RJ) == 7 and len(flags_all) == 7
    assert all(len(x) == M for x in RI + RJ + flags_all)
    assert all(len(c1) == N and len(c2) == N for c1, c2 in comps)

    CH = 2000
    first = True
    for start in range(0, M, CH):
        batch = []
        for e in range(start, min(start + CH, M)):
            seven = [[RI[k][e], RJ[k][e], flags_all[k][e]] for k in range(7)]
            batch.append([ei[e], ej[e], seven])
        if not first:
            f.write(",")
        json.dump(batch, f, allow_nan=False, separators=(",", ":"))
        first = False

    f.write('],"components":')
    json.dump(comps, f, allow_nan=False, separators=(",", ":"))


with Path("cues.json").open("x", encoding="utf-8") as f:
    f.write('{"all":{"edges":[')
    write_scope(allowed, all_inc, f)
    f.write('},"clear":{"edges":[')
    del allowed
    write_scope(clear_edges, clear_inc, f)
    f.write("}}")
