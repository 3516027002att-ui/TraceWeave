import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["BLIS_NUM_THREADS"] = "1"

import gc
import itertools
import json

import numpy as np
import psutil

MODEL_NAMES = ("dec", "qwen", "bloom", "smol")
PROCESS_LIMIT = 550 * 1024 * 1024
SYSTEM_MIN_AVAILABLE = 1700 * 1024 * 1024

_PROCESS = psutil.Process()


def check_memory():
    rss = _PROCESS.memory_info().rss
    if rss > PROCESS_LIMIT:
        raise SystemExit("process working set exceeds 550 MiB")
    if psutil.virtual_memory().available < SYSTEM_MIN_AVAILABLE:
        raise SystemExit("system available memory below 1700 MiB")


PERMS = list(itertools.permutations(range(4)))
PI_OF = {perm: i for i, perm in enumerate(PERMS)}
XY_COMBOS = list(itertools.combinations(range(4), 2))

PI_FROM_PCM = [[[0] * 2 for _ in range(2)] for _ in range(6)]
PCM_FROM_PI = [None] * 24
for p, (a, b) in enumerate(XY_COMBOS):
    rem = [x for x in range(4) if x != a and x != b]
    rem.sort(reverse=True)
    for c in (0, 1):
        if c == 0:
            L, H = a, b
        else:
            L, H = b, a
        for m in (0, 1):
            if m == 0:
                M, N = rem[0], rem[1]
            else:
                M, N = rem[1], rem[0]
            perm = (L, H, M, N)
            pi = PI_OF[perm]
            PI_FROM_PCM[p][c][m] = pi
            PCM_FROM_PI[pi] = (p, c, m)

SWAP_PI = [[0] * 6 for _ in range(24)]
for pi, perm in enumerate(PERMS):
    for xi, (a, b) in enumerate(XY_COMBOS):
        lst = list(perm)
        lst[a], lst[b] = lst[b], lst[a]
        SWAP_PI[pi][xi] = PI_OF[tuple(lst)]

SWAP_LM_PI = [0] * 24
for pi, perm in enumerate(PERMS):
    lst = list(perm)
    lst[0], lst[2] = lst[2], lst[0]
    SWAP_LM_PI[pi] = PI_OF[tuple(lst)]

TRUTH = [[[False] * 24 for _ in range(2)] for _ in range(3)]
for t in range(3):
    for r in range(2):
        for pi, perm in enumerate(PERMS):
            L = perm[0]
            M = perm[2]
            if t == 0:
                val = M > L
            elif t == 1:
                val = (r == 1) or (M > L)
            else:
                val = (r == 1) and (M <= L)
            TRUTH[t][r][pi] = bool(val)

CUBE_EDGES = []
for i in range(8):
    for j in range(i + 1, 8):
        if (i ^ j) in (1, 2, 4):
            CUBE_EDGES.append((i, j))

VERTEX_PI = [[0] * 8 for _ in range(6)]
for p in range(6):
    for i in range(8):
        c = (i >> 2) & 1
        m = (i >> 1) & 1
        VERTEX_PI[p][i] = PI_FROM_PCM[p][c][m]


def build_model(model):
    S = np.zeros((2, 12, 3, 2, 24), dtype=np.float64)
    D = np.zeros((2, 12, 3, 2, 24, 6), dtype=np.float64)
    key = "16" if model == "smol" else "12"

    for d in range(2):
        for j in range(6):
            for r in range(2):
                mids = [[[[None] * 6 for _ in range(2)] for _ in range(2)] for _ in range(6)]

                for p in range(6):
                    batch = (((6 * d + p) * 6 + j) * 2 + r)
                    stem = os.path.join(model, f"{batch:03d}")
                    with open(stem + ".json", "r", encoding="utf-8") as f:
                        obj = json.load(f)
                    lp = obj["lp"]
                    refs = obj["refs"]

                    with np.load(stem + ".npz") as npz:
                        mat = npz[key]
                        for c in range(2):
                            for m in range(2):
                                pi = PI_FROM_PCM[p][c][m]
                                for q in range(6):
                                    base_idx = ((c * 2 + m) * 6 + q) * 3
                                    l0 = int(refs[base_idx][-2])
                                    mids[p][c][m][q] = np.array(mat[l0], dtype=np.float64, copy=True)
                                    l1 = int(refs[base_idx + 1][-2])
                                    h1 = int(refs[base_idx + 1][-1])
                                    l2 = int(refs[base_idx + 2][-2])
                                    h2 = int(refs[base_idx + 2][-1])
                                    score = float(sum(lp[l1:h1])) - float(sum(lp[l2:h2]))
                                    g = 6 * (q // 3) + j
                                    t = q % 3
                                    S[d, g, t, r, pi] = score
                        del mat

                    del lp, refs, obj
                    check_memory()

                for g in (j, 6 + j):
                    qbase = 3 * (g // 6)
                    for t in range(3):
                        q = qbase + t
                        for pi in range(24):
                            p1, c1, m1 = PCM_FROM_PI[pi]
                            v1 = mids[p1][c1][m1][q]
                            for xi in range(6):
                                pi2 = SWAP_PI[pi][xi]
                                p2, c2, m2 = PCM_FROM_PI[pi2]
                                v2 = mids[p2][c2][m2][q]
                                D[d, g, t, r, pi, xi] = float(np.linalg.norm(v1 - v2))

                del mids
                check_memory()

    edge = [[[[[0, 0, 0, 0.0, 0.0] for _ in range(6)] for _ in range(3)] for _ in range(12)] for _ in range(2)]
    for d in range(2):
        for g in range(12):
            for t in range(3):
                for xi in range(6):
                    changed = 0
                    gt_changed = 0
                    eq_changed = 0
                    abs_sum = 0.0
                    dist_sum = 0.0
                    for r in range(2):
                        for pi in range(24):
                            pi2 = SWAP_PI[pi][xi]
                            if pi < pi2:
                                T1 = TRUTH[t][r][pi]
                                T2 = TRUTH[t][r][pi2]
                                s1 = float(S[d, g, t, r, pi])
                                s2 = float(S[d, g, t, r, pi2])
                                if T1 != T2:
                                    changed += 1
                                    if T1:
                                        yes_s, no_s = s1, s2
                                    else:
                                        yes_s, no_s = s2, s1
                                    if yes_s > no_s:
                                        gt_changed += 1
                                    if s1 == s2:
                                        eq_changed += 1
                                abs_sum += abs(s1 - s2)
                                dist_sum += float(D[d, g, t, r, pi, xi])
                    edge[d][g][t][xi] = [
                        changed,
                        gt_changed,
                        eq_changed,
                        abs_sum / 24.0,
                        dist_sum / 24.0,
                    ]

    rank_cost = [[0] * 24 for _ in range(2)]
    for d in range(2):
        for zi, z in enumerate(PERMS):
            bad = 0
            for g in range(12):
                for r in range(2):
                    for pi, perm in enumerate(PERMS):
                        L = perm[0]
                        M = perm[2]
                        if L < M:
                            pi2 = SWAP_LM_PI[pi]
                            s1 = float(S[d, g, 0, r, pi])
                            s2 = float(S[d, g, 0, r, pi2])
                            if z[M] > z[L]:
                                if not (s1 > s2):
                                    bad += 1
                            else:
                                if not (s1 < s2):
                                    bad += 1
            rank_cost[d][zi] = bad

    cuts = [[[[0] * 256 for _ in range(3)] for _ in range(6)] for _ in range(2)]
    for d in range(2):
        for p in range(6):
            pi_map = VERTEX_PI[p]
            for t in range(3):
                scores_by_g = []
                for g in range(12):
                    sc = [0.0] * 8
                    for i in range(8):
                        r = i & 1
                        pi = pi_map[i]
                        sc[i] = float(S[d, g, t, r, pi])
                    scores_by_g.append(sc)
                for y in range(256):
                    bad = 0
                    for g in range(12):
                        sc = scores_by_g[g]
                        for i, j in CUBE_EDGES:
                            bi = (y >> i) & 1
                            bj = (y >> j) & 1
                            if bi == bj:
                                continue
                            if bi == 1:
                                if not (sc[i] > sc[j]):
                                    bad += 1
                            else:
                                if not (sc[j] > sc[i]):
                                    bad += 1
                    cuts[d][p][t][y] = bad

    return {
        "S": S.tolist(),
        "D": D.tolist(),
        "edge": edge,
        "rank_cost": rank_cost,
        "cuts": cuts,
    }


def main():
    check_memory()
    result = {}
    for model in MODEL_NAMES:
        result[model] = build_model(model)
        gc.collect()
        check_memory()

    with open("result.json", "x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


if __name__ == "__main__":
    main()
