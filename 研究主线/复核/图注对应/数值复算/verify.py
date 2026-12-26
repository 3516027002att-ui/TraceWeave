import json
EPS = 1e-4
SS = "RDVU"


def label(x):
    return 1 if x > EPS else 0 if x < -EPS else None


def truth(s, a, b, c):
    return a ^ b ^ c ^ (s == "V")


with open("numbers.json", encoding="utf-8") as f:
    nums = json.load(f)

idx = {}
for s in SS:
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                idx[s, a, b, c] = len(idx)

d = {k: nums["logs"][i][1] - nums["logs"][i][0] for k, i in idx.items()}
correct = {k: label(v) is not None and label(v) == truth(*k) for k, v in d.items()}

scores = []
L = {}
for s in SS:
    ds = [d[s, a, b, c] for a in (0, 1) for b in (0, 1) for c in (0, 1)]
    ls = []
    for a in (0, 1):
        for b in (0, 1):
            v = (d[s, a, b, 0] - d[s, a, b, 1]) / 2
            L[s, a, b] = v
            ls.append(v)
    single = sum(correct[s, a, b, c] for a in (0, 1) for b in (0, 1) for c in (0, 1))
    both = sum(correct[s, a, b, 0] and correct[s, a, b, 1] for a in (0, 1) for b in (0, 1))
    lcorrect = sum(
        label(ls[2 * a + b]) is not None and label(ls[2 * a + b]) == truth(s, a, b, 0)
        for a in (0, 1) for b in (0, 1)
    )
    scores.append([ds, ls, single, both, lcorrect])

swap4 = sum(
    all(correct[s, a, b, c] for s in "DV" for c in (0, 1))
    for a in (0, 1) for b in (0, 1)
)
swapL = sum(
    label((L["D", a, b] - L["V", a, b]) / 2) is not None
    and label((L["D", a, b] - L["V", a, b]) / 2) == truth("D", a, b, 0)
    for a in (0, 1) for b in (0, 1)
)

geom = {}
for layer, pair in nums["matrices"].items():
    out = []
    for M in pair:
        n = len(M)
        blocks = n // 4
        w = [1 / 4, -1 / 4, -1 / 4, 1 / 4]
        co = [[0.0] * n for _ in range(blocks)]
        for i in range(blocks):
            co[i][4 * i:4 * i + 4] = w
        G = [
            [
                sum(co[i][r] * M[r][c] * co[j][c] for r in range(n) for c in range(n))
                for j in range(blocks)
            ]
            for i in range(blocks)
        ]
        di, vi = (1, 2) if n == 16 else (0, 1)
        p2 = (G[di][di] + G[vi][vi] + 2 * G[di][vi]) / 4
        j2 = (G[di][di] + G[vi][vi] - 2 * G[di][vi]) / 4
        out.append([G, p2, j2])
    geom[layer] = out
with open("result.json", "w", encoding="utf-8") as f:
    json.dump({"scores": scores, "swap": [swap4, swapL], "geom": geom},
              f, ensure_ascii=False, separators=(",", ":"))
