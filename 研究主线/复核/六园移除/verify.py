import json
from collections import Counter

with open('data.json', encoding='utf-8') as f:
    data = json.load(f)

R = 6
assert len(data) == R and all(len(row) == 4 for row in data)
vals = [sorted({row[j] for row in data}) for j in range(4)]
pos = [{v: i for i, v in enumerate(vals[j])} for j in range(4)]
cnt = [Counter(row[j] for row in data) for j in range(4)]
rem = [[cnt[j][v] for v in vals[j]] for j in range(4)]
row_sums = [sum(row) for row in data]
total5 = sum(row[0] for row in data)
total7 = sum(row[2] for row in data)

cands = []
for s in row_sums:
    cur = []
    for a in vals[0]:
        for b in vals[1]:
            for c in vals[2]:
                d = s - a - b - c
                if d in pos[3]:
                    cur.append((pos[0][a], pos[1][b], pos[2][c], pos[3][d]))
    cands.append(cur)

order = sorted(range(R), key=lambda i: len(cands[i]))
grid = [None] * R
ans = []

def feasible(k):
    for i in order[k:]:
        lo = hi = 0
        for j in range(4):
            active = [v for v, n in zip(vals[j], rem[j]) if n]
            lo += active[0]
            hi += active[-1]
        if not lo <= row_sums[i] <= hi:
            return False
    return True

def dfs(k):
    if k == R:
        flat = [vals[j][grid[i][j]] for i in range(R) for j in range(4)]
        less, equal = [], []
        for i in range(R):
            left = grid[i]
            s5 = total5 - vals[0][left[0]]
            s7 = total7 - vals[2][left[2]]
            if s7 < 2 * s5:
                less.append(i + 1)
            elif s7 == 2 * s5:
                equal.append(i + 1)
        ans.append([flat, less, equal])
        return
    i = order[k]
    for cand in cands[i]:
        if all(rem[j][cand[j]] for j in range(4)):
            for j in range(4):
                rem[j][cand[j]] -= 1
            grid[i] = cand
            if feasible(k + 1):
                dfs(k + 1)
            for j in range(4):
                rem[j][cand[j]] += 1

dfs(0)
keys = [tuple(a[0]) for a in ans]
original = tuple(x for row in data for x in row)
if len(set(keys)) != len(keys) or original not in keys:
    raise SystemExit('失败')
ans.sort(key=lambda a: a[0])
with open('result.json', 'w', encoding='utf-8') as f:
    json.dump(ans, f, ensure_ascii=False, separators=(',', ':'))
