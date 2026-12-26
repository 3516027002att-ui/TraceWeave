"""七行、三列的代表性检查。只读论文集版，复用 check_table3 的版本校验。
python -B check_representatives.py 论文集版.pdf
"""
from itertools import combinations
from math import inf
from pathlib import Path
from sys import argv

from check_table3 import extract, recover


def subsets(items):
    for k in range(len(items)+1):
        yield from combinations(items, k)


def compare(rows, dist, ids, anchor, original=None):
    # 分开计算改动包含式和逐种观察、逐个锥函数的实际最大损失。
    def d(i,j):
        return dist(rows[i],rows[j])
    edits = {i: {j for j,t in enumerate(rows[i]) if original is not None and t!=rows[original][j]}
             for i in ids}
    legal = [tuple(i for i in ids if edits[i].isdisjoint(S)) for S in subsets(range(3))] if original is not None else [ids]
    def gap(i,j):
        return d(i,j)+d(j,anchor)-d(i,anchor)
    def bound(reps):
        return max(min((gap(i,j) for j in reps if edits[j] <= edits[i]), default=inf) for i in ids)
    def cones(reps):
        worst = 0
        for domain in legal:
            sub = set(domain).intersection(reps)
            if not sub:
                return inf
            for center in ids:
                def score(j):
                    return -d(center,j)-d(j,anchor)
                worst = max(worst, max(map(score,domain))-max(map(score,sub)))
        return worst
    costs = {}
    for R in subsets(ids):
        rho = bound(R)
        assert cones(R) == rho
        costs[R] = rho
    essential = tuple(i for i in ids if all(j==i or not edits[j]<=edits[i] or gap(i,j)>0 for j in ids))
    assert all((val == 0) == set(essential).issubset(R) for R,val in costs.items())
    return essential,costs


def main(path):
    _, data = recover(extract(path))
    rows = [tuple(int(cfg[k]) for k in ('h','dk','dv')) for _,_,cfg,_,_ in data[:7]]
    assert rows == [(8,64,64),(1,512,512),(4,128,128),(16,32,32),(32,16,16),(8,16,64),(8,32,64)]
    ids = tuple(range(7))
    def hamming(a,b):
        return sum(x!=y for x,y in zip(a,b))
    def l1(a,b):
        return sum(abs(x-y) for x,y in zip(a,b))
    def log_l1(a,b):
        assert all(t>0 and not (t & (t-1)) for t in a+b)
        return l1(tuple(map(int.bit_length,a)),tuple(map(int.bit_length,b)))
    core, costs = compare(rows,hamming,ids[1:],0)
    assert core == (1,2,5,6)
    by_size = []
    for k in ids[1:]:
        values = [v for R,v in costs.items() if len(R)==k]
        by_size.append((min(values),values.count(min(values))))
    assert by_size == [(1,2),(1,9),(1,16),(0,1),(0,2),(0,1)]
    print('Hamming',core,by_size)
    for metric in (l1,log_l1):
        core,_ = compare(rows,metric,ids[1:],0)
        assert core == (2,6)
        print(metric.__name__,core)
    for origin,a,expected in [(0,4,(0,4,5)),(4,6,(4,5,6))]:
        core,costs = compare(rows,hamming,ids,a,origin)
        assert core == expected
        print('x,a:',origin,a,'core:',core)
        if origin == 0:
            # B1 距离 base 为 1。改用 base 后，到 A4 的距离也由 2 上升至 3。
            assert costs[(0,4)]==2 and costs[(4,)]==inf


if __name__ == '__main__':
    main(Path(argv[1]))
