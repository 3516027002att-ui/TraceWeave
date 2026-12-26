"""Check cyclic obstructions with an independent permutation optimum and feasible potentials."""
from check_tree import ROOT, read, verify, cli, MODELS
from itertools import permutations
from collections import defaultdict, Counter
from math import fsum

EPS=1e-8
K=range(4)


def recover(rows,indices,given):
    cost={(i,j):min((rows[n][-1][j]-rows[n][-1][i],n)
                   for n in indices if rows[n][3]==i) for i in K for j in K}
    cand=defaultdict(list)
    best_mixed=float("inf")
    for p in permutations(K):
        moved=[i for i in K if i!=p[i]]
        if not moved:continue
        sumval=fsum(cost[i,p[i]][0] for i in moved)
        # An assignment can contain several disjoint cycles. Check it anyway.
        best_mixed=min(best_mixed,sumval/len(moved))
        path=[]
        a=min(moved)
        while a not in path:
            path.append(a)
            a=p[a]
        assert a==path[0]
        if len(path)!=len(moved):continue
        group=[cost[i,p[i]][1] for i in path]
        cand[len(path)].append((sumval/len(path),path,group))
    assert [len(cand[v]) for v in (2,3,4)]==[6,8,6]
    low=[]
    for n,(value,cycle,witness) in enumerate(given,2):
        b,seq,pts=min(cand[n])
        assert abs(value-b)<1e-10 and len(cycle)==n and cycle[0]==min(cycle)
        [copy]=[item for item in cand[n] if item[1]==cycle and item[2]==witness]
        assert abs(copy[0]-value)<1e-10
        low.append(b)
    level=min(low)
    assert abs(level-best_mixed)<1e-10
    # b[j] <= b[i] + m[i,j] - level for all i -> j.
    potential=[0.]*4
    for _ in range(3):
        potential=[min([potential[j]]+[potential[i]+cost[i,j][0]-level for i in K if i!=j]) for j in K]
    actual=min(rows[t][4][j]-rows[t][4][rows[t][3]]+potential[rows[t][3]]-potential[j]
               for t in indices for j in K if j!=rows[t][3])
    assert abs(actual-level)<1e-9
    return low,potential


def main():
    verify(ROOT/"共同修正前.json")
    verify(ROOT/"共同修正封存.json")
    sources=read(ROOT/"参照/ref.json")
    names={(m,j):n for m,j,n in read(ROOT/"names.json")}
    reports=read(ROOT/"共同修正/cycles.json")
    assert set(sources)==set(reports)==set(MODELS)
    result={}
    for k,layers in sources.items():
        assert set(layers)==set(reports[k])
        out=result[k]={}
        for h,data in layers.items():
            leaf=out[h]={}
            rows=data["raw"]
            keys=defaultdict(lambda:defaultdict(list))
            for n,(m,j,r,i,dist) in enumerate(rows):
                for v,g in [("spot",(m,j,r)),("item",(m,j)),("month",(m,)),("name",(names[m,j],)),("pool",())]:
                    keys[v][g].append(n)
            assert set(keys)==set(reports[k][h])
            for v,sets in keys.items():
                entry=reports[k][h][v]
                assert [f[0] for f in entry]==[list(i) for i in sorted(sets)]
                counts=Counter()
                certs=[]
                for g,*given in entry:
                    indices=sets[tuple(g)]
                    low,bias=recover(rows,indices,given)
                    lev=min(low)
                    counts.update(n=1,feasible=int(lev>EPS),pairs=int(low[0]>EPS),strictly_bad=int(lev< -EPS),
                                  long_blocks=int(lev<=EPS<low[0]),small=int(abs(lev)<1e-4))
                    if h=="0": assert lev==0
                    pts=given[low.index(lev)]
                    certs.append(dict(key=g,rows=len(indices),levels=low,minimum=lev,potential=bias,
                                      cycle=pts[1],limits=[rows[t][:4] for t in pts[2]]))
                leaf[v]=dict(summary=dict(counts),cases=certs)
            if h in ["12","16"]:
                print(k,{v:[a["summary"][j] for j in ["feasible","n","long_blocks"]] for v,a in leaf.items()})
    return result


if __name__=="__main__":
    cli(main)
