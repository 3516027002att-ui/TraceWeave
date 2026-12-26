"""Exact arithmetic on the archived float32 arrays for the three-context obstruction."""
from check_tree import ROOT, OLD, BATCH, read, verify, cli, np
from collections import defaultdict
from itertools import product, permutations, combinations
from fractions import Fraction
from math import lcm

CTX=[("2025-01",16,"A"),("2025-03",21,"A"),("2025-03",21,"C")]
K=range(4)


def units(x):
    n,d=float(x).as_integer_ratio()
    assert d>0 and (1<<149)%d==0
    return n*((1<<149)//d)


def exact_example(contexts,expected,k,h):
    verify(ROOT/"冲突前.json")
    verify(ROOT/"执行封存.json")
    verify(ROOT/"实现封存.json")
    labels=read(OLD/"groups.json")["classes"]
    selected={}
    article=read(ROOT/"实现/cases.json")
    for code,batch in article.items():
        meta=read(BATCH/f"{k}/{code}.json")
        with np.load(BATCH/f"{k}/{code}.npz") as fp:
            raw=fp[h]
            assert raw.dtype==np.float32
            for ind,(m,j,r,p,text,a,b) in enumerate(batch):
                if p not in labels:continue
                if (m,j,r) in contexts:
                    assert text[a:b]==expected
                elif not (m<"2025" and r=="B"):continue
                _,_,l,w=meta["refs"][ind]
                selected[m,j,r,labels.index(p)]=raw[l:w].copy()
    total={(m,j,r) for m,j,r,p in selected if m<"2025"}
    n=len(contexts)
    assert len(total)==44 and len(selected)==(44+n)*4
    ppc=lcm(*(len(arr) for arr in selected.values()))
    scale=(1<<149)*ppc*44
    def averaged(entry,divisor):
        a=selected[entry]
        mul=(ppc//len(a))*(44//divisor)
        return [sum(map(units,col))*mul for col in a.T]
    center=[]
    for p in K:
        terms=[averaged((*row,p),44) for row in sorted(total)]
        center.append([sum(v) for v in zip(*terms)])
    diff={}
    maxdiff=0.
    joined=read(ROOT/"参照/ref.json")[k][h]["raw"]
    for r,p in product(range(n),K):
        x=averaged((*contexts[r],p),1)
        d=[sum((a-b)**2 for a,b in zip(x,z)) for z in center]
        [archived]=[q[-1] for q in joined if q[:4]==[*contexts[r],p]]
        for j in K:
            diff[r,p,j]=d[j]-d[p]
            gap=abs(float(Fraction(d[j]-d[0],scale**2))-archived[j])
            maxdiff=max(maxdiff,gap)
    assert maxdiff<1e-9
    items=[]
    for size in range(1,n+1):
        for positions in combinations(range(n),size):
            def cycle(path):
                edges=[min((diff[n,i,j],n) for n in positions)
                       for i,j in zip(path,path[1:]+path[:1])]
                avg=Fraction(sum(e[0] for e in edges),len(path)*scale**2)
                return avg,path,edges
            tight=[min(cycle(t) for t in permutations(K,n) if t[0]==min(t)) for n in (2,3,4)]
            v,path,edges=min(tight)
            assert (v>Fraction(1,10**8))==(size<n)
            assert all(t[0]>Fraction(1,10**8) for t in tight[:n-2])
            details=[dict(source=i,against=j,context=r,scaled=str(u),value=float(Fraction(u,scale**2)))
                     for i,j,(u,r) in zip(path,path[1:]+path[:1],edges)]
            items.append(dict(selected=list(positions),min_by_len=[float(z[0]) for z in tight],
                              exact_mean=str(v),min_mean=float(v),evidence=details))
    assert len(items[-1]["evidence"])==n
    print("integer scale",scale,"maxdiff",maxdiff)
    for z in items:print(z["selected"],z["min_mean"])
    return dict(contexts=[list(c) for c in contexts],labels=labels,squared_scale=str(scale**2),maxdiff=maxdiff,results=items)


def main():
    record=exact_example(CTX,"Civilian aircraft","dec","12")
    assert [e["source"] for e in record["results"][-1]["evidence"]]==[1,3,2]
    return record


if __name__=="__main__":
    cli(main)
