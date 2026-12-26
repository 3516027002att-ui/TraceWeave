"""Post-opening checks registered in 同文列与并列前.md. Do not relabel the primary outcome."""
from collections import Counter
from itertools import combinations
from fractions import Fraction
from math import comb
import sys
from check_choices import H,read,np,reserve,save
from stage_scores import sealed
from compare_columns import rank_vote
from results import CORE, MOVE, holm, summarize

EPS=1e-8


def bounds(row, j, n, tol):
    higher=sum(float(x)-float(row[j])>tol for x in row)
    no_lower=sum(float(x)-float(row[j])>=-tol for x in row)
    return int(no_lower<=n),int(higher<n)


def independent_primary(data,methods,comparison):
    v={}
    for m in CORE:
        doc={}
        for k,d in data.items():
            e=d["methods"][m]["pairs"]
            doc[k]=Fraction(sum(2*(t["margin"]>EPS)+(abs(t["margin"])<=EPS) for t in e),2*len(e))
        v[m]=doc
        assert abs(float(sum(doc.values())/len(doc))-methods[m]["pairs"]["macro"])<1e-14
    p=[]
    for r in comparison:
        v1,v2=v[CORE[2]],v[r["base"]]
        n=sum(v1[k]!=v2[k]for k in v1)
        w=sum(v1[k]>v2[k]for k in v1)
        assert r["sign"]==[w,len(data)-n,n-w]
        assert abs(float(sum(v1[k]-v2[k] for k in v1)/len(data))-r["delta"])<1e-14
        mass=sum(comb(n,i)for i in range(n+1)if abs(2*i-n)>=abs(2*w-n))
        p.append(Fraction(mass,2**n))
        assert p[-1]==Fraction(r["exact"])
    for j,r in enumerate(comparison):
        adj=min(1,max(2*min(p),p[j]))
        assert abs(r["holm"]-float(adj))<1e-14


def verdict(A,t):
    i,j,a,b=[t[s] for s in ("i","j","a","b")]
    delta=(A[i,a]-A[i,b])-(A[j,a]-A[j,b])
    return int(delta>EPS)-int(delta< -EPS)


def changes(k,old,new,ref,tasks):
    changes_by_key={}
    for w in "uw":
        for layer in ("0","12"):
            name=k+"_"+w+"_"+layer
            for add in (False,True):
                token=w+"_"+("T" if add else "")+"qwen"+layer
                X,Y=old[name],new[name]
                if add:X,Y=ref[k+"_b_T"]+rank_vote(X),ref[k+"_b_T"]+rank_vote(Y)
                assert np.array_equal(Y,ref[k+"_"+token])
                t=tasks[token]["pairs"]
                a=[verdict(X,p)for p in t]
                b=[verdict(Y,p)for p in t]
                assert b==[p["verdict"] for p in t]
                changes_by_key[token]=dict(n=len(a),old=a,new=b,flips=sum(x!=y for x,y in zip(a,b,strict=True)))
    return changes_by_key


def run():
    for n in ("核验前总封存","同文修订齐备","提议齐备","指派核算封存","全体提议封存","移位分数封存"):
        sealed(H/(n+".json"))
    D=read(H/"逐处复算.json")["articles"]
    doc=read(H/"answers.json")
    report=read(H/"分组结果.json")
    independent_primary(D,report["methods"],report["main"])
    V={k:d for k,d in D.items() if k!="t08"}
    diagnostic=dict(methods={m:summarize(V,m) for m in CORE},tests=holm(V))
    independent_primary(V,diagnostic["methods"],diagnostic["tests"])
    exact={}
    swaps={}
    flags=read(H/"同文可变行.json")["t08"]
    with np.load(H/"全体提议/combined.npz") as z,np.load(H/"移位分数/scores.npz") as moved, \
         np.load(H/"距离分数/distance.npz") as original, np.load(H/"同文距离/distance.npz") as repaired:
        dist=changes("t08",original,repaired,z,D["t08"]["methods"])
        for m in D["t08"]["methods"]:
            reserve()
            c=Counter()
            sensitivity={}
            for k,d in D.items():
                X=moved[k+"_b_Tqwen12"]if m==MOVE else z[k+"_"+m]
                slots=doc[k]["slots"]
                y=[t["j"]for t in slots]
                q=d["methods"][m]
                valid=[(i,j)for i,j in enumerate(y)if j>=0]
                orders=np.argsort(-X,axis=1,kind="stable").tolist()
                assert [a.index(b)+1 if b>=0 else 0 for a,b in zip(orders,y,strict=True)]==q["ranks"]
                for i,j in valid:
                    for n in (1,3):
                        hit=j in orders[i][:n]
                        c[f"orig{n}"]+=int(hit)
                        for tag,eps in (("exact",0.),("eps",EPS)):
                            lo,hi=bounds(X[i],j,n,eps)
                            assert lo<=hit<=hi
                            c[f"{tag}{n}lo"]+=lo
                            c[f"{tag}{n}hi"]+=hi
                for t in q["pairs"]:
                    assert verdict(X,t)==t["verdict"]
                    c[f"order{t['verdict']}_both{int(t['both'])}"]+=1
                    c[f"order{t['verdict']}_three{int(t['three'])}"]+=1
                    if t["both"]:assert t["verdict"]>=0
                if k!="t08":continue
                perm=list(range(X.shape[1]))
                perm[6],perm[8]=8,6
                assert np.array_equal(X,X[:,perm])
                for lim in (1,3):
                    a=[i for i,j in valid if (j in orders[i][:lim])!=(perm[j] in orders[i][:lim])]
                    if m!=MOVE:assert a==[i for i in flags[m]["top"][str(lim)] if y[i]in (6,8)]
                    sensitivity[str(lim)]=dict(changed=a,
                        hit_before=sum(j in orders[i][:lim] for i,j in valid),
                        hit_after=sum(perm[j] in orders[i][:lim] for i,j in valid))
                pairs=q["pairs"]
                linked=[t for t in pairs if t["a"]in (6,8) or t["b"]in (6,8)]
                for t in linked:
                    if {t["a"],t["b"]}=={6,8}:assert t["verdict"]==0
                sensitivity["pairs"]=dict(n=len(pairs),involving=len(linked),
                    before=sum(t["both"]for t in pairs),
                    after=sum(orders[t["i"]][0]==perm[t["a"]] and orders[t["j"]][0]==perm[t["b"]] for t in pairs))
            single=report["methods"][m]["single"]
            assert c["orig1"]==single["top"] and c["orig3"]==single["three"]
            assert sum(v for k,v in c.items() if "_both" in k)==271
            exact[m]=dict(c)
            swaps[m]=sensitivity
    print("without t08",[(m,diagnostic["methods"][m]["pairs"]["macro"]) for m in CORE],
          [(r["sign"],r["holm"])for r in diagnostic["tests"]])
    for m in CORE+[MOVE]:
        print(m,exact[m],swaps[m])
    print("changes",sum(o["flips"] for o in dist.values()))
    save("同文与列号",dict(without_t08=diagnostic,t08_swap=swaps,summary=exact,t08_distance=dist))


if __name__=="__main__":
    assert __debug__ and sys.argv[1:]==["--after-seal"]
    run()
