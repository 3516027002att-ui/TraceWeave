"""A metric should not reward a duplicate, nor let it move other decisions unnoticed."""
from collections import Counter,defaultdict
from fractions import Fraction
from itertools import combinations
from pathlib import Path
import sys
from stage_scores import H,read,sealed,digest,lock,validate_provider,copy
from check_choices import save,np,reserve
from results import CORE
from verify_assign import sign

NAME="再列一段"
OUT=H/NAME
RAW=["Sym","BM","Chr","Mini","qwen0","qwen12"]


def collect(work):
    sealed(H/(NAME+"登记.json"))
    run=read(OUT/"run.json")
    validate_provider(run)
    assert run["exit"]==0 and run["spec_sha256"]==digest(H/(NAME+".txt"))
    for n,h in read(H/(NAME+"输入.json")).items():assert digest(work/n)==h
    assert read(work/"slots.json")=={k:dict(slots=[dict(p=t["p"])for t in items])for k,items in read(H/"盲读位置.json").items()}
    for name in ("duplicate.py","changes.json"):copy(work/name,OUT/name)
    lock(H/(NAME+"交回.json"),[H/(NAME+"登记.json")]+list(OUT.iterdir()))


def increments(A,par,n):
    # Compare every ordered cell pair directly, adding votes to the paragraph of the higher cell.
    # Row 0 holds all rows. Row g+1 isolates the duplicate cells in paragraph g.
    values=A.ravel()
    hist=np.zeros((1+n,len(values)),dtype=np.int64)
    for j in range(len(par)):
        v=(A[j,:,None]>=values[None,:]-1e-8).sum(0)
        hist[par[j]+1]+=v
        hist[0]+=v
    assert np.array_equal(hist[0],hist[1:].sum(0))
    return hist.reshape(1+n,*A.shape)


def triplet(h,extra):
    mask=[0,1,2,3]+extra
    def fused(c):
        res=c[0].copy()
        for t in c[1:]:res+=t
        return res
    raw=[1./(12+h[t])for t in mask]
    return fused(raw)


def score(m,i,j,a,b):
    return float((m[i,a]-m[i,b])-(m[j,a]-m[j,b]))


def frac(ranks,ids,i,j,a,b):
    detail={}
    for h in ids:
        rank=ranks[h]
        q=[int(rank[u,v]) for u,v in [(i,a),(j,b),(i,b),(j,a)]]
        v=sum(Fraction(z,12+t)for z,t in zip([1,1,-1,-1],q,strict=True))
        detail[RAW[h]]=dict(rank=q,delta=str(v),approx=float(v))
    return detail


def check():
    for t in ("再列一段登记","再列一段交回","提议齐备","原位分数封存"):sealed(H/(t+".json"))
    S=read(OUT/"changes.json");D=read(H/"逐处复算.json")["articles"]
    docs=read(H/"answers.json")
    assert set(S)==set(D)==set(docs) and len(S)==33
    totals={m:Counter()for m in CORE};keys={m:defaultdict(set)for m in CORE};trace={m:[]for m in CORE}
    error=0.;npars=0
    with np.load(H/"全体提议/combined.npz")as z:
        for k,d in docs.items():
            reserve()
            Y=[t["j"]for t in d["slots"]]
            par=[t["p"]for t in d["slots"]]
            n=max(par)+1
            assert set(par)==set(range(n)) and set(S[k])=={str(i)for i in range(-1,n)}
            npars+=n
            A=[z[k+"_b_"+t]for t in RAW]
            h=[increments(x,par,n)for x in A]
            H0=[v[0] for v in h]
            for mid,m in enumerate(CORE):
                extra=[3+mid] if mid else []
                ids=[0,1,2,3]+extra
                ref=triplet(H0,extra)
                assert np.array_equal(ref,z[k+"_"+m])
                oldord=np.argsort(-ref,axis=1,kind="stable").tolist()
                totals[m]["original_rows"]+=len(Y)
                pairs=D[k]["methods"][m]["pairs"]
                totals[m]["original_pairs"]+=len(pairs)
                for g in range(-1,n):
                    newH=H0 if g<0 else [b+v[g+1]for b,v in zip(H0,h,strict=True)]
                    new=triplet(newH,extra)
                    submitted=np.asarray(S[k][str(g)][mid])
                    gap=float(np.abs(new-submitted).max())
                    assert new.shape==submitted.shape and gap<1e-12,(k,m,g,gap)
                    error=max(error,gap)
                    totals[m]["cells_checked"]+=new.size
                    if g<0:continue
                    # Keep one unit of mass per original row: both copies now get half each.
                    corrected=[H0[j0]-h[j0][g+1]+h[j0][g+1]/2+h[j0][g+1]/2 for j0 in range(6)]
                    assert all(np.array_equal(old,corr)for old,corr in zip(H0,corrected,strict=True))
                    assert np.array_equal(triplet(corrected,extra),ref)
                    sel=np.argsort(-new,axis=1,kind="stable").tolist()
                    for idx,t in enumerate(Y):
                        if par[idx]==g:continue
                        def rowadd(tag):
                            totals[m][tag]+=1;keys[m][tag].add((k,idx))
                        rowadd("row")
                        if oldord[idx][0]!=sel[idx][0]:
                            rowadd("top")
                            if oldord[idx][0]==t:rowadd("top_lost")
                            if sel[idx][0]==t:rowadd("top_gain")
                        if set(oldord[idx][:3])!=set(sel[idx][:3]):rowadd("three")
                    source={t for t,p in zip(Y,par,strict=True)if p==g}
                    for p in pairs:
                        if p["p"]==g:continue
                        i,j,a,b=[p[t]for t in ("i","j","a","b")]
                        assert par[i]==par[j]!=g
                        unrelated=source.isdisjoint([a,b])
                        def add(tag):
                            totals[m][tag]+=1;keys[m][tag].add((k,i,j))
                        add("pair")
                        if unrelated:add("separate_source_pair")
                        both=sel[i][0]==a and sel[j][0]==b
                        if p["both"]!=both:add("both_loss" if p["both"]else "both_gain")
                        old=score(ref,i,j,a,b);v=score(new,i,j,a,b)
                        assert sign(old)==p["verdict"]
                        if sign(old)==sign(v):continue
                        add("sign_change")
                        if sign(v)*sign(old)==-1:add("reverse")
                        if sign(old)==1:add("lost_positive")
                        if sign(v)==1:add("gain_positive")
                        if unrelated:add("separate_source_change")
                        x=frac(H0,ids,i,j,a,b);y=frac(newH,ids,i,j,a,b)
                        assert abs(float(sum(Fraction(z["delta"])for z in x.values()))-old)<1e-14
                        assert abs(float(sum(Fraction(z["delta"])for z in y.values()))-v)<1e-14
                        trace[m].append(dict(k=k,original=p["p"],duplicate=g,duplicates=par.count(g),
                          others=sorted(source),disjoint=unrelated,rows=[i,j],cols=[a,b],before=old,after=v,
                          original_both=p["both"],copy_both=both,raw=[x,y]))
    assert npars==408
    distinct={m:{tag:dict(items=len(v),docs=len({row[0]for row in v}))for tag,v in keys[m].items()}for m in CORE}
    for m in CORE:
        print(m,dict(totals[m]))
        print({t:z for t,z in distinct[m].items()if t in ("top","three","sign_change","reverse","separate_source_change","both_gain","both_loss")})
    print("max error",error)
    save("重复计分核对",dict(paragraphs=npars,totals=totals,distinct=distinct,trace=trace,max_error=error))


if __name__=="__main__":
    assert __debug__
    if sys.argv[1]=="collect":collect(Path(sys.argv[2]))
    else:assert sys.argv[1:]==["--check"]
    check()
