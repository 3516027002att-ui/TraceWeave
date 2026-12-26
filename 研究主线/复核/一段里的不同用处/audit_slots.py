"""Verify submitted ranks, all swaps, original-vs-best and leave-one-row scores by a count recursion."""
import math
from functools import lru_cache
from collections import Counter,defaultdict
from itertools import combinations
from verify_pool import *
from mask import DEV,TEST
MAIN=['b_T','b_Tqwen0','b_Tqwen12']
EPS=1e-8
def verdict(x):return int(x>EPS)-int(x<-EPS)
def same(x,y):return abs(x-y)<2e-11
def plan(z):return {p:[i for i,r in enumerate(z)if r['p']==p]for p in sorted(set(x['p']for x in z))}
def best(x,sites,truth,target=None):
    cols=sorted(set(truth))
    counts=tuple(truth.count(j)for j in cols)
    @lru_cache(None)
    def opt(rem,changed):
        r=len(sites)-sum(rem)
        if r==len(sites):return 0 if changed or target is not None else -math.inf
        hi=-math.inf
        for h,c in enumerate(rem):
            if not c:continue
            j=cols[h]
            if target is not None and r==target[0]and j!=target[1]:continue
            v=x[sites[r],j]if target is None or r!=target[0]else 0
            hi=max(hi,v+opt(rem[:h]+(c-1,)+rem[h+1:],changed or j!=truth[r]))
        return hi
    return opt(counts,False)
def verify_one(doc,key,meta,methods,leave,npz):
    counts=Counter();cycles=[];absences=[]
    z=meta['slots'];P=plan(z);n=meta['m'];a=[r['j']for r in z]
    assert min(a)>=0 and max(a)<n
    for method,r in methods.items():
        X=npz[doc+'_'+method]
        assert X.shape==(len(z),n)
        ranks=[1+sum((row[j]>row[t]or row[j]==row[t]and j<t)for j in range(n))for row,t in zip(X,a)]
        assert ranks==r['ranks']
        counts['rank']+=len(ranks)
        si=ai=le=0
        for p,sites in P.items():
            truth=[a[i]for i in sites]
            if len(set(truth))<2:continue
            deltas=[]
            for i,j in combinations(sites,2):
                if a[i]==a[j]:continue
                d=float((X[i,a[i]]-X[i,a[j]])-(X[j,a[i]]-X[j,a[j]]))
                l,h,val,v,main,stype=r['swaps'][si];si+=1
                assert (l,h)==(i,j)and same(val,d)and v==verdict(d)
                assert main==((not z[i]['risk'])and (not z[j]['risk'])and z[j]['at']-z[i]['at']>=8)
                assert stype==(z[i]['kind']==z[j]['kind'])
                if method.startswith('a_'):assert d==0
                deltas.append([i,j,d])
            obj=r['assignments'][ai];ai+=1
            assert obj['p']==p and sites==obj['sites']and obj['truth']==truth
            seq=obj['best'];assert seq!=truth and sorted(seq)==sorted(truth)
            total=math.fsum(X[i,t]for i,t in zip(sites,truth))
            expected=best(X,sites,truth);diff=total-expected
            assert same(math.fsum(X[i,j]for i,j in zip(sites,seq)),expected)
            assert same(diff,obj['gap'])and obj['verdict']==verdict(diff)
            allgood=all(v>EPS for i,j,v in deltas)
            assert obj['pair_strict']==allgood
            if method.startswith('a_'):assert verdict(diff)==0
            if allgood and diff<-EPS:
                cols=sorted(set(truth))
                cycles.append(dict(doc=doc,method=method,p=p,cols=cols,matrix=X[np.ix_(sites,cols)].tolist(),deltas=deltas,**{k:v for k,v in obj.items()if k!='p'}))
            if method not in MAIN:continue
            for pos,i in enumerate(sites):
                q=leave[method][le];le+=1
                assert (q['p'],q['i'],q['a'],q['sites'])==(p,i,a[i],sites)
                cols=sorted(set(truth));U={b:best(X,sites,truth,(pos,b))for b in cols}
                parts=defaultdict(list)
                for b,item in zip(cols,q['alternatives'],strict=True):
                    counts['forced']+=1
                    s=item['seq'];assert item['b']==b and s[pos]==b and sorted(s)==sorted(truth)
                    assert same(U[b],item['U'])and same(U[b],math.fsum(X[k,j]for k,j in zip(sites,s) if k!=i))
                    d=X[i,a[i]]-X[i,b];e=U[a[i]]-U[b]
                    for tag,value in [('d',d),('e',e),('g',d+e)]:
                        assert same(item[tag],value)
                        if b!=a[i]:parts[tag].append((float(value),b))
                margins={tag:min(ls)[0]for tag,ls in parts.items()}
                pattern=''.join(str(int(margins[t]>EPS))for t in 'deg')
                if len(cols)==2 and pattern=='001':assert margins['d']+margins['e']<=2*EPS
                absences.append(dict(doc=doc,method=method,p=p,i=i,truth=a[i],rank=int(ranks[i]),pattern=pattern,
                         margins=margins,rivals={tag:min(ls)[1]for tag,ls in parts.items()},num_cols=len(cols)))
        assert (si,ai)==(len(r['swaps']),len(r['assignments']))
        if method in MAIN:assert le==len(leave[method])
        counts.update(swap=si,assignment=ai,omission=le)
    return counts,cycles,absences
def run():
    assert __debug__
    for name in ('提议齐备','逐处计分前','逐处计分封存','留空续前','留空续封存'):verify(HERE/(name+'.json'))
    jd=read('逐处计分/judge.json');absent=read('留空续/absent.json');answers=read('answers.json')
    total=Counter();cases=[];notes=[]
    assert set(answers)==set(jd)==set(absent)==set(ALL)
    with np.load('相同输入/fixed.npz')as scores:
        assert set(scores.files)=={d+'_'+m for d,v in jd.items()for m in v}
        for d in ALL:
            assert len(jd[d])==148 and set(absent[d])==set(MAIN)
            counts,cycles,omit=verify_one(d,None,answers[d],jd[d],absent[d],scores)
            total.update(counts);cases+=cycles;notes+=omit
    print(total,len(cases))
    save('指派证书核对.json',dict(counts=dict(total),cycles=cases))
    save('局部与其余各处.json',notes)
if __name__=='__main__':run()
