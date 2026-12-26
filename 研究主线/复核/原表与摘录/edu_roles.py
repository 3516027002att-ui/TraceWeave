"""Named input roles versus prediction equivalence. No student rows or predictions persisted."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from edu_scores import get,load_rows,calc_ols,dims,corr
from edu_math import *
from itertools import permutations
from math import factorial
from functools import lru_cache

def run():
    before=sha((ROOT/'回归换列核验前.md').read_bytes())
    with fetch_verified('d05') as z: data,_=get(z)
    g,_=load_rows(data)
    v=[r['values'] for row in ('experiment_post','control_post') for r in g[row]]
    n=len(v); assert n==70
    cols=trans(v)
    y=cols[5];true=tuple(range(4));labels=dims+['total']
    @lru_cache(None)
    def ols(s):
        return calc_ols([[1]+[row[i] for i in s] for row in v],y)
    def fit(s):return ols(tuple(sorted(s)))[2]
    def omit(s,i):return s[:i]+s[i+1:]
    matched=[]
    for choice in permutations(range(5),4):
        assert fit(choice)==fit(true)
        hits=[fit(omit(choice,j))==fit(omit(true,j))for j in true]
        matched.append((choice,hits))
    saved=[]
    for m in range(5):
        for s in combinations(true,m):
            ok=[choice for choice,h in matched if all(h[j] for j in s)]
            roles=[sorted({labels[k[j]] for k in ok})for j in true]
            saved.append(dict(omissions=s,n=len(ok),possible_columns=roles))
            assert len(ok)==(factorial(5) if m==0 else factorial(3)*2 if m==1 else factorial(4-m))
    print('matching assignments',[(u['omissions'],u['n'])for u in saved])
    assert saved[-1]['n']==1
    results=[]
    replacement=(0,1,2,4);base,beta,full,xx=ols(true)
    for j in true:
        f=fit(omit(true,j))
        alt=fit(omit(replacement,j))
        delta=[a-b for a,b in zip(full,f)]
        assert sum(delta)==0 and dot(delta,delta)>0
        u=[dot(delta,cols[k])/n for k in range(5)]
        assert u[j] and all(u[k]==0 for k in true if k!=j)
        assert u[4]==u[j]/4 and dot(delta,delta)==n*beta[j+1]*u[j]
        assert (alt==f)==(j==3)
        assert fit(replacement)==full
        change=[v-w for v,w in zip(alt,f)]
        assert dot(change,cols[4])==n*u[4] if j!=3 else not any(change)
        rms=sqrt(dot(change,change)/n)
        se=sqrt(dot(delta,delta)/n)
        scale=sqrt(var(cols[4])*(n-1)/n)
        low=abs(float(u[4]))/scale
        if j!=3:assert rms>=low-1e-13
        results.append(dict(omitted=labels[j],d_rms=fmt(se),d_cov=[str(c)for c in u],
                            replacement_rms=fmt(rms),necessary_rms_to_permit_total=fmt(low) if j!=3 else None,
                            weight_upper_factor_for_1_rms=fmt(2/abs(float(u[j])))))
    print('omission effects',[(r['omitted'],r['d_rms'],r['replacement_rms'],r['necessary_rms_to_permit_total'])for r in results])
    # Tests based on summary cells under the recorded rounding convention.
    r=load('翻转课堂核算.json')
    assert base==r['regression']['four']
    a=article('d05')
    mean_s=cells(a,'T9R8')[4]
    corr_s=cells(a,'T16R6')[2]
    def inside(x,s):
        l,h=interval(s)
        return l<=x<h
    summary=[]
    for j in range(5):
        avg=mean(cols[j][:35]); coef=corr(cols[j],y)
        summary.append(dict(source=labels[j],mean=str(avg),matches_mean=inside(avg,mean_s),
                            correlation=fmt(coef),matches_r=inside(coef,corr_s)))
    assert [r['source']for r in summary if r['matches_mean'] and r['matches_r']]==['intrinsic','total']
    # Duplicating projected predictions with one response, a deletion
    # and two univariate printed cells. Different quantifiers are kept separate.
    survivors=[]
    for choice,h in matched:
        target=choice[3]
        if not (summary[target]['matches_mean'] and summary[target]['matches_r']):continue
        reduced=omit(choice,3)
        if fit(reduced)!=fit(omit(true,3)):continue
        survivors.append(choice)
    assert len(survivors)==12
    for i in true:
        assert any(choice[i]!=i for choice in survivors)
    print('mean, r, all predictions, and leave-4-out',len(survivors))
    # A coded query for the finite dictionary. Every queried set has size 1, 2, or 3.
    bank={}
    for m in (1,2,3):
        subsets=list(combinations(range(5),m))
        for s in subsets:bank[s]=fit(s)
    assert len(set(tuple(f)for f in bank.values()))==25
    separations={}
    for m in (1,2,3):
        options=[s for s in bank if len(s)==m]
        worst=min((sum((a-b)**2 for a,b in zip(bank[u],bank[w]))/n,u,w)
                    for u,w in combinations(options,2))
        separations[m]=dict(closest=worst[1:],rms=fmt(sqrt(worst[0])))
    witness=[(0,3),(1,3),(2,3)]
    signatures={tuple(tuple(sorted(choice[j]for j in sub))for sub in witness) for choice,h in matched}
    assert len(signatures)==120
    # Detect which raw correlations, regression coefficients or labels can be swapped.
    print('reduced-model separation',separations)
    return dict(before=before,labels=labels,zero_based=True,n=n,permutations=len(matched),
                finite=dict(query_positions=witness,distinct_signatures=len(signatures),minimum_by_cardinality=separations),
                unique_models=ols.cache_info().currsize,base=base,summary=summary,subsets=saved,
                mean_and_r_all_and_minus4=len(survivors),effects=results)
if __name__=='__main__': execute('回归角色复核.json',run)
