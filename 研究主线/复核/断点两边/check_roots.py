"""An independent determinant expansion, with no polynomial interpolation.

On [u,v] every column is affine in t. Collect terms with k right columns,
so after division by C(4,k) these are exactly the Bernstein coefficients.
Re-expand on each subinterval using exact endpoints, without de Casteljau.
"""
from check_dual import *
from itertools import product
def audit():
    for tag in ['同根前','同根封存','共用封存']:
        verify(tag+'.json')
    assert read('n.json')==masses()
    claim=read('同根/exclusion.json')
    n=read('n.json');T=len(n)-1
    df=data()
    left=Side(df,False)
    right=Side(df,True)
    targets=list(range(70,87))
    coeff={t:right.ordinary(t)/right.L for t in targets}
    assert min(coeff.values())>0
    def end(j,y,d):
        # For a finite interval y/d is added to j. On the infinite tail the
        # reciprocal parametrization t=T/b makes both endpoints evaluable.
        if j<T:
            cum=right.cums[0][j+1]
            p,q=d*j+y,d
        else:
            cum=right.cums[0][-1]
            p,q=d*T,y
        sums=[p*m-q*k for m,k in zip(cum,cum[1:])]
        return [sums[i:i+4] for i in range(4)],{t:max(p-q*t,0) for t in targets}
    # Every normal matrix is positive definite throughout the ranges in the check:
    # at least four distinct supported bins in the first 70, all strictly positive.
    assert sum(y>0 for y in n[:70])>=4
    observed=[]
    empty=0
    simple=0
    def verify_interval(j,e,k):
        nonlocal empty,simple
        G0,w0=end(j,k,2**e);G1,w1=end(j,k+1,2**e)
        values={u:[0]*5 for u in targets}
        for choices in product((0,1),repeat=4):
            degree=sum(choices)
            # Select each row at one endpoint. Symmetry allows rows instead of columns.
            rows=[(G0,G1)[c][i] for i,c in enumerate(choices)]
            v=adjrow(rows,3)
            ds=dot(v,[a[3] for a in rows])
            assert ds==det(rows)
            for t in targets:
                v3=sum(v[i]*(w0,w1)[c][t]*t**i for i,c in enumerate(choices))
                a=coeff[t]
                values[t][degree]+=a.numerator*ds-a.denominator*v3
        active=[u for u,r in values.items() if min(r)<=0<=max(r)]
        if len(active)>1:
            assert e<12
            verify_interval(j,e+1,2*k);verify_interval(j,e+1,2*k+1)
        elif active:
            observed.append([j,e,k,active])
            v=values[active[0]]
            # Descartes after t=z/(1+z); exact count when there is just one variation.
            q=[s>0 for s in v if s]
            assert v[0]*v[-1]<0 and sum(x!=y for x,y in zip(q,q[1:]))==1
            simple+=1
        else:empty+=1
    for j in range(70,T+1):verify_interval(j,0,0)
    assert claim==dict(segments=T+1-70,empty=empty,leaves=observed,multiple=0)
    assert Counter(q[-1][0] for q in observed)==Counter({x:2 for x in targets})
    rc=read('合用核对.json')
    assert rc['certified']==len(targets)
    # Reprove the common point using only the smaller [25,38] bracket.
    goal=F(-177,10000)
    limits=sorted([left.value(25),left.value(38)])
    for k,t in zip(targets,rc['roots'],strict=True):
        lo,hi=map(F,t['b'])
        assert t['t']==k and right.coeff(lo,k)>=0 and right.coeff(hi,k)<=0
        a,b=right.ratio_corners(lo,hi)
        assert limits[0]<a-goal<=b-goal<limits[1]
    assert all(right.coeff(70,k)>0 for k in targets)
    assert limits[0]<right.value(70)-goal<limits[1]
    # Stronger uniform statement: for every b in [70,87] the target is jointly attainable.
    ranges=[right.ratio_corners(F(i),F(i+1)) for i in range(70,87)]
    envelope=[min(t[0] for t in ranges)-goal,max(t[1] for t in ranges)-goal]
    sufficient=bool(limits[0]<envelope[0] and envelope[1]<limits[1])
    total=sum(n[70:87])
    worst=max(n[70:87]);who=n.index(worst,70,87)
    stats=dict(segments=T+1-70,one=len(observed),none=empty,max_depth=max(q[1] for q in observed),
               levels=targets,total=total,largest=[who,worst],bound=total-worst,stable=0,
               left=crt(limits),required=crt(envelope),uniform=sufficient,isolated_roots=simple)
    print(stats['one'],empty,simple,total,worst,total-worst,sufficient,list(map(float,envelope)))
    return stats
if __name__=='__main__':main(audit)
