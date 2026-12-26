"""Check a whole interval of main bandwidths by interpolation with integer data.

The auxiliary fits use exact orthogonal polynomials. They are fixed-design,
fixed-bandwidth sensitivity checks, not estimates of an author's bandwidth.
"""
from rd_common import *
from fractions import Fraction as F
from math import comb
def masses():
    df=data()
    counts=np.bincount(df.Alcohol1.to_numpy(dtype=int))[80:]
    return [int(v) for v in counts]
def weights(n,h,degree):
    # q_j are monic, obtained by exact Gram-Schmidt in increasing degrees.
    x=list(range(len(n)))
    w=[max(F(h)-t,0) for t in x]
    def inner(a,b):return sum(p*s*u*v for p,s,u,v in zip(n,w,a,b) if s)
    qs=[];norm=[]
    for j in range(degree+1):
        q=[F(t**j) for t in x]
        for a,b in zip(qs,norm):
            z=inner(q,a)/b
            q=[r-z*s for r,s in zip(q,a)]
        b=inner(q,q)
        assert b>0
        qs.append(q);norm.append(b)
    if degree==3:
        return [s*t/norm[-1] for s,t in zip(w,qs[-1])]
    return [wi*sum(q[0]*q[ix]/v for q,v in zip(qs,norm)) for ix,wi in enumerate(w)]
def moment(n,a,d):
    return [sum(v*k*t**p for t,(v,k) in enumerate(zip(n,a))) for p in range(d+1)]
def crt(v):
    return [str(F(k)) for k in v]
def gram(n,h):
    s=[sum((F(h)-x)*c*(x**i) for x,c in enumerate(n[:87])) for i in range(5)]
    # Row zero of the adjugate and det of a 3x3 moment matrix.
    p=s[2]*s[4]-s[3]**2
    q=s[2]*s[3]-s[1]*s[4]
    r=s[1]*s[3]-s[2]**2
    det=p*s[0]+q*s[1]+r*s[2]
    assert det>0
    return det,[(F(h)-x)*(p+q*x+r*x*x) for x in range(87)]
def bounds(values):
    # Values at t=0,1/3,2/3,1 of a polynomial of degree <=3 in t.
    a,b,c,d=values
    B=(18*b-9*c-5*a+2*d)/6
    C=(18*c-9*b+2*a-5*d)/6
    co=[a,B,C,d]
    for t,v in zip([F(i,3) for i in range(4)],values):
        assert sum(k*comb(3,j)*t**j*(1-t)**(3-j) for j,k in enumerate(co))==v
    return co
def interval(n):
    points=[F(173,2)+F(i,6) for i in range(4)]
    g=[gram(n,h) for h in points]
    det=bounds([r for r,k in g])
    assert min(det)>0
    ratios={}
    for x in range(87):
        num=bounds([k[x] for r,k in g])
        ratios[x]=[v/d for v,d in zip(num,det)]
    total=[sum(n[x]*ratios[x][j] for x in range(70,87)) for j in range(4)]
    L=[sum(n[x]*ratios[x][j]*x**3 for x in range(87)) for j in range(4)]
    for j in range(4):
        for p in range(3):
            assert sum(n[x]*ratios[x][j]*x**p for x in range(87))==int(p==0)
    low=min(min(ratios[x]) for x in range(70,87))
    assert low>0
    return dict(h=crt(points),det=crt(det),smallest=str(low),group=crt(total),L=crt(L),
                ratios={str(x):crt(ratios[x]) for x in range(70,87)})
def audit():
    for f in ('作用前','作用封存'):verify(f+'.json')
    claim=read('作用/influence.json')
    n=masses()
    assert n[70:87]==claim['n']
    verify('首次数量封存.json')
    assert [sum(n[70:70+j]) for j in (11,13)]==claim['small']
    ordered=sorted(n[70:87])
    corrected=[sum(ordered[:j]) for j in (11,13)]
    # Independent equivalent computation: discard the k largest levels instead.
    assert [sum(n[70:87])-sum(sorted(n[70:87],reverse=True)[:j]) for j in (6,4)]==corrected
    assert corrected!=claim['small']
    out={'main':interval(n),'counts':corrected,'reported_prefix_sums':claim['small']}
    print('positive',float(F(out['main']['smallest'])),'aggregate bounds',list(map(float,map(F,out['main']['group']))))
    aux={}
    grid=[40,65,70,72,75,80,85,87,90,95,100,110,125,150,220,400]
    for b in grid:
        aux[b]=weights(n,b,3)
        assert moment(n,aux[b],3)==[0,0,0,1]
    for h,row in zip([F(173,2),F(347,4),F(87)],claim['rows'],strict=True):
        assert F(row['h'])==h
        a=weights(n,h,2)
        m=moment(n,a,3)
        assert m[:3]==[1,0,0] and m[3]==F(row['L'])
        det,pol=gram(n,h)
        assert list(map(F,row['A']))==a[70:87]==[c/det for c in pol[70:87]]
        result=[]
        for b,(key,z,y) in zip(grid,row['C'],strict=True):
            assert key==b
            combined=[v-m[3]*w for v,w in zip(a,aux[b])]
            assert moment(n,combined,3)==[1,0,0,0]
            v=combined[70:87]
            assert list(map(F,z))==v
            total=sum(k*x for k,x in zip(n[70:87],v))
            assert total==F(y)
            result.append([key,float(total),''.join('+' if s>0 else '-' if s<0 else '0' for s in v)])
        print(h, [(b,round(y,5),z) for b,y,z in result if b in (70,87,100,125,400)])
        out[str(h)]=result
    return out
if __name__=='__main__':main(audit)
