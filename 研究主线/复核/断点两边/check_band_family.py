"""Exact exclusion over rounded bandwidths by products of homogeneous polynomials.

An undecided leaf stays undecided. No floating comparisons in the exclusion.
"""
from check_joint_se import *
from collections import defaultdict
from math import gcd

HL=((64,2),(65,2))
HR=((173,2),(174,2))
def mul(a,b):
    v=[0]*(len(a)+len(b)-1)
    for i,x in enumerate(a):
        for j,y in enumerate(b):v[i+j]+=x*y
    return v
@lru_cache(None)
def basis(d):
    m=[[i**j*(d-i)**(d-j) for j in range(d+1)] for i in range(d+1)]
    assert det(m)>0
    return [adjrow(m,i) for i in range(d+1)]
def cross(a,b):
    return [x*y for x in a for y in b]
class Rect:
    def __init__(self,side,cap):
        self.side=side
        self.last=len(side.n)-1
        self.cap=cap
        self.dom=[i for i in range(cap+1) if side.n[i]]
        assert min(side.n[i] for i in self.dom)>=4
        self.scale=lcm(*(side.n[i]-1 for i in self.dom))
        self.var={i:side.s[i]*(side.n[i]-side.s[i])*(self.scale//(side.n[i]-1)) for i in self.dom}
    @lru_cache(256)
    def terms(self,x,d,only):
        a,b=x
        # Never interpolate across a knot.
        assert a[1]>0 and (a[0]//a[1]>=self.last or
            (b[1]>0 and b[0]<=b[1]*(1+a[0]//a[1])))
        dom=list(range(70,87)) if only else self.dom
        if not only:
            assert self.cap==self.last or b[0]<=self.cap*b[1]
        # For tests on the right h-polynomial, the third response moment must
        # still be formed with ALL fit bins, including t=0 through 69.
        dets=[];cols=[];third=[];totals=[]
        for i in range(d+1):
            p,q=((d-i)*s+i*t for s,t in zip(a,b))
            stop=self.last if q==0 else min(p//q,self.last)
            mom,obs=[[p*s-q*t for s,t in zip(v[stop+1],v[stop+1][1:])] for v in self.side.cums]
            G=[mom[j:j+d] for j in range(d)]
            j=0 if d==3 else 3
            v=adjrow(G,j)
            D=det(G)
            assert D>0
            dets.append(D)
            if d==3:third.append(dot(v,mom[3:6]))
            totals.append(dot(v,obs[:d]))
            cols.append([max(p-q*k,0)*weighted(v,k) for k in dom])
        def controls(x):
            return [dot(r,x) for r in basis(d)]
        D=controls(dets);Y=controls(totals);L=controls(third) if third else []
        U={k:controls(v) for k,v in zip(dom,zip(*cols),strict=True)}
        assert min(D)>0
        g=gcd(*D,*Y,*L,*(x for r in U.values() for x in r))
        div=lambda a:tuple(v//g for v in a)
        U={k:div(v) for k,v in U.items()}
        if not only:
            for j in range(d+1):
                assert sum(self.side.s[k]*U[k][j] for k in dom)==Y[j]//g
                if d==3:assert sum(k**3*self.side.n[k]*U[k][j] for k in dom)==L[j]//g
        return div(D),div(Y),div(L),U
    @lru_cache(4096)
    def maybe(self,h,b):
        H,_,L,A=self.terms(h,3,True)
        D,_,_,T=self.terms(b,4,True)
        out=[]
        for i in A:
            values=[x-y for x,y in zip(cross(A[i],D),cross(L,T[i]))]
            if min(values)<=0<=max(values):out.append(i)
        return tuple(out)
    @lru_cache(256)
    def aux(self,x,d):
        den,y,z,v=self.terms(x,d,False)
        sqs=[mul(v[i],v[i]) for i in self.dom]
        return den,y,z,v,mul(den,den),[sum(self.var[i]*s for i,s in zip(self.dom,term)) for term in zip(*sqs)]
    @lru_cache(1024)
    def bounds(self,h,b):
        H,Ay,L,A,H2,Va=self.aux(h,3)
        D,By,_,B,D2,Vb=self.aux(b,4)
        py=minmax([x-y for x,y in zip(cross(Ay,D),cross(L,By))],cross(H,D))
        # Var numerator = D^2*Var(A) + L^2*Var(B) - 2*L*D*Cov(A,B)
        mix=[[sum(A[t][i]*B[t][j]*self.var[t] for t in self.dom)
               for j in range(5)] for i in range(4)]
        mix=[mul(r,D) for r in mix]
        mix=list(zip(*(mul(r,L) for r in zip(*mix))))
        v=[a+b-2*c for a,b,c in zip(cross(Va,D2),cross(mul(L,L),Vb),sum((list(x) for x in mix),[]),strict=True)]
        pv=minmax(v,[d*self.scale for d in cross(H2,D2)])
        return py,pv
def solve():
    verify('主带宽复查前.json')
    verify('初检带宽封存.json')
    df=data()
    left,right=Side(df,False),Side(df,True)
    L=Rect(left,80);R=Rect(right,160)
    # b_R <= 70 cannot affect any of these 17 bins. Positivity holds over h.
    assert all(min(v)>0 for v in R.terms(HR,3,True)[3].values())
    assert right.n[0]>0 and len(right.n)>160
    candidates={}
    for i in range(70,R.last+1):
        x=band(i) if i<R.last else ((i,1),(i,0))
        possible=R.maybe(HR,x)
        if possible:candidates[i]=possible
    print('candidate intervals',len(candidates),min(candidates),max(candidates),flush=True)
    assert max(candidates)<R.cap
    # Exactly four supported bins on (4,5] -> same unique interpolating cubic
    # at every such b_L. This holds independently of either main bandwidth.
    assert left.n[0]==0 and min(left.n[1:])>=4 and L.last==80
    ll=[band(i) for i in range(5,80)]+[((80,1),(80,0))]
    unknown=[];excluded=Counter();depth=0
    def separate(x,e):
        nonlocal depth
        depth=max(e,depth)
        h,l,g,r=x
        active=R.maybe(g,r)
        if not active:excluded['root']+=1;return
        (a,b),(c,d)=L.bounds(h,l)
        (s,t),(u,v)=R.bounds(g,r)
        if disjoint((s-b,t-a),P):excluded['point']+=1;return
        if disjoint((u+c,v+d),V):excluded['variance']+=1;return
        if e>=20 or (inside((s-b,t-a),P) and inside((u+c,v+d),V)):
            unknown.append([x,active,interval_txt((s-b,t-a)),interval_txt((u+c,v+d))])
            assert len(unknown)<100
            return
        j=[2,1,0,3][e%4]
        for k in (0,1):separate(x[:j]+(cut(x[j],k),)+x[j+1:],e+1)
    for b in candidates:
        for a in ll:
            separate((HL,a,HR,band(b)),0)
    # Rational singleton checks against the independent one-variable implementation.
    for family,S,h in [(L,Family(left,80),left.h),(R,Family(right,130),right.h)]:
        for b in ([5,24,45,F(1137,25),80,190] if family is L else [70,F(355,4),110,F(233,2),130]):
            assert family.bounds(const(h),const(b))==S.box(const(b))
    print('exclusions',excluded,'depth',depth,'unknown',len(unknown))
    return dict(right_bins=R.last,counts=dict(excluded),depth=depth,unknown=unknown,
                candidate_bins=candidates,positive_count=sum(right.n[70:87]))
if __name__=='__main__':main(solve)
