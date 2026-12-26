"""Verify or refute the zero-coefficient examples when the reported SE is also required.

Exact determinant rows with triangular weights. No calls to external RD packages.
"""
from check_dual import *
from math import lcm,sqrt
from itertools import product

# Quartic coefficients of homogeneous polynomials on a segment.
# At (4-i,i) the evaluation matrix has entries (4-i)^(4-j) i^j.
D4=[[i**j*(4-i)**(4-j) for j in range(5)] for i in range(5)]
INV=[adjrow(D4,j) for j in range(5)]
assert det(D4)>0
def convolution(a,b):
    out=[0]*9
    for i,v in enumerate(a):
        for j,u in enumerate(b):out[i+j]+=v*u
    return out
def minmax(a,b):
    assert all(t>0 for t in b)
    values=[F(m,n) for m,n in zip(a,b,strict=True)]
    return min(values),max(values)
def interval_txt(a):
    return [str(t) for t in a]
def cut(x,i):
    # Homogeneous endpoints, also valid on the segment [80,+infinity].
    a,b=x
    mid=tuple(u+v for u,v in zip(a,b))
    return (tuple(u*2 for u in a),mid) if i==0 else (mid,tuple(2*v for v in b))
def band(j):
    return ((j,1),(j+1,1))
def const(b):
    b=F(b);a=(b.numerator,b.denominator)
    return a,a
class Family:
    def __init__(self,side,last):
        self.side=side
        self.last=last
        self.dom=[i for i in range(last+1) if side.n[i]]
        assert min(side.n[i] for i in self.dom)>=4
        self.scale=lcm(*(side.n[i]-1 for i in self.dom))
        self.var={i:side.s[i]*(side.n[i]-side.s[i])*(self.scale//(side.n[i]-1)) for i in self.dom}
        self.common=lcm(side.L.denominator,*(side.ordinary(k).denominator for k in self.dom))
        self.ord={i:int(side.ordinary(i)*self.common) for i in self.dom}
        self.L=int(side.L*self.common)
    @lru_cache(None)
    def box(self,x):
        # Give each sample numerator and common denominator all four degrees.
        a,b=x
        ys=[];Ds=[];cs=[]
        for i in range(5):
            p,q=tuple((4-i)*u+i*v for u,v in zip(a,b))
            assert q>0 or self.last==len(self.side.n)-1
            stop=self.last if q==0 else min(p//q,self.last)
            mom=self.side.cums[0][stop+1]
            G=[[p*mom[z+j]-q*mom[z+j+1] for j in range(4)] for z in range(4)]
            c=adjrow(G,3)
            d=dot(c,[row[3] for row in G])
            assert d==det(G)>0
            v=[self.ord[k]*d-self.L*max(p-q*k,0)*weighted(c,k) for k in self.dom]
            Ds.append(self.common*d)
            ys.append(dot(v,[self.side.s[k] for k in self.dom]))
            cs.append(v)
        D=[dot(v,Ds) for v in INV]
        Y=[dot(v,ys) for v in INV]
        N=[0]*9
        for k,samples in zip(self.dom,zip(*cs),strict=True):
            co=[dot(v,samples) for v in INV]
            ns=convolution(co,co)
            N=[n+self.var[k]*v for n,v in zip(N,ns)]
        return minmax(Y,D),minmax(N,[u*self.scale for u in convolution(D,D)])
def estimate(L,R,l,r):
    (a,b),(c,d)=L.box(l)
    (s,t),(u,v)=R.box(r)
    return (s-b,t-a),(u+c,v+d)
P=(F(-1775,100000),F(-1765,100000))
V=(F(885,100000)**2,F(895,100000)**2)
def disjoint(x,y):return x[1]<y[0] or y[1]<x[0]
def inside(x,y):return y[0]<x[0]<=x[1]<y[1]
def audit():
    for tag in ('方差来源封存','方差复算前','方差复算封存','方差外查前','方差外查封存','同根封存'):
        verify(tag+'.json')
    assert digest(HERE/'软件/rdrobust.py')==digest(HERE/'方差来源/rdrobust.py.txt')
    f=(HERE/'方差来源/funs.py.txt').read_text('utf8')
    for term in ('rpos = dups[pos] - dupsid[pos]', 'lpos = dupsid[pos] - 1','sf = (Ji / (Ji + 1)) ** 0.5',
                 'M  = crossprod(res*RX,res*RX)'):assert term in f
    df=data();assert set(df.recidivism)=={0,1}
    left,right=Side(df,False),Side(df,True)
    L=Family(left,80);R=Family(right,130)
    # For b_L in (4,5], the four supported levels interpolate a cubic exactly.
    assert left.n[0]==0 and all(n>3 for n in left.n[1:])
    assert left.value(5)==left.value(F(9,2))
    assert all(left.coeff(F(9,2),i)==left.coeff(5,i) for i in L.dom)
    # Grid is only a proposal. The existence witness uses rational inputs.
    verify('首次方差封存.json')
    verify('外查订正前.json')
    verify('外查订正封存.json')
    wrong=read('方差外查/extra.json')
    p=(HERE/'方差外查/extra.py').read_text('utf8')
    assert p.count('(np.abs(x) <= 110.0)')==1
    assert p.replace('(np.abs(x) <= 110.0)','(np.abs(x) <= 270.0)')==(HERE/'外查订正/fixed.py').read_text('utf8')
    oldr,oldl,*_=wrong['best']
    wrong_box=estimate(L,R,const(str(oldl)),const(str(oldr)))
    assert disjoint(wrong_box[0],P)
    extra=read('外查订正/extra.json')
    assert extra['grid']==3481*3201
    r,l,y,s,slack=extra['best']
    assert (r,l)==(116.5,45.04)
    rb=const(str(r));lb=const(str(l))
    A,B=estimate(L,R,lb,rb)
    assert A[0]==A[1]==right.value(F(str(r)))-left.value(F(str(l)))
    assert B[0]==B[1]
    assert inside(A,P) and inside(B,V)
    assert abs(float(A[0])-y)<1e-10 and abs(sqrt(float(B[0]))-s)<1e-10
    exact=F(-177,10000)
    # A common point estimate, and the corresponding SE rounding guaranteed throughout.
    cross=min((a for a in extra['cross'] if a is not None),key=lambda a:abs(a[3]-.0089))
    r,l=cross[:2]
    assert 110<=r<=130
    leftbox=(int(l*1000),int(l*1000)+1)
    l0,l1=(F(x,1000) for x in leftbox)
    assert int(l0)==int(l1)
    ends=[right.value(F(str(r)))-left.value(t) for t in (l0,l1)]
    assert min(ends)<exact<max(ends)
    _,variance=estimate(L,R,((leftbox[0],1000),(leftbox[1],1000)),const(str(r)))
    assert inside(variance,V)
    roots=read('同根/exclusion.json')['leaves']
    runs=read('方差复算/nn.json')['roots']
    assert len(roots)==len(runs)==34
    # All possible zeroes lie in [70,110]. Check a superset, allowing every b in that interval.
    for (j,e,k,ts),v in zip(roots,runs,strict=True):
        t=ts[0]
        assert t==v['t'] and 70<=j<110
        l=F(j)+F(k,2**e);h=F(j)+F(k+1,2**e)
        assert right.coeff(l,t)*right.coeff(h,t)<0 and float(l)<v['b']<float(h)
        b=F(str(v['b']))
        assert abs(right.coeff(b,t))<1.e-11
        u,z=R.box(const(b))
        assert abs(float(u[0])-v['value'])<1.e-9 and abs(float(z[0])-v['var'])<1.e-10
    count=Counter();unresolved=[];depth=[]
    def compare(lb,rb,e):
        y,v=estimate(L,R,lb,rb)
        if disjoint(y,P):count['point']+=1;depth.append(e);return
        if disjoint(v,V):count['variance']+=1;depth.append(e);return
        if e>=12:
            unresolved.append([lb,rb,interval_txt(y),interval_txt(v)])
            assert len(unresolved)<=32
            return
        if e%2:
            for i in range(2):compare(lb,cut(rb,i),e+1)
        else:
            for i in range(2):compare(cut(lb,i),rb,e+1)
    leftparts=[band(j) for j in range(5,80)]+[((80,1),(80,0))]
    for l in leftparts:
        for r in range(70,110):
            compare(l,band(r),0)
    print('closed-grid exclusion',count,max(depth),'open',len(unresolved))
    print('witness',float(A[0]),sqrt(float(B[0])),cross[:2],list(map(lambda t:sqrt(float(t)),variance)))
    return dict(left_intervals=len(leftparts),right_intervals=40,nonempty=dict(effect=str(A[0]),variance=str(B[0])),
                exact=dict(right=str(cross[0]),left=interval_txt([l0,l1]),ends=interval_txt(ends),variance=interval_txt(variance)),
                first_mismatch=str(wrong_box[0][0]),right_roots=len(runs),excluded=count,depth=max(depth),unknown=unresolved)
if __name__=='__main__':main(audit)
