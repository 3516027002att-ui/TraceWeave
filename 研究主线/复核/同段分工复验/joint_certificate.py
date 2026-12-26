"""Exact rational checks on deposited Qwen cosines, in micro units. No forward pass."""
from pathlib import Path
from fractions import Fraction as F
from itertools import combinations,product
import json,hashlib
D=Path(__file__).resolve().parent
def layer():
    b=(D/'邻句干扰结果.json').read_bytes()
    assert hashlib.sha256(b).hexdigest()=='87c6b83ae777c32802072f9dfb14fe94f52fdaebdd64914e5694c254e0597329'
    data=json.loads(b,parse_float=F)
    assert data['seal']==hashlib.sha256((D/'邻句干扰封存.json').read_bytes()).hexdigest()
    return data['layers']['12']
def point(r,q):
    a,b,c,d=r[4*q:4*q+4]
    return ((a-b)*10**6,(c-d)*10**6)
def sub(p,q):return (p[0]-q[0],p[1]-q[1])
def det(u,v):return u[0]*v[1]-v[0]*u[1]
def crossing(p,r,q,s):
    u,v,z=sub(r,p),sub(s,q),sub(q,p)
    if not det(u,v):return None
    a,b=det(z,v)/det(u,v),det(z,u)/det(u,v)
    if not (0<a<1 and 0<b<1):return None
    assert [(1-a)*x+a*y for x,y in zip(p,r)]==[(1-b)*x+b*y for x,y in zip(q,s)]
    # Each cosine can move by 1 micro. Edge coordinates can move by at most 4.
    ratios=[abs(det(x,y))/(4*sum(map(abs,x+y))+32)for x,y in
            [(u,z),(u,sub(s,p)),(v,sub(p,q)),(v,sub(r,q))]]
    return [1-a,1-b,min(ratios)]
def line(A,B):
    # Separating axes of convex hulls in R^2, plus coordinate axes and pair differences for degenerate cases.
    axes={(1,0),(0,1)}
    points=set(A+B)
    for u,v in combinations(points,2):
        a,b=sub(u,v)
        axes.update([(a,b),(-b,a)])
    def proj(x,d):return x[0]*d[0]+x[1]*d[1]
    for p in axes:
        for d in [p,(-p[0],-p[1])]:
            lo=max(proj(x,d) for x in B)
            hi=min(proj(x,d) for x in A)
            if lo<hi:return d,lo,hi
    return None
def audit():
    a=layer()
    pat={}
    for cut,m in a.items():
        for q in range(1+(int(cut)>=186)):
            P={(i+1,j+1):point(m[4*i+j if not q else 4*j+i],q)for i,j in product(range(4),repeat=2)}
            choices=[]
            for context in [(1,3),(2,4),(1,2,3,4)]:
                A,B=[[v for (i,j),v in P.items()if i%2==s and j in context] for s in (1,0)]
                witness=line(A,B)
                if witness is None:
                    assert any(crossing(*x,*y)for x in combinations(A,2)for y in combinations(B,2))
                choices.append(int(witness is not None))
            pat[(cut,q)]=choices
            if (cut,q)==('193',0):
                for ids in [('11','33','41','43'),('11','31','21','41')]:
                    cert=crossing(*(P[tuple(map(int,key))]for key in ids))
                    assert cert and cert[2]>1
                    print(ids,'first weights, min determinant/bound',*[float(x) for x in cert])
                g={k:sum(v)/2 for k,v in P.items()}
                assert g[3,1]>1 and g[3,3]<-1 and g[4,1]>1 and g[4,3]<-1
                print('same direction change',[(i,round(float(g[i,1]),3),round(float(g[i,3]),3))for i in range(1,5)])
                # A common additive offset cannot explain opposite ranks or robustly solve the first column.
                assert g[3,1]-g[1,1]>4 and g[3,3]-g[1,3]<-4 and g[1,1]-g[4,1]<-4
                rect=g[3,1]-g[1,1]-(g[3,3]-g[1,3])
                print('rectangle, lower bound on max additive error',float(rect),float(rect/4))
    assert list(pat.values())==[[1,1,1],[1,1,1],[1,1,1],[1,1,0],[0,1,0],[1,1,0],[1,1,0],[1,1,0]]
    print('can a single affine score separate 2D points? context {1,3}, {2,4}, all:',pat)
if __name__=='__main__':
    assert __debug__
    audit()
