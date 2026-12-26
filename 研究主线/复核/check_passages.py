"""四位置三层的代数核对。仅需 Python 标准库，运行 python -B check_passages.py。"""
from itertools import product, combinations
from fractions import Fraction as Q

N, L = 4, 3
R = range(N)
def dot(a,b):
    return sum(x*y for x,y in zip(a,b))
def vec(i):
    return [int(j==i) for j in R]
def diag(A):
    return [A[i][i] for i in R]
def forward(A,z):
    return [dot(row,z) for row in A]
def back(A,g):
    return [dot(col,g) for col in zip(*A)]
def mul(a,b):
    return [x*y for x,y in zip(a,b)]
def add(a,b):
    return [x+y for x,y in zip(a,b)]
def sub(a,b):
    return [x-y for x,y in zip(a,b)]
def chain(J,x):
    z=[x]
    for A in J:
        z.append(forward(A,z[-1]))
    return z
def pull(J,x):
    g=[x]
    for A in J[::-1]:
        g.append(back(A,g[-1]))
    return g[::-1]
def stay(J,z):
    rows=[z]
    for A in J:
        rows.append(mul(diag(A),rows[-1]))
    return rows

# f_r(x)=x_r+(w_r x)^2，雅可比和二阶导数可逐项展开。
W=[[[((l+1)*3+(r+2)*2+s*2)%7-3 if s<=r else 0 for s in R] for r in R] for l in range(L)]
def baseline(v):
    hs=[v]
    matrices=[]
    for A in W:
        a=forward(A,hs[-1])
        hs.append(add(hs[-1],mul(a,a)))
        matrices.append([add(vec(r),[2*a[r]*k for k in A[r]]) for r in R])
    return hs,matrices
def bilinear(A,x,y):
    return [2*z for z in mul(forward(A,x),forward(A,y))]
x0=[1,-2,3,1]
h,J=baseline(x0)
P={}
M={}
for i,j,t in combinations(R,3):
    z=chain(J,vec(i))
    y=chain(J,vec(j))
    g=pull(J,vec(t))
    def through(a,b):
        return sum(g[l+1][r]*J[l][r][s]*z[l][s]
                   for l in range(L) for r in range(a,b+1) for s in range(a))
    def enumeration(a,b):
        count=0
        for middle in product(R,repeat=L-1):
            path=(i,)+middle+(t,)
            if any(a<=r<=b for r in middle):
                w=1
                for l in range(L):
                    w*=J[l][path[l+1]][path[l]]
                count+=w
        return count
    v=vec(i)
    for A in J:
        v=forward(A,v)
        v[j]=0
    P[i,j,t]=through(j,j)
    assert z[-1][t]-v[t]==through(j,j)==enumeration(j,j)
    for a,b in combinations(range(i+1,t),2):
        assert through(a,b)==enumeration(a,b)
        assert through(a,b-1)+through(a+1,b)-through(a,b)-through(a+1,b-1)==sum(
            g[l+1][b]*J[l][b][a]*z[l][a] for l in range(L))
    k=[bilinear(W[l],z[l],y[l]) for l in range(L)]
    c=[[0]*N]
    for l in range(L):
        c.append(add(forward(J[l],c[-1]),k[l]))
    # 与四份实际原文逐层差比较，检查有限差版本的第一处传播。
    u=baseline(add(x0,vec(i)))[0]
    v=baseline(add(x0,vec(j)))[0]
    w=baseline(add(add(x0,vec(i)),vec(j)))[0]
    diff=[sub(sub(wl,ul),sub(vl,hl)) for wl,ul,vl,hl in zip(w,u,v,h)]
    for d in (c,diff):
        r=[sub(d[l+1],forward(J[l],d[l])) for l in range(L)]
        assert all(all(s==0 for s in row[:j]) for row in r)
        assert sum(dot(g[l+1],r[l]) for l in range(L))==d[-1][t]
        assert sum(g[l+1][j]*r[l][j] for l in range(L))==sum(
            (g[l][j]-J[l][j][j]*g[l+1][j])*d[l][j] for l in range(L))
    M[i,j,t]=sum(g[l+1][j]*k[l][j] for l in range(L))

xi,eta=[-2,3,1,-1],[1,3,-2,2]
z=chain(J,xi)
g=pull(J,eta)
b=stay(J,[1]*N)
beta=stay(J[::-1],eta)[::-1]
for j in R:
    p=m=0
    for l in range(L):
        d=g[l+1][j]-beta[l+1][j]
        p+=d*(z[l+1][j]-J[l][j][j]*z[l][j])
        m+=d*2*W[l][j][j]*b[l][j]*(dot(W[l][j],z[l])-W[l][j][j]*xi[j]*b[l][j])
    assert p==sum(xi[i]*eta[t]*v for (i,r,t),v in P.items() if r==j)
    assert m==sum(xi[i]*eta[t]*v for (i,r,t),v in M.items() if r==j)
assert any(P.values()) and any(M.values())
print('逐路径、同位、跨段与二阶项',P,M)

# 两个切口的候选权、合法有限改写与梯度
def norm(p):
    return [v/sum(p) for v in p]
p=[Q(1,3),Q(1,2),Q(1,6)]
w=[2,1,3]
s=[-1,1,4]
r=[[Q(1,4),Q(1,3),Q(2,5)],[Q(1,3),Q(3,5),Q(1,2)],[Q(1,3),Q(1,4),Q(3,4)]]
H=[[1,-2,3],[3,0,-3],[0,-1,2]]
def posterior(v,r):
    for a in r:
        v=norm(mul(v,a))
    return v
d=sub(posterior(p,r),posterior(p,r[:-1]))
old=dot(s,d)
for k in (0,1,2):
    pk=posterior(p,r[:k])
    t=sub(posterior(pk,r[k:]),posterior(pk,r[k:-1]))
    assert t==d
    sk=[v+sum(a[m] for a in H[:k]) for m,v in enumerate(s)]
    assert dot(sk,t)-old==sum(dot(a,d) for a in H[:k])
    assert posterior(norm(mul(pk,w)),r[k:])==posterior(norm(mul(p,w)),r)
print('切口移动',old,d)
