"""Independent exact primal-dual enclosure of the least monotone change of slope."""
from check_orders import *
from fractions import Fraction as F
import sympy as sp
def fmax(r,h):
    p=sum(int(z)*int(w)for z,w in zip(r,h)if z>0)
    n=sum(-int(z)*int(w)for z,w in zip(r,h)if z<0)
    if p==n==0:return F(1)
    assert min(p,n)>0
    return F(max(p,n),min(p,n))
def evaluate(r,data,c):
    names=[f"{r['model']}:{w}:{q}:{r['kind']}"for w in [0,1]if r['w']in ('both',str(w))for q in range(9)]
    assert not r.get('error')and names==r['names']
    levels=sorted(set(v for k in names for v in data[k]))
    ix={v:i for i,v in enumerate(levels)}
    vec,scale=lattice(levels);h=np.diff(vec);assert min(h)>0
    A=[]
    for k in names:
        grid=np.zeros(len(levels),dtype=int)
        for v,b in zip(data[k],c):grid[ix[v]]+=b
        A.append(-np.cumsum(grid)[:-1])
    A=np.array(A)
    singles=[fmax(row,h)for row in A]
    # An arbitrary separation direction is valid. Never rely on the optimiser's feasibility flag.
    alpha,den=lattice(r['alpha']);raw=alpha@A
    lower=max(max(singles),fmax(raw,h))
    # Remove the exact rational residual on independent columns with the largest gaps.
    induced,unit=lattice(r['d'])
    assert len(induced)==len(h)
    order=sorted(range(len(h)),key=lambda i:-h[i])
    piv=[]
    for j in order:
        if np.linalg.matrix_rank(A[:,piv+[j]])>len(piv):piv.append(j)
        if len(piv)==len(names):break
    assert len(piv)==len(names)
    M=sp.Matrix(A[:,piv].tolist())
    err=sp.Matrix((A@induced).tolist())
    correction=M.inv()*err
    rational=[F(x)for x in induced]
    for i,t in zip(piv,correction):rational[i]-=F(int(t.p),int(t.q))
    assert min(rational)>0 and all(t==0 for t in A@np.array(rational,dtype=object))
    ratios=[u/int(v)for u,v in zip(rational,h)]
    upper=max(ratios)/min(ratios)
    assert lower<=upper
    d=10**7
    return dict(model=r['model'],kind=r['kind'],w=r['w'],max_single=float(max(singles)),
                single=[float(x)for x in singles],lower=(int(lower*d))/d,upper=(-int((-upper*d).__floor__()))/d,
                relative_width=float(upper/lower-1),extra_lower=float(lower/max(singles)),pivots=piv,
                correction=[str(x)for x in correction],units=str(unit),exact_lower=str(lower),exact_upper=str(upper))
def main():
    assert __debug__
    checkhash(HERE/'刻度变形登记.json');checkhash(HERE/'间距界封存.json')
    c=load('contrast.json');s=load('两种读数/obs.json')['scores']
    results=[evaluate(r,s,c) for r in rows('间距界/slope.jsonl')]
    assert len({(r['model'],r['kind'],r['w'])for r in results})==len(results)==24
    print('max relative width',max(r['relative_width']for r in results))
    for r in results:
        if r['w']=='both':print(r['model'],r['kind'],round(r['max_single'],5),r['lower'],r['upper'])
    save('间距全组核对.json',results)
if __name__=='__main__':main()
