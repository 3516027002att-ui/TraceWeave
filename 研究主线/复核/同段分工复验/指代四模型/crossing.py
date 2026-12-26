"""Check a shared four-row obstruction without using the fitted weights or score table."""
from pathlib import Path
from fractions import Fraction as F
from itertools import product
import json,sys
B=Path(__file__).resolve().parent
def det(x,y):return x[0]*y[1]-x[1]*y[0]
def minus(x,y):return tuple(i-j for i,j in zip(x,y,strict=True))
def check(k):
    q=json.loads((B/'cases.json').read_bytes())
    m=json.loads((B/(k+'.json')).read_bytes(),parse_float=F)['layers']['12']
    g={row['key']:tuple((y[i]-y[i+1])*10**6 for i in (0,2))for row,y in zip(q['metadata'],m,strict=True)}
    a,b,c,d=[g['O'+s]for s in ['010','111','011','110']]
    left,right,base=minus(b,a),minus(d,c),minus(c,a)
    def meet(a,b,c,d):
        v,u,z=minus(b,a),minus(d,c),minus(c,a)
        h=det(v,u)
        if not h:return None
        t,s=det(z,u)/h,det(z,v)/h
        if min(t,s,1-t,1-s)<=0:return None
        assert all(a[j]+t*v[j]==c[j]+s*u[j]for j in range(2))
        return t,s
    t,s=meet(a,b,c,d)
    def vertices(x):
        return [(x[0]+i,x[1]+j)for i,j in product([-2,2],repeat=2)]
    # Four triangle orientations are multi-affine. Strict fixed signs at all vertices
    # guarantee crossing throughout the independent coordinate boxes.
    def signs(p,q,r):
        return [det(minus(y,x),minus(z,x))for x,y,z in product(vertices(p),vertices(q),vertices(r))]
    robust=True
    for p,q,r,h in [(a,b,c,d),(c,d,a,b)]:
        ss=signs(p,q,r); tt=signs(p,q,h)
        robust&=bool((min(ss)>0 and max(tt)<0) or (max(ss)<0 and min(tt)>0))
    alt=None
    if k=='smol':
        margins=[]
        for name,(x,y)in g.items():
            if name[0]!='O':continue
            sign=1 if name[1]==name[3]else -1
            u,v=x-2*sign,y+2*sign
            margins.append(sign*((-u+2*v)/3+F('576.7')))
        alt=min(margins)
        assert alt>0
    print(k,float(t),float(s),'robust from these 4',robust,'smol perturbed min',None if alt is None else float(alt))
    return dict(rows=['O010','O111','O011','O110'],frac=[str(t),str(s)],box_robust=robust,perturbed_min=str(alt)if alt else None)
if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in (['save'],['check'])
    out={k:check(k)for k in ['qwen','dec','bloom','smol']}
    p=B/'crossing.json'
    if sys.argv[1]=='save':
        with p.open('x')as f:json.dump(out,f,indent=1)
    assert json.loads(p.read_bytes())==out
