"""Two fixed question contrasts at cut 193, first clause only. No fitting elsewhere."""
from fractions import Fraction as F
from itertools import combinations,product
from pathlib import Path
from hashlib import sha256
import json

D=Path(__file__).resolve().parent
def margin(p):
    axes={(F(1),F(0)),(F(0),F(1))}
    for s in (0,1):
        for a,b in combinations([v for k,v in p.items()if k[0]%2==s],2):
            x,y=a[1]-b[1],b[0]-a[0]
            n=abs(x)+abs(y)
            if n:axes.add((x/n,y/n))
    def project(w):
        a,b=w
        scores={k:a*x+b*y for k,(x,y)in p.items()}
        return min(v for k,v in scores.items()if k[0]%2==1)-max(v for k,v in scores.items()if k[0]%2==0)
    return max((project(w),w)for x,y in axes for w in [(x,y),(-x,-y)])
def run():
    src=(D/'邻句校准分数.json').read_bytes()
    assert sha256(src).hexdigest()=='816c68a6ed82b1430bf81745eced56c590ee92161a0c984a237dcb6303e5d7e8'
    data=json.loads(src,parse_float=F,parse_int=F)
    for m,u in data.items():
        for l in ['0','12']:
            mat=u[l]['193']
            points={(i+1,j+1):tuple((mat[4*i+j][h]-mat[4*i+j][h+1])*10**6 for h in (0,2))
                    for i,j in product(range(4),repeat=2)}
            cases=['1','2','3','4','13','24','1234']
            values=[]
            for group in cases:
                p={k:x for k,x in points.items() if str(k[1])in group}
                gap,w=margin(p)
                assert sum(map(abs,w))==1
                A=[v for k,v in p.items()if k[0]%2==1]
                B=[v for k,v in p.items()if k[0]%2==0]
                assert min((a[0]-b[0])*w[0]+(a[1]-b[1])*w[1] for a,b in product(A,B))==gap
                values.append(gap)
            if l=='0': assert not any(values)
            else:
                assert values[-1]<=min(values[:-1])
                print(m,'193 q1', {k:round(float(z),5)for k,z in zip(cases,values,strict=True)})
if __name__=='__main__':
    assert __debug__
    run()
