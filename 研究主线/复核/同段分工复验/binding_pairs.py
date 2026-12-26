"""Post hoc negative control. Query x location product assignment from the signed 4-variant contrasts."""
from pathlib import Path
from fractions import Fraction as F
from itertools import product
from hashlib import sha256
import json,sys

D=Path(__file__).resolve().parent
OUT=D/'两问配对结果.json'
SIG=(1,-1,1,-1)
K=range(4)
def digest(p):return sha256(p.read_bytes()).hexdigest()

def edges(u,v,sign):
    # u = own contrast, v = that prompt at the other site. Micro-units.
    # Each contrast is 4 independent +/- .5 shifts, one term in common.
    for z in (-F(1,2),F(1,2)):
        yield u+z-F(3,2),abs(v+sign*z)+F(3,2)

def compare(mat,i,j):
    def vote(q,r):
        z=F(0)
        for t in K:
            row=mat[4*t+j if r==0 else 4*i+t]
            z+=SIG[t]*sum(SIG[h]*row[4*q+h]for h in K)
        return z*125000
    a,b,c,d=[vote(q,r) for q,r in product(range(2),repeat=2)]
    assert min(a,d)>0
    nominal=a*d-abs(b*c)
    # Keep the interval test in the original numerator units.
    assert (nominal>0)==(a*d>abs(b)*abs(c))
    lower=max(0,a-2)*max(0,d-2)-(abs(b)+2)*(abs(c)+2)
    upper=(a+2)*(d+2)-max(0,abs(b)-2)*max(0,abs(c)-2)
    same=SIG[i]*SIG[j]
    if min(a,d)>2:
        exact=min(x*z-y*w for (x,y),(z,w)in product(edges(a,b,same),edges(d,c,same)))
        assert lower<=exact<=nominal<=upper
        # Different method: enumerate all 2^7 offsets per question. Dominated points cannot win.
        def offsets(u,v):
            points=set()
            for s in product([-1,1],repeat=7):
                points.add((u+F(sum(s[:4]),2),abs(v+F(sum(s[4:])+same*s[0],2))))
            return {(x,y)for x,y in points if not any(xx<=x and yy>=y and (xx,yy)!=(x,y) for xx,yy in points)}
        assert exact==min(x*z-y*w for (x,y),(z,w) in product(offsets(a,b),offsets(d,c)))
        robust=exact>0
    else:
        # The box permits a diagonal zero. Strict assignment cannot be guaranteed.
        exact=None
        robust=False
    return dict(ij=[i+1,j+1],values=list(map(float,[a,b,c,d])),nominal=float(nominal),naive=float(lower),
                robust=robust,upper=float(upper),exact_min=None if exact is None else float(exact))

def run():
    src=D/'邻句校准分数.json'
    aux=D/'错题对照结果.json'
    assert digest(src)=='816c68a6ed82b1430bf81745eced56c590ee92161a0c984a237dcb6303e5d7e8'
    assert digest(aux)=='8d829bd7808312537279e79bacad2afe5ac4f37e55ea7ae613b34984f061df9a'
    control=json.loads(aux.read_bytes())['rows']
    data=json.loads(src.read_bytes(),parse_float=F,parse_int=F)
    results={}
    for m,cuts in data.items():
        for cut in ('186','193','210'):
            p=m+'/12/'+cut
            A,B=[control[p+'/'+q]for q in ('1','2')]
            rows=[compare(cuts['12'][cut],i,j)for i,j in product(K,repeat=2)]
            for z in rows:
                i,j=[t-1 for t in z['ij']]
                assert z['values']==[A['own'][j],A['other'][i],B['other'][j],B['own'][i]]
                if z['nominal']<0:assert z['upper']<0
            results[p]=rows
            print(p,'pass/box/bounded loss',sum(z['nominal']>0 for z in rows),sum(z['robust']for z in rows),
                  [z['ij'] for z in rows if z['upper']<0], 'min',min(rows,key=lambda x:x['nominal']))
    return dict(source=digest(src),control=digest(aux),program=digest(Path(__file__)),rows=results)

if __name__=='__main__':
    assert __debug__ and sys.argv[1:]in (['save'],['check'])
    result=run()
    if sys.argv[1]=='save':
        with OUT.open('x',encoding='utf8')as f:json.dump(result,f,indent=1,allow_nan=False)
    assert result==json.loads(OUT.read_bytes())
