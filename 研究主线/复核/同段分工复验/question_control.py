"""Offline diagnostic on existing cosine rows. No model or fitting. Indices in this file are 1-based in output."""
from fractions import Fraction as F
from pathlib import Path
from itertools import product
from hashlib import sha256
import json,sys

D=Path(__file__).resolve().parent
SRC=D/'邻句校准分数.json'
PLAN=D/'错题对照前.md'
OUT=D/'错题对照结果.json'
Y=(1,-1,1,-1)
K=range(4)
def digest(p):return sha256(p.read_bytes()).hexdigest()
def basis(r,k):
    return tuple(Y[i] if j==k else 0 for a,b in product(K,repeat=2)
                 for i,j in ([(a,b)] if r==0 else [(b,a)]))
def dot(c,s):return sum(x*y for x,y in zip(c,s,strict=True))/4
def radius(c):return F(sum(map(abs,c)),2) # 2 micro for each g, then divide by 4
def per_query(mat,q):
    assert len(mat)==16 and all(len(row)==8 and all(-1<=s<=1 for s in row) for row in mat)
    g=[sum(t*y for t,y in zip(row[q*4:q*4+4],Y,strict=True))*500000 for row in mat]
    V=[[dot(basis(r,k),g) for k in K]for r in (q,1-q)]
    for t,r in enumerate((q,1-q)):
        for k in K:
            order=[g[4*i+k if r==0 else 4*k+i] for i in K]
            # Relative readings: unchanged, N swap, P swap, both. No candidate selection by correct label.
            for i in K:
                score=(order[i]-order[i^1]-order[i^3]+order[i^2])/4
                assert score*Y[i]==V[t][k]
            assert radius(basis(r,k))==2
    options=[]
    for k,h,sign in product(K,K,(-1,1)):
        c=tuple(x-sign*y for x,y in zip(basis(q,k),basis(1-q,h),strict=True))
        assert radius(c) in (3,4)
        raw=dot(c,g)
        assert raw==V[0][k]-sign*V[1][h]
        # Achieve the worst direction by moving each cosine to its own box endpoint.
        worst=[v-2*((a>0)-(a<0))for v,a in zip(g,c,strict=True)]
        assert dot(c,worst)==raw-radius(c)
        options.append((raw-radius(c),raw,k+1,h+1,sign))
    raw=min(row[1]for row in options)
    worst,s,k,h,sign=min(options)
    assert raw==min(V[0])-max(map(abs,V[1]))
    vals=[min(V[0]),min(V[1]),raw]
    bounded=[vals[0]-2,vals[1]-2,worst]
    return dict(own=list(map(float,V[0])),other=list(map(float,V[1])),
                minima=list(map(float,vals)),box=list(map(float,bounded)),
                strict=[int(x>0)for x in vals],robust=[int(x>0)for x in bounded],
                witness=[k,h,sign,float(s),float(s-worst)])
def calc():
    assert digest(PLAN)=='abf8f089bce26acdc30b09b97c9df9f45e1286a5414dd921e8c90bb30e9c7fd0'
    assert digest(SRC)=='816c68a6ed82b1430bf81745eced56c590ee92161a0c984a237dcb6303e5d7e8'
    data=json.loads(SRC.read_bytes(),parse_float=F,parse_int=F)
    assert set(data)=={'qwen','dec','bloom','smol'}
    out={}
    for m,u in data.items():
        assert set(u)=={'0','12'}
        for l,d in u.items():
            assert set(d)=={'169','181','186','193','210'}
            for cut,mat in d.items():
                for q in (0,1):
                    rec=per_query(mat,q)
                    if int(cut)<186:
                        assert (rec['own'] if q else rec['other'])==[0]*4
                        assert len(set(rec['other'] if q else rec['own']))==1
                    if l=='0':
                        assert max(map(abs,rec['own']+rec['other']))<0.0001
                    out[f'{m}/{l}/{cut}/{q+1}']=rec
    assert len(out)==80
    return dict(plan=digest(PLAN),source=digest(SRC),program=digest(Path(__file__)),rows=out)
def show(rows):
    stats=[]
    for k,v in rows.items():
        m,l,c,q=k.split('/')
        if l!='12' or int(c)<186:continue
        s=rows[k[:-1]+str(3-int(q))]
        # Rows displayed by the clause being varied. 'wrong' uses the other prompt on this clause.
        a,b=[(v[t][0],s[t][1],v[t][2]) for t in ('strict','robust')]
        stats.append((a,b))
        print(k,'own, wrong, this prompt selectivity, bounded:',
              *(round(x,3)for x in (v['minima'][0],s['minima'][1],v['minima'][2],v['box'][2])),
              ''.join(map(str,a)),''.join(map(str,b)))
    for i in range(2):
        print('raw' if i==0 else 'bounded',len(stats),[sum(z[i][k]for z in stats)for k in range(3)],
              'own AND wrong',sum(all(z[i][:2])for z in stats))
if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in (['save'],['check'])
    result=calc()
    if sys.argv[1]=='save':
        with OUT.open('x',encoding='utf8') as f:json.dump(result,f,indent=1,allow_nan=False)
    assert json.loads(OUT.read_bytes())==result
    show(result['rows'])
