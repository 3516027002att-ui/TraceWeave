"""Post-hoc diagnostics of the two fixed cosine contrasts. No inference or training."""
from pathlib import Path
from fractions import Fraction as F
from itertools import product,combinations
from hashlib import sha256
import json,sys
B=Path(__file__).resolve().parent
read=lambda p:json.loads((B/p).read_bytes(),parse_float=F)
R=B/'affine.json'
def sub(a,b):return (a[0]-b[0],a[1]-b[1])
def det(a,b):return a[0]*b[1]-a[1]*b[0]
def dot(a,b):return a[0]*b[0]+a[1]*b[1]
def rows(k,level):
    xs=read('cases.json')['metadata']
    ys=read(k+'.json')['layers'][level]
    return {x['key']:((x['literature'],x['use']),((y[0]-y[1])*10**6,(y[2]-y[3])*10**6))for x,y in zip(xs,ys,strict=True)if x['key'][0]in 'OE'}
def signed(raw,w,q,t):
    return {name:(1-2*labels[q])*(dot(point,w)-t)for name,(labels,point)in raw.items()}
def bounds(a,b):
    gaps=sorted(set([*a,*b]))
    return [gaps[0]-1,*[(x+y)/2 for x,y in zip(gaps,gaps[1:])],gaps[-1]+1]
def separate(raw,r):
    groups=[]
    for q in range(2):
        a=[v[q]-r for y,v in raw.values()if y[q]==0]
        b=[v[q]+r for y,v in raw.values()if y[q]==1]
        w=(1,0)if q==0 else (0,1)
        groups.append([{n for n,m in signed(raw,w,q,t).items()if m>r}for t in bounds(a,b)])
    best=max(len(u&v)for u,v in product(*groups))
    # Independent test over all row subsets, not threshold candidates.
    def valid(ns):
        for j in (0,1):
            hi=[raw[n][1][j]-r for n in ns if not raw[n][0][j]]
            lo=[raw[n][1][j]+r for n in ns if raw[n][0][j]]
            if lo and hi and min(hi)<=max(lo):return False
        return True
    assert best==next(size for size in range(len(raw),-1,-1)if any(valid(ns)for ns in combinations(raw,size)))
    return best
def matching(raw):
    z=[(1-2*y[0])*(x[0]-x[1]) for y,x in raw.values()if y[0]!=y[1]]
    a,b=([s for s,(y,x) in zip(z,[p for p in raw.values() if p[0][0]!=p[0][1]],strict=True)if y[0]==i] for i in (0,1))
    return [sum(w>0 for w in z),sum(w>4 for w in z),min(a)+min(b)]
def witness(d):
    # A convex combination of A-B vectors that equals zero proves a hull intersection.
    def find():
        for pair,p in d.items():
            if p==(0,0):return {pair:F(1)}
        for i,j in combinations(d,2):
            a,b=d[i],d[j]
            if det(a,b)==0 and dot(a,b)<0:
                h=0 if a[0]else 1
                t=b[h]/(b[h]-a[h])
                return {i:t,j:1-t}
        for i,j,k in combinations(d,3):
            a,b,c=d[i],d[j],d[k]
            z=(det(b,c),det(c,a),det(a,b))
            if sum(z) and all(u/sum(z)>=0 for u in z):
                return {p:u/sum(z)for p,u in zip((i,j,k),z)}
    h=find()
    assert h and sum(h.values())==1 and min(h.values())>=0
    assert all(sum(w*d[p][q]for p,w in h.items())==0 for q in [0,1])
    return [[*p,str(w)] for p,w in h.items()]
def best(raw,q,target):
    aa,bb=({name:p for name,(ys,p) in raw.items() if ys[q]==v}for v in [0,1])
    d={(i,j):sub(a,b)for i,a in aa.items()for j,b in bb.items()}
    # As w slides on a side of the diamond, the extrema only change at within-class ties.
    ww=set()
    for a,b in product((-1,1),repeat=2):
        ww.update([(F(a),F(0)),(F(0),F(b))])
        for cl in [aa,bb]:
            for u,v in combinations(cl.values(),2):
                x,y=sub(u,v)
                if b*y!=a*x:
                    t=b*y/(b*y-a*x)
                    if 0<=t<=1:ww.add((t*a,(1-t)*b))
    def gap(w):return min(dot(w,x)for x in d.values())
    opt=max(map(gap,ww))
    w=min(w for w in ww if gap(w)==opt)
    low=min(dot(w,x)for x in aa.values())
    high=max(dot(w,x)for x in bb.values())
    t=(low+high)/2
    assert sum(map(abs,w))==1 and low-high==opt and min(signed(raw,w,q,t).values())==opt/2
    rec=dict(gap=opt,w=list(map(str,w)),threshold=str(t))
    if opt<=0:rec['intersection']=witness(d)
    else:
        z=signed(target,w,q,t)
        rec['transfer']=[sum(m>0 for m in z.values()),sum(m>2 for m in z.values())]
        rec['transfer_miss']=[n for n,m in z.items()if m<=0]
    return rec
def calculate():
    for name,h in read('diagnose.lock.json')['pins'].items():assert sha256((B/name).read_bytes()).hexdigest()==h
    out={}
    for k,level in product(('qwen','dec','bloom','smol'),('0','12')):
        z=rows(k,level)
        for src,tar in [('O','E'),('E','O')]:
            s,t=({n:v for n,v in z.items()if n[0]==a}for a in [src,tar])
            rec=dict(threshold=[separate(s,r)for r in [0,2]],match=matching(s),affine=[best(s,q,t) for q in [0,1]])
            label=f'{k}/{level}/{src}'
            out[label]=rec
            print(label,rec['threshold'],[round(float(a),3)for a in rec['match']],
              [(round(float(x['gap']),5),x.get('transfer'))for x in rec['affine']])
    return out
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]in (['save'],['check'])
    z=(json.dumps(calculate(),default=float,indent=1,allow_nan=False)+'\n').encode()
    if sys.argv[1]=='save':
        with R.open('xb')as f:f.write(z)
    assert R.read_bytes()==z
