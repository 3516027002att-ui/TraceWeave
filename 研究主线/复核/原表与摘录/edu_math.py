"""Exact arithmetic for the supplementary audits. Raw records never leave memory."""
from pathlib import Path
import sys,re,json
from fractions import Fraction as F
from math import sqrt
from itertools import combinations
sys.path.insert(0,str(Path(__file__).resolve().parent))
from edu_sources import load,write,sources,fetch,ROOT,sha

def fetch_verified(k):
    index = load('教育补件索引.json')['index'][k]
    z,meta = fetch(k,dict(sources())[k])
    assert {x:y for x,y in meta.items()if x!='host'}=={x:y for x,y in index.items()if x!='host'}
    assert all(0<f.file_size<=4*1024**2 and not f.flag_bits&1 for f in z.infolist() if not f.is_dir())
    return z

def article(k):
    name='材料/'+k+'/full.txt'
    src=(ROOT/name).read_bytes()
    assert sha(src)==load('阅读前.json')['files'][name]
    return dict(l.split('\t',1) for l in src.decode('utf-8-sig').splitlines() if '\t' in l)

def cells(a,loc):
    parts=[c.split('=',1) for c in a[loc].split(' | ')]
    return {int(re.match('[0-9]+',k)[0]):v for k,v in parts}

def norm(x):
    return str(x).replace('−','-').replace('*','').strip()

def interval(x):
    x=norm(x)
    h=F(1,2*10**len(x.partition('.')[2]))
    return F(x)-h,F(x)+h

def mean(z):
    return sum(z,F())/len(z)

def var(z):
    return (sum(v*v for v in z)-sum(z,F())**2/len(z))/(len(z)-1)

def fmt(x):
    return round(float(x),11)

def describe(z):
    return dict(n=len(z),mean=fmt(mean(z)),sd=fmt(sqrt(var(z))))

def dot(x,y):
    return sum((u*v for u,v in zip(x,y,strict=True)),F())

def trans(x):
    return list(map(list,zip(*x, strict=True)))

def mm(x,y):
    b=trans(y)
    return [[dot(r,c)for c in b] for r in x]

def inv(a):
    n=len(a)
    assert all(len(row)==n for row in a)
    rows=[[F(v)for v in r]+[F(i==j)for j in range(n)] for i,r in enumerate(a)]
    d=F(1)
    for i in range(n):
        p=next((j for j in range(i,n) if rows[j][i]),None)
        if p is None:return F(0),None
        if p!=i:
            rows[i],rows[p]=rows[p],rows[i];d=-d
        v=rows[i][i]; d*=v
        r=rows[i]=[a/v for a in rows[i]]
        for j in range(n):
            if i!=j and rows[j][i]:
                v=rows[j][i]
                rows[j]=[t-v*s for t,s in zip(rows[j],r)]
    return d,[r[n:]for r in rows]

def execute(out,run):
    assert __debug__ and sys.argv[1:] in (['--make'],['--check'],['--dry'])
    result=json.loads(json.dumps(run(),allow_nan=False))
    if sys.argv[1:]==['--make']:write(out,result)
    if sys.argv[1:]!=['--dry']:assert load(out)==result
    print(out,sys.argv[1], 'OK')
