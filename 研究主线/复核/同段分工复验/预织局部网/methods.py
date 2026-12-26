"""Read observations only. No graph, label, target type, quota or old score."""
from pathlib import Path
import os,sys
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
import numpy as np
import math,json,re,time,hashlib
from collections import Counter,defaultdict
import psutil
B=Path(__file__).resolve().parent
KEYS=('qwen','dec','bloom','smol')
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_bytes())
def bag(a,n):
    t=re.findall(r'\w+',a.lower())
    return Counter(zip(*(t[i:]for i in range(n))))
def sim(a,b):
    k=sum((a[w]*b[w] for w in a))
    return k/math.sqrt(sum(v*v for v in a.values())*sum(v*v for v in b.values()))
def role(a):
    s=a.lower()
    v=set(re.findall(r'practice|confidence',s))
    if len(v)!=1:return None
    asks=set(re.findall(r'report the slope for (higher|lower) caste',s))
    if len(asks)==1:
        rest=set(re.findall(r'(?:ignore|not) the slope for (higher|lower) caste',s))
        if len(rest)!=1 or asks&rest:return None
        r=asks.pop()
    elif 'subtract' in s or 'minus' in s:
        # The query asks for the signed difference low minus high.
        if not re.search('subtract the higher caste slope from the lower caste slope|lower caste slope minus the higher caste slope',s):
            return None
        r='difference'
    else:
        groups=set(re.findall(r'(higher|lower) caste',s))
        if len(groups)==2 and re.search(r'differential|comparison|than|compared|between',s):r='difference'
        elif len(groups)==1:r=groups.pop()
        else:return None
    return v.pop(),r
def text_scores(data):
    out=defaultdict(list)
    for row in data:
        lines=[row['text'][i:j]for i,j in row['spans']]
        for n in (1,2):
            a=[bag(s,n)for s in lines]
            out['word'+str(n)].append([sim(v,a[-1])for v in a[:-1]])
        names=[re.findall(r'α[0-9]+',s)for s in lines]
        out['symbol'].append([int(bool(names[-1])and k==names[-1])for k in names[:-1]])
        rr=[role(s)for s in lines]
        out['rule'].append([int(t is not None and t==rr[-1])for t in rr[:-1]])
    return dict(out)
def norm(x):
    n=np.linalg.norm(x,axis=-1,keepdims=True)
    assert np.all(n>0)
    return x/n
def att(f,l,rows,k):
    # Direct recomputation on short causal paths, in double, incl. non-slot separator tokens.
    q=f['q'+str(l)].astype('f8')
    key=f['k'+str(l)].astype('f8')
    heads,dim=q.shape[1:]
    assert heads%key.shape[1]==0
    group=heads//key.shape[1]
    result=[]
    for path,spans in zip(rows['paths'],rows['slots'],strict=True):
        sel=spans[-1]
        pos=np.arange(len(path))
        loc={idx:j for j,idx in enumerate(path)}
        mask=pos[None,:]>np.array([loc[x]for x in sel])[:,None]
        selector=np.zeros((len(path),6))
        for i,span in enumerate(spans[:-1]):
            selector[[loc[v]for v in span],i]=1
        target=q[sel].transpose(1,0,2)
        context=key[path].transpose(1,2,0)
        z=target@context[np.arange(heads)//group]/math.sqrt(dim)
        if k=='bloom':z+=2.**(-(np.arange(heads)[:,None,None]+1)/2)*pos
        z[:,mask]=-np.inf
        a=np.exp(z-z.max(axis=2,keepdims=True))
        a/=a.sum(axis=2,keepdims=True)
        assert np.allclose(a.sum(axis=-1),1,atol=1e-12) and np.all(a[:,mask]==0)
        v=a.mean(axis=(0,1))@selector
        assert np.all(v>=0) and v.sum()<=1+1e-10
        result.append(v)
    return np.stack(result)
def score(k):
    g=read(B/(k+'.guard.json'))
    assert g['status']=='ok' and g['seal']==sha(B/'seal.json')
    assert sha(Path(__file__))==read(B/'seal.json')['pins']['files']['同段分工复验/预织局部网/methods.py']
    for name,digest in g['files'].items():assert sha(B/name)==digest
    rows=read(B/(k+'.input.json'))
    acc=defaultdict(list)
    slots=rows['slots']
    sizes=np.array([[len(v)for v in r[:-1]]for r in slots])
    with np.load(B/(k+'.states.npz'),allow_pickle=False)as f:
        prev=None
        for l in (0,4,8,12):
            x=f['h'+str(l)].astype('f8')
            nx=norm(x)
            for r in slots:
                vectors=norm(np.stack([x[idx].sum(axis=0)for idx in r]))
                acc['mean'+str(l)].append((vectors[:-1]@vectors[-1]).tolist())
                acc['last'+str(l)].append([float(nx[ids[-1]]@nx[r[-1][-1]])for ids in r[:-1]])
                a=nx[r[-1]]
                acc['max'+str(l)].append([float((a@nx[idx].T).max(axis=1).mean())for idx in r[:-1]])
                if l:
                    delta=norm(np.stack([(x[idx]-prev[idx]).sum(axis=0)for idx in r]))
                    acc['change'+str(l)].append((delta[:-1]@delta[-1]).tolist())
            if l:
                full=att(f,l,rows,k)
                acc['mass'+str(l)]=full.tolist()
                acc['density'+str(l)]=(full/sizes).tolist()
            prev=x
    assert len(acc)==21 and all(np.asarray(v).shape==(56,6)and np.isfinite(v).all()for v in acc.values())
    return dict(acc)
def create():
    d=read(B/'passages.json')
    seal=read(B/'seal.json')
    assert sha(B/'passages.json')==seal['pins']['files']['同段分工复验/预织局部网/passages.json']
    out={'text':text_scores(d)}
    for k in KEYS:out[k]=score(k)
    return out
if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in (['write'],['check'])
    t=time.monotonic()
    out=B/'predictions.json'
    job=B/'predictions.lock.json'
    if sys.argv[1]=='write':
        assert not out.exists() and not job.exists()
    result=create()
    if sys.argv[1]=='write':
        with out.open('x',encoding='utf8')as f:json.dump(result,f,allow_nan=False)
        with job.open('x',encoding='utf8')as f:json.dump(dict(utc=time.strftime('%FT%TZ',time.gmtime()),seal=sha(B/'seal.json'),
            output=sha(out),duration=time.monotonic()-t,peak=psutil.Process().memory_info().peak_wset/2**20),f,indent=1)
    assert result==read(out) and read(job)['output']==sha(out)
    print(sha(out),read(job))
