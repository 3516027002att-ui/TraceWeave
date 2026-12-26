"""Compare all pairs of query passages in the same context. This stage accepts no labels."""
import os,sys,json,math,re,hashlib,time
from pathlib import Path
from collections import Counter
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','RAYON_NUM_THREADS'):os.environ[name]='1'
B=Path(__file__).resolve().parent
K=('qwen','dec','bloom','smol')
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def get(n):return json.loads((B/n).read_bytes())
def put(n,v):
    with (B/n).open('x',encoding='utf8',newline='\n')as f:json.dump(v,f,ensure_ascii=False,indent=1,allow_nan=False)
def pins():
    return {n:sha(B/n)for n in ['transfer.py','transfer.md','passages.json','seal.json',*[k+'.guard.json'for k in K]]}
def indices():
    x=get('passages.json');prefixes={};queries=[]
    assert sha(B/'passages.json')==get('seal.json')['pins']['files']['同段分工复验/预织局部网/passages.json']
    for i,r in enumerate(x):
        a,b=r['spans'][-1]
        p=r['text'][:a]
        prefixes.setdefault(p,[]).append(i)
        queries.append(r['text'][a:b])
    groups=list(prefixes.values())
    assert len(groups)==2 and all(len(g)==28 for g in groups)
    assert [queries[i] for i in groups[0]]==[queries[i]for i in groups[1]]
    return groups,queries
def lexical(words):
    out={}
    for k in (1,2):
        bags=[Counter(zip(*(v[i:]for i in range(k)))) for v in words]
        def sim(a,b):
            norm=math.sqrt(sum(x*x for x in a.values())*sum(x*x for x in b.values()))
            return sum(a[u]*b[u]for u in a)/norm
        out['word'+str(k)]=[[sim(x,y)for y in bags]for x in bags]
    out['count']=[[-abs(len(x)-len(y))for y in words]for x in words]
    for tag,j in [('head',0),('tail',-1)]:out[tag]=[[int(x[j]==y[j])for y in words]for x in words]
    return out
def num(k,groups):
    import numpy as np
    guard=get(k+'.guard.json')
    assert guard['status']=='ok' and guard['seal']==sha(B/'seal.json')
    for nm,h in guard['files'].items():assert sha(B/nm)==h
    meta=get(k+'.input.json')
    out=[]
    # Each passage must actually use only its own visible suffix, after the shared prefix.
    for g in groups:
        q=[meta['slots'][i][-1] for i in g]
        assert all(meta['paths'][i][-len(s):]==s for i,s in zip(g,q,strict=True))
        assert len({tuple(meta['paths'][i][:-len(s)])for i,s in zip(g,q,strict=True)})==1
        assert len(set(a[-1]for a in q))==28
        raw=[[meta['ids'][i][-len(a):][j] for j in range(len(a))]for i,a in zip(g,q,strict=True)]
        out.append({name:v for name,v in lexical(raw).items()if name in ('count','head','tail')})
    worst=0.
    with np.load(B/(k+'.states.npz'),allow_pickle=False)as f:
        for layer in (0,4,8,12):
            h=f['h'+str(layer)]
            for group,v in zip(groups,out,strict=True):
                q=[meta['slots'][i][-1]for i in group]
                for how in ('mean','last'):
                    x=np.stack([h[a].mean(axis=0,dtype='f8') if how=='mean'else h[a[-1]].astype('f8')for a in q])
                    n=np.linalg.norm(x,axis=1,keepdims=True)
                    assert np.isfinite(n).all()and n.min()>0
                    z=x/n
                    sim=z@z.T
                    assert np.max(abs(np.diag(sim)-1))<1e-12
                    for i in range(len(q)):
                        check=1-.5*np.sum((z-z[i])**2,axis=1)
                        worst=max(worst,float(np.max(np.abs(check-sim[i]))))
                    v[how+str(layer)]=sim.tolist()
            del h
    assert worst<1e-12
    return out,worst
def predict():
    import psutil
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    groups,queries=indices()
    words=[re.findall(r'\w+',s.lower())for s in queries]
    raw={'text':[lexical([words[j]for j in g]) for g in groups]}
    errors={}
    for k in K:
        if psutil.virtual_memory().available/2**20<340:raise SystemExit('low memory')
        raw[k],errors[k]=num(k,groups)
        assert psutil.Process().memory_info().peak_wset/2**20<160
    return dict(groups=groups,data=raw,error=errors)
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]in (['seal'],['write'],['check'])
    plan='transfer.plan.json'
    dest='transfer.pairs.json'
    lock='transfer.lock.json'
    if sys.argv[1]=='seal':
        assert not (B/dest).exists()and not (B/lock).exists()
        put(plan,dict(utc=time.strftime('%FT%TZ',time.gmtime()),files=pins(),score=sha(B/'transfer_score.py')))
    assert get(plan)['files']==pins()
    if sys.argv[1]!='seal':
        a=predict()
        if sys.argv[1]=='write':
            put(dest,a)
            put(lock,dict(plan=sha(B/plan),pairs=sha(B/dest),utc=time.strftime('%FT%TZ',time.gmtime())))
        assert a==get(dest) and get(lock)['plan']==sha(B/plan) and get(lock)['pairs']==sha(B/dest)
        print('pairwise scores',sha(B/dest),a['error'])
    else:print('plan',sha(B/plan))
