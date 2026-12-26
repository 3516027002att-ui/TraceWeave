"""Independently derive whole-group bounds and paired best-control intervals."""
from pathlib import Path
from collections import defaultdict,Counter
import sys,json,hashlib
import numpy as np
E=Path(__file__).resolve().parent
X=E.parent
def read(f):return json.loads(f.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def clean(a):return json.loads(json.dumps(a,allow_nan=False))
def paperwise(info):
    idx=sorted(set(k for k,_,_ in info))
    assert idx==list(range(len(idx)))
    nd=len(idx);base=np.zeros((nd,5));n=np.zeros(nd,dtype=int)
    methods=('actual','top_shared','top_free','allowed_free','all_free')
    scores=np.zeros((nd,5));blocks=[[]for _ in methods];correct=np.zeros(5,dtype=int)
    for paper,key,items in info:
        n[paper]+=1
        sums=np.zeros(5,dtype=int)
        per=defaultdict(Counter)
        for cluster,target,choices,baseline,actual in items:
            assert len(choices)==len({a[0]for a in choices})
            matches=[(code,y) for code,y,allowed,top in choices if top]
            assert all(not top or allowed for _,_,allowed,top in choices)
            assert not actual[0] or tuple(actual) in matches
            if tuple(target) in matches:per[cluster][tuple(target)]+=1
            sums[0]+=actual==target
            for j in range(3):
                sums[4-j]+=any(u[:2]==target and (not j or u[1+j]) for u in choices)
        sums[1]=sum(max(v.values())for v in per.values())
        assert np.all(np.diff(sums)>=0)
        correct+=sums
        base[paper]+=[all(q[3][j]==q[1]for q in items) for j in range(5)]
        for j,v in enumerate(sums):
            if v==len(items):
                scores[paper,j]+=1
                blocks[j].append(key)
    rates=scores/n[:,None];controls=base/n[:,None];best=controls.mean(0).max()
    rng=np.random.default_rng(241224)
    picks=rng.integers(nd,size=(20000,nd))
    deltas=rates[:,None,:]-controls[:,:,None]
    diff=np.empty((20000,5))
    for i in range(0,len(diff),256):
        sl=slice(i,i+256)
        diff[sl]=deltas[picks[sl]].mean(axis=1).min(axis=1)
    assert np.all(np.diff(diff,axis=1)>=-1e-12)
    return {k:dict(n=int(correct[j]),groups=sorted(blocks[j]),rates=rates[:,j].tolist(),best=best,
                   interval=np.quantile(diff[:,j],[.025,.975]).tolist()) for j,k in enumerate(methods)}
def inspect():
    import limit_job
    f=E/'limit_data.json';src=read(f)
    assert src==limit_job.data()
    a=E/'limit1';b=a/'output'
    d=read(a/'run.json');r=read(b/'receipt.json')
    assert (d['provider'],d['endpoint'],d['model'])==('opencode-free','https://opencode.ai/inference/go/v1','deepseek-v4.1-flash')
    assert d['outputs']['cue.py']==sha(a/'cue.py')==r['source'] and r['run']==sha(a/'run.json')
    assert r['inputs']==d['inputs']=={'data.json':sha(f)}
    assert r['output']==sha(b/'cues.json')and r['exit']==0 and r['unchanged']and not r['extra']
    other=read(b/'cues.json');assert len(other)==len(src)==8
    refs={}
    for i,batch in enumerate(src):
        stage='extra' if i>=4 else 'main'
        p=X/('extra'if i>=4 else '.')/'joint'
        m=('qwen','dec','bloom','smol')[i%4]
        data=paperwise(batch);comp=other[i]
        assert set(data)==set(comp)
        prior=read(p/'reach.json')['by'][m]['projections']['joint']['totals']
        groups={'actual':'observed','top_shared':'top_pack','top_free':'top','allowed_free':'eligible','all_free':'free'}
        for k,u in data.items():
            y=comp[k]
            assert u['n']==y['n']==prior[groups[k]]
            assert u['groups']==y['groups'] and len(u['groups'])==prior['groups_'+groups[k]]
            for t in ('best','rates','interval'):
                np.testing.assert_allclose(u[t],y[t],rtol=0,atol=1e-12)
        reported=read(p/(m+'_b.json'))['reports']['primary']
        np.testing.assert_allclose(data['actual']['interval'],reported['link12']['ci'],rtol=0,atol=1e-12)
        refs[stage,m]=dict(methods=data,prior=sha(p/'reach.json'),score=sha(p/(m+'_b.json')))
        if m=='qwen':
            for k,u in data.items():print(stage,k,u['n'],len(u['groups']),round(np.mean(u['rates']),5),u['interval'])
    return clean(dict(pins={q.name:sha(q)for q in [f,Path(__file__),E/'limit_job.py',b/'receipt.json']},
                     waves={n:{m:refs[n,m] for m in ('qwen','dec','bloom','smol')} for n in ('main','extra')}))
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]in (['write'],['check'])
    x=inspect()
    dst=E/'limits.json'
    if sys.argv[1]=='write':
        with dst.open('x',encoding='utf8')as w:json.dump(x,w,indent=1)
    assert read(dst)==x
    print(sha(dst))
