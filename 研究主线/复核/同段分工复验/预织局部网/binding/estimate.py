"""Proposals from fixed hidden states only. No graph, answer sheet or labels."""
from pathlib import Path
import json,hashlib,sys,os,re,itertools,math
B=Path(__file__).resolve().parent
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
import numpy as np
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def get(p):return json.loads(p.read_bytes())
def units(v):
    n=np.linalg.norm(v,axis=-1,keepdims=True)
    assert np.all(n>0)and np.all(np.isfinite(n))
    return v/n
def group(rows):
    cal={};multi={}
    for i,item in enumerate(rows):
        values=item['spans'][:-1]
        whole=item['text']
        start,end=item['spans'][-1]
        text=whole[start:end].lower()
        pre=whole[:start]
        cols=tuple(int(whole[a:b])for a,b in values)
        if len(values)==1:
            cal.setdefault(text,{})[cols[0]]=i
        else:
            pre=re.sub(r'column \([123]\)','column (?)',pre)
            multi.setdefault((text,pre),{})[cols]=i
    assert len(cal)==2 and len(multi)==4
    assert all(sorted(t)==[1,2,3]for t in cal.values())
    assert all(set(t)==set(itertools.product([1,2,3],repeat=2))for t in multi.values())
    return cal,multi
def representation(h,r,window):
    s=[t[-1][-window:] if window else t[-1] for t in r]
    x=np.stack([h[q].mean(axis=0,dtype='f8')for q in s])
    return units(x)
def project(x,cal,multi):
    predictions={m:{}for m in ('raw','cal','grid')}
    shifts={}
    for (text,pre),grid in multi.items():
        proto=np.stack([x[cal[text][i]] for i in (1,2,3)])
        z=proto.mean(axis=0)
        delta=proto-z
        assert np.linalg.norm(delta.sum(axis=0))<1e-12
        av=x[sorted(grid.values())].mean(axis=0)
        for idx in grid.values():
            for code,center in [('raw',0),('cal',z),('grid',av)]:
                predictions[code][str(idx)]=((x[idx]-center)@delta.T).tolist()
        key=str(min(grid.values()))
        records=[]
        for pos in [0,1]:
            steps=[]
            for j in [1,2,3]:
                for a,b in itertools.combinations([1,2,3],2):
                    i0=grid[(a,j) if pos==0 else (j,a)]
                    i1=grid[(b,j) if pos==0 else (j,b)]
                    d=x[i0]-x[i1]
                    target=proto[a-1]-proto[b-1]
                    dot=float(d@target)
                    assert abs(dot-((x[i0]@delta[a-1]-x[i0]@delta[b-1])-(x[i1]@delta[a-1]-x[i1]@delta[b-1])))<1e-12
                    steps.append([i0,i1,float(d@d),dot])
            assert len(steps)==9
            records.append(steps)
        shifts[key]=records
    assert all(len(z)==36 for z in predictions.values())
    return predictions,shifts
def attend(qq,kk,slots):
    answer={'raw':{},'subtract':{}}
    n,h,d=qq.shape
    assert h%kk.shape[1]==0
    group=np.arange(h)//(h//kk.shape[1])
    for j,span in enumerate(slots):
        if len(span)!=3:continue
        a,b,t=span
        keys=kk[[a[0],b[0]]].astype('f8')[:,group,:]
        v=qq[t].astype('f8')
        for code,q in [('raw',v.mean(0)),('subtract',v.mean(0)-v[0])]:
            z=np.einsum('hd,ahd->a',q,keys)/(h*math.sqrt(d))
            direct=np.mean([q[u]@keys[:,u].T for u in range(h)],axis=0)/math.sqrt(d)
            assert np.max(abs(z-direct))<1e-10
            answer[code][str(j)]=z.tolist()
    return answer
def one(k):
    g=get(B/(k+'.guard.json'))
    assert g['status']=='ok' and g['seal']==sha(B/'seal.json')
    for name,h in g['files'].items():assert sha(B/name)==h
    rows=get(B/'passages.json')
    cal,multi=group(rows)
    meta=get(B/(k+'.input.json'))
    assert meta['diffs']==[78,72]
    r=meta['slots']
    out={};shifts={};att={}
    with np.load(B/(k+'.states.npz'),allow_pickle=False) as f:
        for layer in [0,4,8,12]:
            x=f['h'+str(layer)]
            for length in [1,3,8,0]:
                key='h%d_w%d'%(layer,length)
                preds,moves=project(representation(x,r,length),cal,multi)
                for code,v in preds.items():out[key+'_'+code]=v
                shifts[key]=moves
            if layer:
                a=attend(f['q'+str(layer)],f['k'+str(layer)],r)
                for code,v in a.items():att['q%d_%s'%(layer,code)]=v
    assert len(out)==48 and len(shifts)==16 and len(att)==6
    return dict(columns=out,positions=att,shifts=shifts)
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]in (['check'],['write'])
    meta=get(B/'seal.json')
    for p,h in meta['pins']['files'].items():assert sha(B.parent.parent.parent/p)==h
    for k in ('qwen','dec','bloom','smol'):
        target=B/(k+'.proposals.json')
        if sys.argv[1]=='write':assert not target.exists()
        obj=one(k)
        if sys.argv[1]=='write':
            with target.open('x',encoding='utf8')as f:json.dump(obj,f,ensure_ascii=False,allow_nan=False)
            lock=dict(seal=sha(B/'seal.json'),guard=sha(B/(k+'.guard.json')),score=sha(target))
            with (B/(k+'.proposals.lock.json')).open('x',encoding='utf8') as f:json.dump(lock,f)
        assert get(target)==obj and get(B/(k+'.proposals.lock.json'))['score']==sha(target)
        print(k,sha(target))
