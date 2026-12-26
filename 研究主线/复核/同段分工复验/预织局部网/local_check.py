"""Independent suffix selection, direct products and all permutations. Compare to delegated margins."""
from pathlib import Path
import sys,os,math,json,re,itertools
for s in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[s]='1'
import local_job as j
import numpy as np
N,V,d,sha=j.N,j.V,j.d,j.sha
def choose(s,cut):
    if cut==0:return s
    if cut==1 or cut==4:return s[:3]
    if cut==2:return s[-3:]
    return s[-1:]
def normalize(x):
    return x/math.sqrt(x@x)
def vectors(h,rr,cut):
    q=[h[choose(r,cut)].astype('f8') for r in rr]
    if cut==4:return np.stack([np.concatenate([normalize(e) for e in v])/math.sqrt(3) for v in q])
    return np.stack([normalize(v.sum(axis=0)) for v in q])
def recreate(k):
    case=d.read(V/'cases.json')
    paths=d.read(V/(k+'.input.json'))
    all_text=case['texts']+case['queries']
    samples=[(x,y,i)for tag,x,y,z,i in case['design'] if tag=='D']
    assert [(x,y)for x,y,i in samples]==list(itertools.product([0,1],repeat=2))
    ids=[]
    def extract(i):
        txt=all_text[i]
        parts=txt[:-1].split(', while ')
        out=[]
        for a in parts:
            head,tail=a.split('α')
            symbol=int(tail[0])-4
            nugget=tail[2:]
            l=txt.index(a)+len(head)+3
            assert txt[l:l+len(nugget)]==nugget
            native=[j for j,(begin,end) in enumerate(paths['offsets'][i]) if begin<l+len(nugget) and end>l]
            assert len(native)>=3 and paths['offsets'][i][native[0]][0]>=l-1
            ids.append([paths['ids'][i][idx]for idx in native])
            out.append([symbol,nugget,[paths['paths'][i][idx]for idx in native]])
        return out
    a=[extract(i)for x,y,i in samples]
    b=[extract(i)[0]for i in range(len(case['texts']),len(all_text))]
    assert ids[8]==ids[9] and ids[10]==ids[11]
    assert ids[:8]==[ids[8+2*(y^z)]for x,y,i in samples for z in range(2)]
    binding=[int(next(t[0]for t in r if t[1]==b[0][1]))for r in a]
    assert binding==[x for x,y,i in samples]
    out=[]
    with np.load(V/(k+'.states.npz'),allow_pickle=False)as z:
        for lvl in ['h0','h12']:
            h=z[lvl]
            allrows=[]
            for row in a:
                delta=[]
                for cut in range(5):
                    W=vectors(h,[v[2]for v in row+b],cut)
                    C=W[:2] @ W[2:].T
                    scores=[[],[]]
                    for p in [(0,3),(1,2)]:
                        bids=[sum(C[t,q]for t,q in enumerate(perm))for perm in (p,p[::-1])]
                        scores[0].append(max(bids))
                        scores[1].append(bids[int(p[0]!=row[0][0])])
                    delta.append([float(x-y)for x,y in scores])
                allrows.append(delta)
            out.append(allrows)
    return out
def count(gap):
    assert gap.shape==(4,2,4,5,2)
    results={}
    for k,t in zip(j.keys,gap,strict=True):
        sign=np.array([1,1,-1,-1])[:,None,None]
        g=t*sign
        metrics={}
        for eps in [0,4e-6]:
            ok=g>eps
            metrics[str(eps)]=dict(D=ok.sum(axis=1).tolist(),both=(ok[:,:2]&ok[:,2:]).sum(axis=1).tolist(),
                abstain=(abs(g)<=eps).sum(axis=1).tolist())
        assert np.allclose(g[0,:,:,0],0,atol=1e-14)
        results[k]=dict(metrics=metrics,gaps=g.tolist())
        print(k,'L12 D [free,explicit] and both y',[metrics[str(4e-6)][h][1]for h in ('D','both')])
    return results
if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('build','check')
    assert d.read(N/'local.lock.json')['pins']==j.pins()
    job=N/('replay'+sys.argv[2])
    r=d.read(job/'run.json')
    assert r['exit']==0 and (r['provider'],r['endpoint'],r['model'])==('opencode-free','https://opencode.ai/inference/go/v1','deepseek-v4.1-flash')
    log=job/'output/receipt.json'
    s=d.read(log)
    assert s['source']==r['outputs']['cue.py']==sha(job/'cue.py') and s['run']==sha(job/'run.json') and s['inputs']==r['inputs']
    assert s['unchanged'] and not s['extra'] and not s['exit'] and not s.get('aborted')
    path=job/'output/cues.json'
    assert sha(path)==s['output']
    ref=np.array([recreate(k)for k in j.keys])
    other=np.array(d.read(path))
    assert ref.shape==other.shape and np.isfinite(ref).all() and np.max(abs(ref-other))<1e-12
    assert ((ref>4e-6)==(other>4e-6)).all() and ((ref< -4e-6)==(other< -4e-6)).all()
    report=dict(local_lock=sha(N/'local.lock.json'),verification=sha(Path(__file__)),receipt=sha(log),
        cells=ref.size,max_diff=float(np.max(abs(ref-other))),raw_sign_diffs=int(np.sum(np.sign(ref)!=np.sign(other))),scores=count(ref))
    out=N/'local_checked.json'
    if sys.argv[1]=='build':d.write(out,report)
    assert report==d.read(out)
    print('checked',report['cells'],report['max_diff'],report['raw_sign_diffs'])
