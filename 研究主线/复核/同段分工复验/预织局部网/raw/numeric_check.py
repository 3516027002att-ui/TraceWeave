"""Offline comparison of the independent code-only delivery with the archived matrices."""
import os
for env in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[env]='1'
import json,sys,math
from ref import B,N,sha,read,write,K
import numpy as np
F=B/'numeric1'
X=F/'output'
T=('w01','w19')
OUT=X/'cues.json'
LOCK='14f1b50ddaf9f6a7794a35b026389d79d7a091c094598aa03f63878f7b2e0e5b'
def verify():
    assert sha(B/'lock.json')==LOCK
    assert sha(B/'comparison.json')=='0defc2f7897f06f447314759cd2d2f888ffd6e9a44444bbf122e3d21902aab45'
    assert sha(B/'summary.tsv')=='0d6dea948c41f7028d06a48e5025fd9da0db54e64ed4b70a245ccb61a0d0a8d8'
    start=read(F/'start.json');r=read(F/'run.json');s=read(X/'receipt.json')
    assert all(r[key]==v for key,v in start.items()if key not in ('maximum','minimum','outputs'))
    assert (r['provider'],r['endpoint'],r['model'])==('opencode-free','https://opencode.ai/inference/go/v1','deepseek-v4.1-flash')
    assert r['scope']=='code only' and not any(r.get(key) for key in ['exit','aborted','extra','issue'])
    assert r['minimum']>=r['reserve'] and r['maximum']<=r['limit'] and r['duration']<=r['timeout']
    assert s['source']==sha(F/'cue.py')==r['outputs']['cue.py']=='5090c08207b49ce05235dd3b6dd82c68d175f1d0eca159ad7d0b8478813a1e6b'
    assert s['output']==sha(OUT)=='5f774c5d6ff6da67d0381314353da8ad5b22db93ae3be5fcdf71e147244f824e'
    assert s['unchanged'] and not any(s.get(key) for key in ['extra','exit','aborted'])
    assert s['minimum']>=1690 and s['maximum']<=s['limit'] and s['duration']<=s['timeout']
    assert s['inputs']==r['inputs'] and s['run']==sha(F/'run.json') and s['launcher']==sha(N.parent/'cue_job.py')
    for name,pin in r['files'].items():
        root=B if name in ['numeric.txt','plan.md'] else N.parent.parent/'原表与摘录' if name=='dispatch.py' else N.parent
        assert sha(root/name)==pin
    return r['inputs']
def pairs():
    # Read one submission at a time, retaining the encoded characters only once.
    inputs=verify()
    corpus=OUT.read_text(encoding='ascii')
    pos=1
    assert corpus.startswith('[')
    for q,(t,k) in enumerate((t,k) for t in T for k in K):
        if q:
            assert corpus[pos:pos+2]==', '
            pos+=2
        item,pos=json.JSONDecoder().raw_decode(corpus,pos)
        path=B/t/k
        tmp=B/'numeric_data'/f'r{q}.json'
        assert sha(tmp)==inputs[tmp.name] and sha(path/'observations.npz')==inputs[f'v{q}.npz']
        data=read(tmp);scores=read(path/'scores.json');out=read(path/'output.json')
        assert data['spans']==scores['spans'] and all(out[f]==data[f]for f in ['ids','offsets','logp'])
        assert item['used']==scores['used'] and set(item)=={'12','end','used'}
        yield t,k,item,scores,out
        del item,scores,out
    assert corpus[pos:]==']'
def compare():
    counts=rows=0;maximum=0.;row_error=0.;rank_diff=0
    report={}
    for t,k,item,d,o in pairs():
        checks=[]
        ix=d['used']
        for tag in ('12','end'):
            a=item[tag]
            tokens=np.asarray(a['rows'])
            assert tokens.shape==(len(o['ids']),len(ix))and np.isfinite(tokens).all() and (tokens>=0).all()
            assert np.max(tokens@np.array(list(map(len,ix))))<1.000000001
            for j,sel in enumerate(ix):assert not tokens[:sel[0],j].any()
            rows+=tokens.size
            for source,kind in [('direct','density'),('prior','prior'),('weighted','weighted')]:
                ref=d['scores'][kind+tag]
                assert len(a[source])==len(ref)==len(ix)
                worst=0.
                for j,(l,r)in enumerate(zip(a[source],ref,strict=True)):
                    assert len(l)==len(r)==j
                    if not j:continue
                    u=np.array(l);v=np.array(r)
                    assert np.isfinite(u).all() and np.isfinite(v).all()
                    # Check the two decision boundaries across ALL sources, no gold needed.
                    for h in (1,2):
                        if h<=j:
                            def hits(x):return x>=np.sort(x)[-h]-1e-8
                            rank_diff+=int(np.count_nonzero(hits(u)!=hits(v)))
                    diff=float(abs(u-v).max())
                    worst=max(worst,diff)
                    counts+=j
                checks.append([kind+tag,worst])
                maximum=max(maximum,worst)
            # Independent row audit for the quantities used in the position test.
            for j,idx in enumerate(ix):
                if j:row_error=max(row_error,float(abs(tokens[idx,:j].mean(0)-d['scores']['density'+tag][j]).max()))
        report[t+'/'+k]=checks
    assert counts==95256 and maximum<1e-10 and row_error<1e-10 and rank_diff==0
    return dict(lock=LOCK,run=sha(F/'run.json'),receipt=sha(X/'receipt.json'),script=sha(B/'numeric_check.py'),
                job=sha(B/'numeric_job.py'),scores=counts,max_error=maximum,dense_entries=rows,row_mean_error=row_error,
                top_cut_differences=rank_diff,details=report)
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]in (['write'],['check'])
    s=compare()
    if sys.argv[1]=='write':write(B/'numeric_checked.json',s)
    assert read(B/'numeric_checked.json')==s
    print({k:v for k,v in s.items()if k not in ('details','run','receipt','script','job','lock')})
