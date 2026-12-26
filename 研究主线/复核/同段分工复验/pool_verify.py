"""Verify code-only rank return via cumulative comparisons per column; score only saved outputs."""
import os,sys,json,math
from pathlib import Path
from collections import Counter,defaultdict
for k in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np
import pool_job as job
from cue_verify import parse,top,mark,table,psutil
from dispatch_fifty import HERE as D,digest

TOL=1e-8

def replay(array):
    """Compute every rank from the FULL pool minus the column's contribution."""
    r,n=array.shape
    cut=(array-TOL)
    valid=np.isfinite(array)
    for mode in ['paper','row']:
        if mode=='row':
            by=(array[:,None,:]>=cut[:,:,None]).astype('int32')
        else:
            by=np.empty((r,n,n),dtype='int32')
            for j in range(n):
                by[:,:,j]=np.count_nonzero(array[:,j,None,None]>=cut[None,:,:],axis=0)
        base=by.sum(axis=-1)
        assert np.all(base[valid]>0)
        votes=np.zeros((n+1,r,n))
        votes[0,valid]=1/(12+base[valid])
        for j in range(n):
            ranks=base-by[:,:,j]
            votes[j+1,valid]=1/(12+ranks[valid])
            votes[j+1,:,j]=0
        yield mode,votes

def sign(x):
    return int(x>TOL)-int(x<-TOL)
def diff(a,i,j,u,v):
    return (a[...,i,u]-a[...,i,v])-(a[...,j,u]-a[...,j,v])

def load(root):
    assert parse(D/'统一排名读前.json')['hash']==job.verify()
    run=parse(root/'run.json')
    rec=parse(root/'output'/'receipt.json')
    assert rec['run']==digest(root/'run.json')
    assert digest(root/'cue.py')==rec['source']==run['outputs']['cue.py']
    assert not rec['exit']and not rec['extra'] and rec['unchanged']and not rec.get('aborted')
    assert rec['inputs']==run['inputs']=={k:digest(p)for k,p in job.inputs().items()}
    path=root/'output'/'cues.json'
    assert rec['output']==digest(path)
    return parse(path)
def compute(root):
    methods={}
    for t in ('paper','row'):
        methods[t[0]+'T']=(t,None,0)
        for a in ('paper','row'):
            for layer,ix in [('0',1),('12',2)]:methods[t[0]+a[0]+layer]=(t,a,ix)
    result=load(root)
    source=job.inputs()
    old=parse(source['old.json'])
    all_docs=parse(source['pack.json'])
    assert list(result)==list(all_docs)
    previous=parse(D/'同词换位复核.json')
    swap=previous['pairs']
    previous_scores=parse(D/'同词换位程序1/output/cues.json')
    assert digest(D/'同词换位程序1/output/cues.json')==previous['meta']['cues.json']
    pairs=defaultdict(list)
    for v in swap:
        assert 'primary'in v['flags']
        pairs[v['doc']].append(v)
    rows=[]
    changes=[]
    first=0;verified=0;worst=0.
    with np.load(source['combined.npz'],allow_pickle=False)as scores:
        for doc,raw in result.items():
            assert set(raw)=={'row','paper'}
            prefix=doc+'_b_'
            r,n=scores[prefix+'T'].shape
            items=old[first:first+r]
            assert len(items)==r and all(rec['doc']==doc for rec in items)
            predicted={k:np.array(raw[k],dtype='float64') for k in raw}
            for a in predicted.values():
                assert a.shape==(n+1,3,r,n) and np.isfinite(a).all()
            check={k:np.zeros_like(a)for k,a in predicted.items()}
            for method in ['Sym','BM','Chr','Mini']:
                for mode,array in replay(scores[prefix+method]):
                    check[mode][:,0]+=array
            for ix,name in enumerate(['h0','h12'],1):
                a=np.array([rec['scores'][name]or [np.nan]*n for rec in items],dtype='float64')
                for mode,array in replay(a):check[mode][:,ix]=array
            for mode,a in predicted.items():
                worst=max(worst,float(np.max(abs(a-check[mode]))))
                verified+=a.size
            assert worst<1e-12
            assert np.max(abs(predicted['paper'][0,0]-scores[prefix+'T']))<1e-12
            fused={}
            for name,(t,z,ix)in methods.items():
                text=predicted[t][:,0]
                layer=predicted[z][:,ix] if z else np.zeros_like(text)
                fused[name]=(text+layer,text[:1]+layer)
            for i in range(r):
                ref=previous['rows'][i+first]
                assert ref['doc']==doc
                state={}
                for name,(both,_) in fused.items():
                    state[name]=mark(top(both[0,i].tolist()),ref['g'])
                for k,m in [('pT','T'),('pr0','T0'),('pr12','T12')]:
                    assert state[k]==ref['state'][m]
                    assert np.max(abs(fused[k][0][0,i]-previous_scores[first+i]['scores'][m]))<1e-12
                rows.append(dict(doc=doc,p=ref['p'],state=state))
            for v in pairs[doc]:
                i=v['i']-first;j=v['j']-first
                u=previous['rows'][i+first]['g'];w=previous['rows'][j+first]['g']
                assert 0<=i<j<r and u!=w
                keep=[-1]+[d for d in range(n) if d not in (u,w)]
                values={}
                for name,(shared,only)in fused.items():
                    values[name]=[]
                    for matrix in (shared,only):
                        a=diff(matrix,i,j,u,w)
                        values[name].append([sign(a[d+1]) for d in keep])
                for k,m in [('pT','T'),('pr0','T0'),('pr12','T12')]:
                    assert values[k][0][0]==v['sign'][m]
                changes.append(dict(doc=doc,i=v['i'],j=v['j'],u=u,v=w,columns=keep,
                               raw=v['sign']['h12'],signs=values))
            first+=r
    assert len(changes)==len(swap)==154 and len(rows)==637 and verified==824412
    summary={}
    for m,(t,z,ix) in methods.items():
        c=Counter();shift=Counter()
        for a in changes:
            base=a['signs'][t[0]+'T'][0][0]
            predicted=a['signs'][m]
            val=predicted[0][0];assert val==predicted[1][0]
            c['positive'if val==1 else 'negative' if val==-1 else 'tie']+=1
            c['both']+=int(all(rows[i]['state'][m]=='hit'for i in (a['i'],a['j'])))
            shift[str((base,a['raw'],val))]+=1
            if val>base:c['gains']+=1
            if val<base:c['losses']+=1
            for name,arr in zip(['all','extra'],predicted):
                if len(set(arr))>1:c[name+'_unstable']+=1
                if val>base and min(arr)<=base:c[name+'_lost_gain']+=1
                if val<base and max(arr)>=base:c[name+'_avoided_loss']+=1
                if min(arr)>0:c[name+'_always_positive']+=1
        summary[m]=dict(summary=dict(c),transitions=dict(shift))
    return dict(hashes={p.name:digest(p)for p in [Path(__file__),root/'run.json',root/'cue.py',
                root/'output'/'receipt.json',root/'output'/'cues.json',D/'统一排名读前.json',D/'同词换位复核.json']},
                n=verified,worst=worst,full=table(rows),by_method=summary,pairs=changes)
if __name__=='__main__':
    assert __debug__ and sys.argv[1]in ('make','check')and sys.argv[2]in ('1','2')
    result=compute(D/('统一排名程序'+sys.argv[2]))
    content=(json.dumps(result,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n').encode()
    out=D/'统一排名复核.json'
    if sys.argv[1]=='make':
        with out.open('xb')as f:f.write(content)
    assert out.read_bytes()==content
    print(result['n'],result['worst'])
    for m,s in result['by_method'].items():
        print(m,result['full'][m]['counts'][0],s['summary'])
    for v in result['pairs']:
        if v['i']==83 and v['j'] in (87,88):
            k=v['columns'].index(1)
            print(v['i'],v['j'],[s[0]for s in v['signs']['pr12']],[s[k]for s in v['signs']['pr12']])
    print('OK',psutil.Process().memory_info().peak_wset//2**20,'MiB')
