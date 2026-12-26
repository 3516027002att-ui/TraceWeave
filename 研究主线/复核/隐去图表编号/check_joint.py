"""Independently rederive the unordered-pair proposals without opening the target key."""
from check_scores_input import *
from itertools import product
from fractions import Fraction
def main():
    assert __debug__
    for m in ('共引执行封存','共引执行前','运行版计分封存'):
        verify(m+'.json')
    out=Path('共引执行')
    meta=read(out/'joint.json')
    assert meta['status']=='ok' and meta['error'] is None
    assert meta['min_available_memory_mib']>=1700 and meta['peak_memory_mib']<=340
    sources={'mini':'英文向量/result','text':'文字排序/text'}
    layers={'dec':12,'qwen':12,'bloom':12,'smol':16}
    for k in layers:sources[k]=k+'排序'+('续' if k=='dec' else '')+'/'+k
    assert meta['input_sha256']=={'pack.json':sha('pack.json'),**{k+'.npz':sha(v+'.npz')for k,v in sources.items()}}
    assert meta['output_sha256']=={'joint.npz':sha(out/'joint.npz')}
    data=material()
    files={k:np.load(v+'.npz')for k,v in sources.items()}
    dest=np.load(out/'joint.npz')
    remain=set(dest.files)
    a,b=np.triu_indices(24,k=1)
    report=dict(tables=0,cells=0,nPairs=0,maxerr=0,identical=0)
    def check(label,x):
        key=code+'_'+label
        remain.remove(key)
        got=dest[key]
        assert x.shape==got.shape and np.isfinite(got).all(),key
        err=float(np.abs(x-got).max())
        assert err<1e-12,(key,err)
        if err>0:assert label in ('Chr','Mini') or label.endswith('_null')
        if label in ('Chr','Mini'):assert np.array_equal(np.argsort(-x,kind='stable')[:12],np.argsort(-got,kind='stable')[:12]),key
        report['tables']+=1;report['cells']+=x.size
        report['identical']+=int(err==0);report['maxerr']=max(err,report['maxerr'])
    for code,entry in data.items():
        p,f=entry.values()
        m=len(f)
        report['nPairs']+=len(a)
        mini=files['mini'][code+'_p'].astype(float)
        check('Mini',cos(mini,mini)[a,b])
        cs=[Counter(zip(t,t[1:],t[2:]))for t in map(str.lower,p)]
        vocab=sorted(set().union(*cs))
        arr=np.array([[row[w] for w in vocab]for row in cs],float)
        check('Chr',cos(arr,arr)[a,b])
        check('Distance',a-b)
        trace=files['text'][code+'_Trace']
        assert np.array_equal(trace,np.broadcast_to(trace[:,0,None],trace.shape))
        check('Trace',np.minimum(trace[a,0],trace[b,0]))
        X={'T':files['text'][code+'_T']}
        X.update({k+str(lev):files[k][code+'_Tm'+str(lev)]for k,h in layers.items() for lev in [0,h]})
        for label,x in X.items():
            row=1/(12+(x[:,:,None]>=x[:,None,:]-1e-8).sum(axis=1))
            both=np.minimum(x[a],x[b])
            val=both.max(axis=1)
            high=x[a]>=val[:,None]
            low=x[b]>=val[:,None]
            check(label+'_same',val)
            check(label+'_arg',high&low)
            upper=np.minimum(x[a].max(1),x[b].max(1))
            assert np.all(val<=upper)
            check(label+'_any',upper)
            check(label+'_row',np.minimum(row[a],row[b]).max(1))
            # Draw distinct columns without replacement, accumulating missing probabilities.
            proba=[]
            for u,v in zip(high.sum(1).tolist(),low.sum(1).tolist()):
                miss=math.prod(Fraction(max(0,m-u-t),m-t)for t in range(v))
                proba.append(float(1-miss))
            check(label+'_null',np.asarray(proba))
    assert not remain
    for f in [dest,*files.values()]:f.close()
    print(report)
    path=Path('共引核对.json')
    if path.exists():assert report==read(path)
    else:
        with path.open('x',encoding='utf8')as f:json.dump(report,f,indent=2)
if __name__=='__main__':main()
