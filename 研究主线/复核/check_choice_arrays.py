"""Reconstruct each observed prefix, verify captured model provenance, and index choice readouts.

Import with the directory-specific check_text module first on sys.path. Does not load weights.
"""
from check_text import ROOT,DATA,MODELS,read,sha,verify,cli,Tokenizer,folder,base,np,validate,trace
from collections import Counter

def arrays():
    for label in ('登记','输入封存','执行前','执行封存'):
        verify(ROOT/(label+'.json'))
    batches,_=validate()
    raw=ROOT/'执行'
    [sch]=raw.glob('batch-*.json')
    s=read(sch)
    assert not s['stopped'] and not s['waiting'] and s['concurrency']<=2
    assert sorted(e[0] for e in s['events'] if e[1]=='finish' and e[2]==0)==sorted(MODELS)
    check=read(ROOT/'输入核对.json')
    result={'scheduler':s}
    for k in MODELS:
        f=folder(k)
        tk=Tokenizer.from_file(str(f/'tokenizer.json'))
        meta=dict(key=k,script=sha(ROOT/'runner.py'),input=sha(DATA),weight=base.HASH[k],
                  tokenizer=sha(f/'tokenizer.json'),config=sha(f/'config.json'),
                  revision=base.FOLDERS[k],core=sha(ROOT.parent/'four_readers.py'),
                  layers=[0,1,16,32] if k=='smol' else [0,1,12,24])
        cost=[];seen={};counts=Counter()
        assert len(list((raw/k).glob('*.json')))==len(list((raw/k).glob('*.npz')))==len(batches)
        for g,rows in batches.items():
            p=raw/k/g
            dat=read(p.with_suffix('.json'))
            assert dat['g']==g and all(dat[key]==value for key,value in meta.items())
            assert dat['arrays']==sha(p.with_suffix('.npz'))
            expected=trace(tk,rows)
            if isinstance(expected,tuple):expected=expected[0]
            assert dat['count']==expected['nodes']
            saved=check[k]
            assert dat['count']==(saved['nodes'][int(g)] if isinstance(saved,dict) else saved[int(g)][1])
            for key in ('refs','ids','obs'):
                assert dat[key]==expected[key],(g,k,key)
            lp=np.asarray(dat['lp'])
            assert lp.shape==(len(dat['ids']),) and np.isfinite(lp).all() and lp.max()<1.e-6
            assert dat['min_free']>=1750 and dat['peak']<=800
            counts['paths']+=len(rows)
            counts['positions']+=len(lp)
            counts['nodes']+=dat['count']
            counts['naive']+=expected['naive']
            cost.append([g,dat['seconds'],dat['peak'],dat['min_free'],dat['weight_bytes']])
            with np.load(p.with_suffix('.npz'),allow_pickle=False) as t:
                assert t.files==list(map(str,dat['layers']))
                for layer in t.files:
                    act=t[layer]
                    assert act.shape==(len(lp),960 if k=='smol' else 1024)
                    assert act.dtype==np.float32 and np.isfinite(act).all()
                    nodes={}
                    for j,node in enumerate(dat['obs']):
                        prev=nodes.setdefault(node,j)
                        if layer=='0':
                            assert np.array_equal(seen.setdefault(dat['ids'][j],act[j].copy()),act[j])
                        if prev!=j:
                            counts['repeat_layer_checks']+=1
                            assert np.array_equal(act[j],act[prev]) and lp[j]==lp[prev]
        result[k]=dict(stats=dict(counts),cost=cost,peak=max(t[2] for t in cost),free=min(t[3] for t in cost))
        print(k,counts,round(result[k]['peak'],1))
    return result

def index(k,which):
    stacks=[]
    for g in sorted((ROOT/'执行'/k).glob('*.json')):
        dat=read(g)
        cuts=np.array(dat['refs'])[:,2:]
        assert (cuts[1:,0]==cuts[:-1,1]).all() and cuts[0,0]==0 and cuts[-1,1]==len(dat['lp'])
        if which=='lp':
            stacks.append(np.add.reduceat(np.asarray(dat['lp'],dtype='float64'),cuts[:,0]))
        else:
            with np.load(g.with_suffix('.npz'),allow_pickle=False) as t:
                z=t[str(which)].astype('float64')
                stacks.append(np.add.reduceat(z,cuts[:,0],axis=0)/(cuts[:,1]-cuts[:,0])[:,None])
    return np.stack(stacks)

def validate_scores():
    for label in ('计分前','计分实现封存','算分前','算分封存','执行封存'):
        verify(ROOT/(label+'.json'))

def check_val(a,b):
    a=np.asarray(a);b=np.asarray(b)
    assert a.shape==b.shape and np.all(np.isfinite(b))
    np.testing.assert_allclose(a,b,rtol=1e-10,atol=2e-12)
    return float(np.max(np.abs(a-b)))

if __name__=='__main__':cli(arrays)
