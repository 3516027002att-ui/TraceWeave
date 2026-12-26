"""Read the two disjoint releases without answer access. Score only after all locks."""
from isolated import *
import isolated as job
import score_b as sc
def protocol():
    check_ref()
    files=[X/n for n in ['isolated.py','observations.py','extra_job.py','extend_sources.py','pre.json','extension.md','design.md','method_b.md','job_b.py','score_b.py','relations.py','relations_test.py','score_b_test.py','lock_a.json']]+[G/n for n in ('propose.py','frames.py','collect_states.py','reference.py','dev/states.json','test/states.json')]
    return dict(files={p.relative_to(S).as_posix():sha(p)for p in files},
        graphs={k:sha(z/'joint/plan.json') for k,z in [('main',X),('extra',X/'extra')]})
def config(wave):
    assert wave in ('main','extra')and read(X/'lock_b.json')['protocol']==protocol()
    if wave=='extra':
        import extra_job as e
        e.instrument();z=e.Z;cache=e.CACHE/'sentences'
    else:z=X;cache=ROOT/'sentences'
    plan=configure('joint')
    assert cs.G==z and cs.ROOT==cache and plan['order']==read(z/'joint/plan.json')['order']
    cs.seal('joint',False)
    return z/'joint',cache
def inputs(p,cache,m):
    rec,logs=cs.verified('joint',m)
    observed=read(p/'states.json')['models'][m]
    assert observed==dict(logs=logs,files={h:r['files']for h,r in rec.items()})
    tok=folder(m)/'tokenizer.json'
    assert sha(tok)==MODELS[m]['tokenizer']
    code={'relations.py':X/'relations.py','propose.py':G/'propose.py','frames.py':G/'frames.py'}
    files={}
    for h,r in rec.items():
        assert set(r['files'])=={'output.json','observations.npz'}
        files['data/'+h+'/input.txt']=(p/'text'/(h+'.txt'),h)
        for n,digest in r['files'].items():
            files['data/'+h+'/'+n]=(cache/'runs_joint'/m/h/n,digest)
    expected={h+'.json'for h in rec}
    pin=dict(lock=sha(X/'lock_b.json'),observations=sha(p/'states.json'),model=m)
    return code,{'tokenizer.json':tok},files,'relations.py',['bloom'if m=='bloom'else 'standard'],expected,pin
def worker(p,cache,m,tag):
    dest=p/'blind'/m;args=inputs(p,cache,m)
    if tag and not(dest/'seal.json').is_file():job.launch(dest,tag,cache,*args)
    return job.verify(dest,*args)
def all_sealed():
    for z in (X,X/'extra'):
        for t,models in [('joint',K),('numeric',rh.Q)]:
            for m in models:
                d=z/t/'blind'/m;r=read(d/'seal.json')
                assert sha(d/r['tag']/'done.json')==r['receipt']
def compute(p,paths,write):
    all_sealed()
    results={};f=p/'summary_b.json'
    for m,work in paths.items():
        r=sc.score(p,work,m,write and not(p/(m+'_b.json')).exists())
        results[m]=r
        a=r['primary']
        print(m,a['articles'],a['groups'],a['items'],a['macro'],a['link12'],flush=True)
    # Identical texts and text-only methods across all four individual seals.
    primary=results[K[0]]['primary']
    for r in results.values():
        assert r['counts']==results[K[0]]['counts']
        for v in ('macro','individual','full','hits'):
            assert all(primary[v][a]==r['primary'][v][a]for a in sc.TEXT)
    out=dict(lock=sha(X/'lock_b.json'),graph=sha(p/'private.json'),receipts={m:sha(v/'done.json')for m,v in paths.items()},results=results,passes=all(results[m]['meets']for m in rh.Q))
    if write:put(f,out)
    assert read(f)==out
    print(sha(f),out['passes'],flush=True)
if __name__=='__main__':
    assert __debug__
    if sys.argv[1:]==['lock']:put(X/'lock_b.json',dict(utc=now(),protocol=protocol()))
    else:
        op,wave=sys.argv[1:3];p,cache=config(wave)
        assert op in ('run','score','check','blind')
        paths={m:worker(p,cache,m,sys.argv[3]if op=='run'else '')for m in K}
        if op in ('score','check'):compute(p,paths,op=='score')
