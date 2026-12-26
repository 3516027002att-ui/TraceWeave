"""Lock both waves together. Isolated raw scan followed by independent scoring."""
from isolated import *
import isolated as job,rank_job as j
import score_a as sc
from collections import Counter
def protocol():
    j.checkpins();check_ref()
    return {p.relative_to(S).as_posix():sha(p)for p in [X/n for n in ['isolated.py','observations.py','extra_job.py','extend_sources.py','pre.json','extension.md','design.md','job_a.py','score_a.py','anchors.py','anchor_note.md','anchor_test.py','score_a_test.py']]+[A/'ranker.py',A/'features.json',A/'rank_job.py',S/'new/complete.json',G/'gates.py']}
def path(wave):
    assert wave in ('main','extra')
    if wave=='extra':
        import extra_job as e
        e.instrument();z=e.Z;cache=e.CACHE/'tables'
    else:z=X;cache=ROOT/'tables'
    return z/'numeric',cache
def config(wave):
    assert read(X/'lock_a.json')['files']==protocol()
    p,cache=path(wave)
    configure('numeric');rh.seal(False)
    j.P=p;j.ROOT=cache
    return p,cache
def inputs(p,m):
    files={}
    for stage in ['train','test']:
        for h,(sources,checks)in j.origin_set(m,stage).items():
            for name,f in sources.items():files[stage+'/'+h+'/'+name]=(f,checks[name])
    code={'ranker.py':A/'ranker.py','anchors.py':X/'anchors.py'}
    expected={h+'.json'for h in read(p/'input.json')['order']}|{'train.json'}
    return (code,{},files,'anchors.py',[],expected,dict(lock=sha(X/'lock_a.json'),observations=sha(p/'complete.json'),model=m))
def worker(p,cache,m,tag):
    dest=p/'blind'/m;args=inputs(p,m)
    if tag and not (dest/'seal.json').is_file():job.launch(dest,tag,cache,*args)
    verified=job.verify(dest,*args)
    base=A/'numeric'/'blind'/m
    train=read(verified/'train.json')
    add=train.pop('anchor_run')
    assert train==read(base/read(base/'seal.json')['tag']/'train.json')
    assert add['anchor_added']==69 and add['native_added']==35
    return verified
def compute(p,cache,paths,write):
    f=p/'summary_a.json';results={}
    for m,work in paths.items():
        q=p/(m+'_a.json')
        r=sc.score(p,cache,work,m,write and not q.exists())
        results[m]=r
        print(m,[(k,r[k]['papers'],r[k]['n'],r[k]['best'],[round(r[k]['macro'][s],5)for s in ('tree','treeend','anchor','native','native12','nativeend')]if r[k]['n']else [],r[k]['vs_max'])for k in ('point','group')],flush=True)
    out=dict(lock=sha(X/'lock_a.json'),graph=sha(p/'private.json'),receipts={m:sha(v/'done.json')for m,v in paths.items()},results=results,passes=all(z['meets']for z in results.values()))
    if write:put(f,out)
    assert read(f)==out
    print(sha(f),out['passes'])
if __name__=='__main__':
    assert __debug__
    if sys.argv[1:]==['lock']:put(X/'lock_a.json',dict(utc=now(),files=protocol()))
    else:
        op,wave=sys.argv[1:3];p,cache=config(wave)
        assert op in ('run','score','check','blind')
        paths={m:worker(p,cache,m,sys.argv[3]if op=='run'else '')for m in rh.Q}
        if op in ('score','check'):compute(p,cache,paths,op=='score')
