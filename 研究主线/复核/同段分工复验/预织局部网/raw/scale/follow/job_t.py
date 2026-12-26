"""Post-selection diagnostic. All integer-dot triggers before any access to results."""
from job_a import *
import common_a
def pins():
    return {p:sha(X/p)for p in ('lock_a.json','lock_b.json','job_t.py','trigger_a.py','trigger_a_test.py','trigger_a.md','common_a.py','common_a_test.py')}
def worker_t(p,cache,m,tag):
    dest=p/'triggers'/m
    files={}
    for h,(sources,checks)in j.origin_set(m,'test').items():
        for name,f in sources.items():files['test/'+h+'/'+name]=(f,checks[name])
    tok=folder(m)/'tokenizer.json';assert sha(tok)==MODELS[m]['tokenizer']
    code={'ranker.py':A/'ranker.py','trigger_a.py':X/'trigger_a.py'}
    expected={h+'.json'for h in read(p/'input.json')['order']}
    args=(code,{'tokenizer.json':tok},files,'trigger_a.py',[],expected,dict(lock=sha(X/'lock_t.json'),observations=sha(p/'complete.json'),model=m))
    if tag and not (dest/'seal.json').is_file():job.launch(dest,tag,cache,*args)
    return job.verify(dest,*args)
def aggregate(p,paths,write):
    import job_b
    job_b.all_sealed()
    counts={};files={}
    for m,d in paths.items():
        k=Counter()
        for h in read(p/'input.json')['order']:
            z=read(d/(h+'.json'))
            assert z['hash']==h and z['counts']['prefixes']==len(z['rows'])
            k.update(z['counts'])
        counts[m]=dict(k);files[m]=sha(d/'done.json')
    q=p/'triggers.json';out=dict(receipts=files,counts=counts,lock=sha(X/'lock_t.json'))
    if write and not q.exists():put(q,out)
    assert read(q)==out
    print(sha(q),{m:[v[k]for k in ('prefixes','pool','pool_invalid','native_in_pool','native_invalid','pool_legal_no_repeat','legacy','legacy_diff')]for m,v in counts.items()})
    print(common_a.compute(p,rh.Q,write and not (p/'common_a.json').exists()))
if __name__=='__main__':
    assert __debug__
    if sys.argv[1:]==['lock']:put(X/'lock_t.json',dict(utc=now(),files=pins()))
    else:
        assert read(X/'lock_t.json')['files']==pins()
        op,wave=sys.argv[1:3];p,cache=config(wave)
        assert op in ('run','score','check','blind')
        paths={m:worker_t(p,cache,m,sys.argv[3]if op=='run'else '')for m in rh.Q}
        if op in ('score','check'):aggregate(p,paths,op=='score')
