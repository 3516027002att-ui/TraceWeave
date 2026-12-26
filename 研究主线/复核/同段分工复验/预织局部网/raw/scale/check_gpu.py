"""Offline comparison. No weights read."""
from pool import *
import numpy as np
def runs(group,k,large=False):
    p=B/('runs_'+group)/k
    d=surface(group);seen={};status=[];checks={}
    for receipt in sorted(p.glob('*.done.json')):
        x=read(receipt);q=receipt.name.split('.')[0]
        y=read(p/(q+'.start.json'))
        assert x['group']==group and x['model']==k
        assert all(x[n]==r for n,r in y.items()if n not in ['temp','low','peak','gpu_min'])
        assert x['worker']==sha(B/'record.py') and x['launcher']==sha(B/'pool.py')and x['ops']==sha(B/'operations.md')
        assert x['log']==sha(p/(q+'.log'))and x['pin']==MODELS[k]
        assert x['before']['record.py']==x['worker']
        assert x['before']['model.json']==sha_text(json.dumps(x['pin'],ensure_ascii=False,indent=1))
        assert set(x['before'])=={'model.json','record.py'}|{'text/'+i+'.txt'for i in x['inputs']}
        assert all(x['before']['text/'+i+'.txt']==i==sha_text(d[i])for i in x['inputs'])
        assert not set(x['receipts']).intersection(seen)
        if not x['rc']:assert sorted(x['receipts'])==x['inputs'] and x['peak']<=2450 and x['low']>=1950 and x['temp']<86
        status.append(dict(start=x['start'],end=x['finish'],seconds=x['time'],rss=x['peak'],free=x['low'],gpu_free=x['gpu_min'],temperature=x['temp'],count=len(x['receipts']),rc=x['rc']))
        for h,a in x['receipts'].items():
            sub=p/h
            assert sha(sub/'receipt.json')==a
            rec=check_receipt(sub,k,h)if large else read(sub/'receipt.json')
            assert rec['sha']==h and rec['model']==k and rec['weight']==MODELS[k]['expected_sha256']
            assert sha(sub/'output.json')==rec['files']['output.json']
            assert rec['size']==len(read(sub/'output.json')['ids'])
            seen[h]=a
        checks[q]=sha(receipt)
    assert set(seen)==set(d)
    return dict(receipts=checks,runs=status,n=len(d))
def official():
    home=R/'official'
    records=[]
    start=read(home/'smoke-imports.monitor.json')
    assert sha(home/'imports_snapshot.py')==start['script_sha256']['native.py']and start['status']=='ok'
    for k in K:
        tag='first-'+k
        mon=read(home/(tag+'.monitor.json'));res=read(home/(tag+'.json'))
        assert mon['status']=='ok' and not mon['code'] and mon['min_mib']>=1900 and mon['peak_mib']<=1450
        assert all(sha(home/file)==h for file,h in mon['script_sha256'].items())
        assert all(sha(home/(tag+s))==mon[tag+s]for s in ('.json','.log'))
        assert res['threads']==1 and res['pin']==MODELS[k]
        for t,d in res['results'].items():
            src=R/t/k;out=read(src/'output.json')
            assert d['ids']==out['ids'][:32]and d['source']==sha(src/'output.json') and d['states']==sha(src/'observations.npz')
            assert [v['prefix_end']for v in d['predictions']]==[0,6,14,22,30]
            assert all(z['cache_best']==out['best'][z['prefix_end']]and z['cache_rank']==out['rank'][z['prefix_end']]and z['cache_logp']==out['logp'][z['prefix_end']]for z in d['predictions'])
            records.append(dict(t=t,k=k,match=sum(x['cache_best']==x['best']for x in d['predictions']),
             ranks=sum(x['rank']==x['cache_rank']for x in d['predictions']),error=max(abs(x['logp']-x['cache_logp'])for x in d['predictions']),
             relative=max(d[f]['norm_ratio']for f in ('h0','q12','k12','h12','qend','kend','hend','norm'))))
    return records
def test():
    r={};checked={}
    for k in K:
        checked[k]=runs('pilot',k,True)
        for t,h in read(R/'lock.json')['input'].items():
            base=R/t/k;new=B/'runs_pilot'/k/h
            orig,now=[read(p/'output.json')for p in [base,new]]
            assert orig['ids']==now['ids']and orig['offsets']==now['offsets']
            diff={};absmax={}
            with np.load(base/'observations.npz',allow_pickle=False)as x,np.load(new/'observations.npz',allow_pickle=False)as y:
                assert set(x.files)==set(y.files)=={'h0','h12','hend','norm','q12','qend','k12','kend'}
                for name in x.files:
                    a=x[name].astype('f8');b=y[name].astype('f8');delta=b-a
                    diff[name]=float(np.linalg.norm(delta)/np.linalg.norm(a))
                    absmax[name]=float(np.max(np.abs(delta)))
                    del a,b,delta
            matched=sum(u==v for u,v in zip(orig['best'],now['best'],strict=True))
            ranks=sum(u==v for u,v in zip(orig['rank'],now['rank'],strict=True))
            n=len(orig['ids'])
            err=max(abs(u-v)for u,v in zip(orig['logp'],now['logp'],strict=True))
            ok=max(diff.values())<.001 and matched/n>=.99 and err<.02
            r[t+'/'+k]=dict(passed=ok,n=n,best=matched,ranks=ranks,max_logp=err,errors=diff,absolute=absmax)
    return dict(worker=sha(B/'record.py'),test=sha(B/'check_gpu.py'),official=official(),checked=checked,
           report=r,passes=all(v['passed']for v in r.values()))
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]in (['check'],['write'])
    q=test()
    for k,v in q['report'].items():print(k,v['passed'],v['n'],v['best'],v['ranks'],v['max_logp'],max(v['errors'].values()))
    out=B/'calibration.json'
    if sys.argv[1]=='write':put(out,q)
    old=read(out)
    for key,v in q['report'].items():
        for name in v['errors']:
            num=old['report'][key]['errors'][name]
            assert abs(num-v['errors'][name])<1e-12
            v['errors'][name]=num
    assert q==old and q['passes']
