"""Fixed, serial, file-isolated forward pass and reader. No access to private graph from children."""
from ref import B,N,C,K,read,write,sha,docs,utc
import os,sys,hashlib,time,shutil,tempfile,subprocess,psutil
from pathlib import Path
assert __debug__
O=N.parent/'原位续接'
R=B/'lock.json'
MODELS=read(N/'seal.json')['pins']['models']
T=('w01','w19')
M=2**20
def base(k):
    return (Path.home()/'.cache/huggingface/hub'if k=='dec'else Path('D:/model/OpenO1'))/MODELS[k]['snapshot']
def pins():
    paths=[B/f for f in ('plan.md','ref.py','private.json','observe.py','launch.py','propose.py','score.py')]
    paths.extend([O/'runner.py',O/'four_readers.py',N/'seal.json',C/'seal.json',*[C/(k+'.guard.json')for k in K]])
    assert sha(N/'seal.json')=='5794ff56b43433ac618b87327990a6087d1ee3b9c8bc715965d2d18fba750406'
    assert sha(O/'runner.py')=='dd90bb0e780d9d98b48a053cf77c047cec91b23781bcf6f53b979fedaf4ff563'
    assert sha(O/'four_readers.py')=='7ec0ddc444a6e9e0ad783b55a4ff33bcb0d1dbbe12409b33c75efc2b8a6193e3'
    for k in K:
        g=read(C/(k+'.guard.json'))
        assert g['status']=='ok' and g['seal']==sha(C/'seal.json')
        assert sha(base(k)/'config.json')==MODELS[k]['config']
        assert sha(base(k)/'tokenizer.json')==MODELS[k]['tokenizer']
    return {p.relative_to(N.parent).as_posix():sha(p)for p in paths}
def sig(s):return hashlib.sha256(s).hexdigest()
def amount():return psutil.virtual_memory().available/M
def init(d):
    assert not R.exists() and not any((B/x).exists() for x in T)
    versions={}
    import importlib.metadata as md
    for name in ('numpy','tokenizers','threadpoolctl','psutil'):versions[name]=md.version(name)
    from ref import private
    assert private()==read(B/'private.json')
    write(R,dict(time=utc(),pins=pins(),input={k:sig(v['text'].encode())for k,v in d.items()},versions=versions))
    print(sha(R))
def add(work,p):
    assert p.is_file() and not p.is_symlink()
    with (work/p.name).open('xb') as w,p.open('rb') as f:shutil.copyfileobj(f,w)
    assert sha(work/p.name)==sha(p)
def setup(t,k,stage,dst,w,raw):
    with (w/'input.txt').open('xb')as f:f.write(raw)
    assert sig(raw)==read(R)['input'][t]
    if stage=='read':
        for name in ('observations.npz','output.json'):add(w,dst/name)
        add(w,B/'propose.py')
        return ['propose.py',str(int(k=='bloom'))],['scores.json']
    for name in ('four_readers.py','runner.py'):add(w,O/name)
    add(w,B/'observe.py')
    if t=='w01':
        import numpy as np
        g=read(C/(k+'.guard.json'))
        for name,h in g['files'].items():assert sha(C/name)==h
        with np.load(C/(k+'.states.npz'),allow_pickle=False)as f,(w/'start.npz').open('xb')as stream:
            np.savez(stream,**{n:f[n]for n in ('ids','pos','parent','h0','h12','q12','k12')})
    return ['observe.py',k,str(base(k))],['observations.npz','output.json','meta.json']
def do(t,k,stage,raw):
    path=B/t/k
    path.mkdir(exist_ok=True,parents=True)
    receipt=path/(stage+'.json')
    start=path/(stage+'.start.json')
    if receipt.exists():
        assert verify(t,k,stage,raw)['status']=='ok'
        return
    assert not start.exists(),str(start)
    if amount()<2350:raise SystemExit('low memory before '+t+' '+k)
    if stage=='read':verify(t,k,'observe',raw)
    with tempfile.TemporaryDirectory(prefix='plain_')as temp:
        w=Path(temp)
        args,outputs=setup(t,k,stage,path,w,raw)
        inputs={p.name:sha(p) for p in w.iterdir()}
        env={k:v for k,v in os.environ.items()if k.upper()in ('SYSTEMROOT','WINDIR','TEMP','TMP')}
        env.update({name:'1'for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','RAYON_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS')})
        env.update(TOKENIZERS_PARALLELISM='false',CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
        flags=getattr(subprocess,'CREATE_NO_WINDOW',0)|getattr(subprocess,'BELOW_NORMAL_PRIORITY_CLASS',0)
        low=amount()
        if low<2350:raise SystemExit('start deferred')
        write(start,dict(utc=utc(),job=[t,k,stage],lock=sha(R),inputs=inputs,workers=1,available=low))
        tic=time.monotonic();peak=0;status='ok'
        log=path/(stage+'.log')
        with log.open('xb')as out:
            g=subprocess.Popen([sys.executable,'-I','-B','-X','utf8',*args],cwd=w,env=env,stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,creationflags=flags)
            h=psutil.Process(g.pid)
            try:
                while g.poll()is None:
                    try:peak=max(peak,h.memory_info().peak_wset/M)
                    except psutil.NoSuchProcess:break
                    low=min(low,amount())
                    if low<1750:status='low'
                    if peak>850:status='peak'
                    if time.monotonic()-tic>300:status='time'
                    if status!='ok':break
                    time.sleep(.05)
            finally:
                if g.poll()is None:g.kill()
                rc=g.wait()
        seconds=time.monotonic()-tic
        if rc and status=='ok':status='exit'
        if seconds>300:status='time'
        assert all(sha(w/q)==v for q,v in inputs.items())
        names=sorted({p.name for p in w.iterdir()}-set(inputs))
        if names!=sorted(outputs) and status=='ok':status='files'
        for name in outputs:
            if (w/name).is_file():add(path,w/name)
        stored={name:sha(path/name) for name in outputs if (path/name).exists()}
        write(receipt,dict(finish=utc(),status=status,exit=rc,manifest=sha(start),log=sha(log),files=stored,
              other=sorted(set(names)-set(outputs)),min_free=low,peak=peak,seconds=seconds))
        print(t,k,stage,status,round(seconds,2),round(peak,2),round(low),flush=True)
        if status!='ok':raise RuntimeError(log.read_text(encoding='utf8',errors='replace')[-1150:])
        verify(t,k,stage,raw)
def verify(t,k,stage,raw):
    path=B/t/k
    r=read(path/(stage+'.json'));start=path/(stage+'.start.json')
    a=read(start);i=a['inputs']
    assert r['status']=='ok' and r['exit']==0 and not r['other'] and r['seconds']<=300
    assert r['manifest']==sha(start) and r['log']==sha(path/(stage+'.log'))
    assert a['available']>=2350 and r['min_free']>=1750 and r['peak']<=850
    assert a['lock']==sha(R)and a['job']==[t,k,stage] and a['workers']==1
    assert i['input.txt']==sig(raw)==read(R)['input'][t]
    if stage=='observe':
        assert set(i)=={'input.txt','runner.py','four_readers.py','observe.py'}|({'start.npz'}if t=='w01'else set())
        assert i['observe.py']==sha(B/'observe.py')and all(i[n]==sha(O/n)for n in ['runner.py','four_readers.py'])
        assert set(r['files'])=={'meta.json','observations.npz','output.json'}
        meta=read(path/'meta.json')
        assert meta['resume_sha']==i.get('start.npz') and meta['input_sha']==i['input.txt']and meta['weight']==MODELS[k]['expected_sha256']
        assert meta['start']==(12 if t=='w01'else 0) and meta['final']==(32 if k=='smol'else 24)
        assert 0<meta['size']<=1600 and set(meta['threads'])=={1}and meta['peak']<=850 and meta['min_free']>=1750 and meta['elapsed']<=300
    else:
        assert set(i)=={'input.txt','observations.npz','output.json','propose.py'}
        assert i['propose.py']==sha(B/'propose.py')and all(i[n]==sha(path/n) for n in ('output.json','observations.npz'))
        assert set(r['files'])=={'scores.json'}
    for name,h in r['files'].items():assert sha(path/name)==h
    return r
def check():
    obs=docs()
    assert read(R)['pins']==pins()
    for t in T:
        for k in K:
            for stage in ('observe','read'):verify(t,k,stage,obs[t]['text'].encode())
    print('PASS isolated jobs',sha(R))
if __name__=='__main__':
    assert sys.argv[1:]in (['seal'],['run'],['check'])
    d=docs()
    if sys.argv[1]=='seal':init(d)
    elif sys.argv[1]=='check':check()
    else:
        assert read(R)['pins']==pins()
        for t in T:
            for key in K:
                do(t,key,'observe',d[t]['text'].encode())
                do(t,key,'read',d[t]['text'].encode())
        check()
