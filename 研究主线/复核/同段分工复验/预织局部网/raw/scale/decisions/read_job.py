"""Isolated raw proposal collection. Address and sign references remain outside worker."""
from collect_states import *
def hashes():
    return {p:sha(G/p)for p in ('design.md','sample.md','reference.py','collect_states.py','methods.md','propose.py','read_job.py','metrics.py','dev/plan.json','dev/states.json','source_lock.json')}
def lock():
    assert read(G/'freeze.json')['files']==hashes()
def one(kind,m,tag):
    assert tag.isalnum()
    if kind=='test':lock()
    f=G/kind/'blind'/m;f.mkdir(exist_ok=True,parents=True)
    if (f/'seal.json').exists():verify(kind,m);return
    rec,logs=verified(kind,m,True)
    assert free()>=2800 and shutil.disk_usage(ROOT).free>22*2**30
    tok=folder(m)/'tokenizer.json';assert sha(tok)==MODELS[m]['tokenizer']
    target=f/tag;target.mkdir()
    with tempfile.TemporaryDirectory(dir=ROOT,prefix='blind_')as wd:
        t=Path(wd);(t/'data').mkdir();(t/'out').mkdir()
        shutil.copyfile(tok,t/'tokenizer.json');shutil.copyfile(G/'propose.py',t/'propose.py')
        files={}
        for h,r in rec.items():
            d=t/'data'/h;d.mkdir()
            shutil.copyfile(G/kind/'text'/(h+'.txt'),d/'input.txt')
            for filename in r['files']:os.link(run_dir(kind,m)/h/filename,d/filename)
            files[h]={p.name:sha(p)for p in d.iterdir()}
            assert files[h]==dict(r['files'],**{'input.txt':h})
        assert sorted(p.name for p in t.iterdir())==['data','out','propose.py','tokenizer.json']
        assert sha(t/'propose.py')==sha(G/'propose.py')and sha(t/'tokenizer.json')==sha(tok)
        mode='bloom'if m=='bloom'else 'standard'
        put(target/'start.json',dict(start=utc(),kind=kind,model=m,pins=hashes(),worker=sha(t/'propose.py'),mode=mode,tokenizer=sha(tok),
             inputs=files,logs=logs,state=sha(G/kind/'states.json')))
        env={k:v for k,v in os.environ.items()if k.upper()in ('WINDIR','SYSTEMROOT','TEMP','TMP','PATH','LOCALAPPDATA','USERPROFILE')}
        env.update({k:'1'for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','RAYON_NUM_THREADS','HF_HUB_OFFLINE','NUMEXPR_NUM_THREADS')})
        env.update(PYTHONDONTWRITEBYTECODE='1',TOKENIZERS_PARALLELISM='false',CUDA_VISIBLE_DEVICES='')
        tic=time.monotonic();lo=free();peak=0;reason=None
        with (target/'run.log').open('xb')as out:
            p=subprocess.Popen([sys.executable,'-I','-B','-X','utf8','-u','propose.py',mode],cwd=wd,env=env,stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS)
            child=psutil.Process(p.pid)
            try:
                while p.poll()is None:
                    lo=min(free(),lo)
                    try:peak=max(peak,child.memory_info().peak_wset/M)
                    except psutil.NoSuchProcess:break
                    reason='memory'if lo<1900 or peak>980 else 'duration'if time.monotonic()-tic>800 else None
                    if reason:break
                    time.sleep(.05)
            finally:
                if p.poll()is None:p.kill()
                rc=p.wait()
        outputs={}
        for path in sorted((t/'out').iterdir()):
            assert not path.is_symlink() and path.stem in rec and path.suffix=='.json'
            shutil.copyfile(path,target/path.name)
            outputs[path.stem]=sha(target/path.name)
        assert all(sha(t/'data'/h/v)==dg for h,x in files.items()for v,dg in x.items())
        payload=dict(start=sha(target/'start.json'),log=sha(target/'run.log'),rc=rc,stop=reason,peak=peak,low=lo,time=time.monotonic()-tic,outputs=outputs,finish=utc())
        put(target/'done.json',payload)
        print(m,kind,len(outputs),rc,round(lo),round(peak),reason,flush=True)
        if rc or reason:raise RuntimeError((target/'run.log').read_text(encoding='utf8',errors='replace')[-1200:])
        assert set(outputs)==set(files)
        put(f/'seal.json',dict(tag=tag,receipt=sha(target/'done.json')))
    verify(kind,m)
def verify(kind,m):
    f=G/kind/'blind'/m
    mark=read(f/'seal.json');work=f/mark['tag']
    assert sha(work/'done.json')==mark['receipt']
    d=read(work/'done.json');start=read(work/'start.json')
    assert d['start']==sha(work/'start.json')and d['log']==sha(work/'run.log')
    assert d['low']>=1900 and d['peak']<=980 and not d['rc']and not d['stop']
    assert start['pins']==hashes()and start['worker']==sha(G/'propose.py')and start['model']==m
    assert start['tokenizer']==MODELS[m]['tokenizer']and start['state']==sha(G/kind/'states.json')and start['kind']==kind
    x,logs=verified(kind,m)
    assert start['logs']==logs and start['inputs']=={h:dict(r['files'],**{'input.txt':h})for h,r in x.items()}
    assert set(d['outputs'])==set(x)
    for h,dg in d['outputs'].items():
        p=work/(h+'.json');assert sha(p)==dg and read(p)['sha']==h
    return work
if __name__=='__main__':
    assert __debug__
    if sys.argv[1:] == ['lock']:put(G/'freeze.json',dict(utc=utc(),files=hashes()))
    else:
        task,kind=sys.argv[1:3];assert kind in ('dev','test')
        if kind=='test':lock()
        seal(kind,False)
        for m in K:
            if task=='run':one(kind,m,sys.argv[3])
            elif task=='check':verify(kind,m)
            else:raise ValueError()
