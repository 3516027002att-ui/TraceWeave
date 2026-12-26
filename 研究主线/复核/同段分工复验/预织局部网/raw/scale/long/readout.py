"""File-isolated raw proposals for long articles, verified before scoring."""
from run import *
NAMES=('qwen','dec')
def proofs(kind,m,full=False):
    r=loc(kind,'main',m);inv=L/kind/'input.json'
    rows={};files={}
    for f in sorted(r.glob('*.done.json')):
        a=read(f);tag=f.name.split('.')[0];b=read(r/(tag+'.start.json'))
        assert a['init']==sha(r/(tag+'.start.json'))and all(a[k]==v for k,v in b.items())
        assert a['log']==sha(r/(tag+'.log'))and a['pin']==MODELS[m]and (a['kind'],a['mode'],a['model'],a['chunk'])==(kind,'main',m,384)
        assert a['manifest']==sha(inv)and a['reader']==sha(L/'reader.py')and a['source']==sha(L/'run.py')and a['ops']==sha(L/'forward.md')
        assert a['before']=={**{'text/'+k+'.txt':k for k in a['inputs']},'read.py':a['reader'],'model.json':sha_text(json.dumps(a['pin'],ensure_ascii=False,indent=1))}
        if a['rc']==0:assert not a.get('stopped')and sorted(a['receipts'])==a['inputs']and a['low']>=1950 and a['peak']<=2450 and a['temp']<86 and a['gpu_min']>=1300
        for h,z in a['receipts'].items():
            p=r/h;assert h not in rows and sha(p/'receipt.json')==z
            a1=verifyone(p,m,h,384)if full else read(p/'receipt.json')
            assert a1['sha']==h==sha(L/kind/'text'/(h+'.txt'))
            rows[h]=a1
        files[f.name]=sha(f)
    assert sorted(rows)==read(inv)['order']and read(inv)['graph']==sha(L/kind/'private.json')
    return rows,files
def pin():
    return {k:sha(L/k)for k in ('reader.py','run.py','build.py','propose.py','readout.py','score.py','design.md','probe.md','forward.md','short_ok.json','dev/long_ok.json')}
def launch(kind,m,tag):
    assert m in NAMES and tag.isalnum()
    assert read(L/'methods.json')['files']==pin()
    d=L/kind/'reads'/m;d.mkdir(parents=True,exist_ok=True)
    rr,logs=proofs(kind,m)
    expected=sorted(h for h in rr if not (d/(h+'.json')).exists())
    if not expected:return
    assert free()>2650 and shutil.disk_usage(ROOT).free>29*2**30
    t=folder(m)/'tokenizer.json';assert sha(t)==MODELS[m]['tokenizer']
    with tempfile.TemporaryDirectory(dir=ROOT,prefix='read_')as tmp:
        w=Path(tmp);(w/'out').mkdir();(w/'data').mkdir()
        shutil.copyfile(t,w/'tokenizer.json');shutil.copyfile(L/'propose.py',w/'propose.py')
        assert sha(w/'propose.py')==sha(L/'propose.py')and sha(w/'tokenizer.json')==sha(t)
        for h in expected:
            a=w/'data'/h;a.mkdir()
            shutil.copyfile(L/kind/'text'/(h+'.txt'),a/'input.txt')
            for name,check in rr[h]['files'].items():
                # Read-only process. Temp hard links to the two sealed data files avoid duplicate storage.
                source=loc(kind,'main',m)/h/name
                assert name in ('output.json','observations.npz') and sha(source)==check
                os.link(source,a/name)
            assert sorted(p.name for p in a.iterdir())==['input.txt','observations.npz','output.json']
        assert sorted(p.name for p in w.iterdir())==['data','out','propose.py','tokenizer.json']
        p0=d/(tag+'.start.json');lf=d/(tag+'.log')
        put(p0,dict(kind=kind,model=m,inputs={h:rr[h]['files']for h in expected},worker=sha(w/'propose.py'),tokenizer=sha(t),methods=sha(L/'methods.json'),logs=logs,start=utc()))
        env={k:v for k,v in os.environ.items()if k.upper()in ('WINDIR','SYSTEMROOT','TEMP','TMP')}
        env.update({k:'1'for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','RAYON_NUM_THREADS')})
        env.update(PYTHONDONTWRITEBYTECODE='1',CUDA_VISIBLE_DEVICES='',TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1')
        tic=time.monotonic();lo=free();peak=0;reason=None
        with lf.open('xb')as out:
            child=subprocess.Popen([sys.executable,'-I','-B','-X','utf8','-u','propose.py'],cwd=w,env=env,stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS)
            handle=psutil.Process(child.pid)
            try:
                while child.poll()is None:
                    lo=min(lo,free())
                    try:peak=max(peak,handle.memory_info().peak_wset/M)
                    except psutil.NoSuchProcess:break
                    reason='ram'if lo<1900 or peak>1280 else 'time'if time.monotonic()-tic>1800 else None
                    if reason:break
                    time.sleep(.03)
            finally:
                if child.poll()is None:child.kill()
                rc=child.wait()
        done={}
        for f in (w/'out').iterdir():
            assert f.stem in expected and not f.is_symlink()
            try:assert read(f)['hash']==f.stem
            except Exception:
                shutil.copyfile(f,d/(tag+'-partial-'+f.name));continue
            assert not (d/f.name).exists();shutil.copyfile(f,d/f.name)
            assert sha(f)==sha(d/f.name)
            done[f.stem]=sha(f)
        put(d/(tag+'.done.json'),dict(start=sha(p0),log=sha(lf),exit=rc,reason=reason,seconds=time.monotonic()-tic,low=lo,peak=peak,results=done,end=utc()))
        print(m,len(done),rc,reason,round(lo),round(peak),round(time.monotonic()-tic),flush=True)
        if rc or sorted(done)!=expected:raise RuntimeError(lf.read_text(encoding='utf8',errors='replace')[-1500:])
def verify(kind,write=False,full=False):
    assert read(L/'methods.json')['files']==pin()
    out={}
    for m in NAMES:
        rr,logs=proofs(kind,m,full)
        d=L/kind/'reads'/m;ok={}
        for f in d.glob('*.done.json'):
            z=read(f);tag=f.name.split('.')[0]
            a=read(d/(tag+'.start.json'))
            assert z['start']==sha(d/(tag+'.start.json')) and z['log']==sha(d/(tag+'.log'))
            assert a['logs']==logs and a['methods']==sha(L/'methods.json')and a['worker']==sha(L/'propose.py') and a['tokenizer']==MODELS[m]['tokenizer']
            assert a['inputs']=={h:rr[h]['files']for h in a['inputs']}
            if not z['exit']:assert z['low']>=1900 and z['peak']<=1280 and set(z['results'])==set(a['inputs'])
            for h,t in z['results'].items():
                assert h not in ok and h in rr and sha(d/(h+'.json'))==t
                ok[h]=t
        assert set(ok)==set(rr)
        out[m]=dict(observations=logs,readout=ok)
    item=dict(pin=sha(L/'methods.json'),input=sha(L/kind/'input.json'),out=out)
    dst=L/kind/'complete.json'
    if write:put(dst,item)
    assert read(dst)==item
    print(kind,'verified',sha(dst),len(rr))
if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='freeze':
        put(L/'methods.json',dict(utc=utc(),files=pin()))
    elif sys.argv[1]=='run':
        for m in NAMES:launch(sys.argv[2],m,sys.argv[3])
        verify(sys.argv[2],True)
    elif sys.argv[1]in ('check','full'):verify(sys.argv[2],False,sys.argv[1]=='full')
    else:raise ValueError()
