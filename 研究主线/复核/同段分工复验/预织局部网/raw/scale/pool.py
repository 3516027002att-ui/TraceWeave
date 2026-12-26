"""Bounded batch launcher. All keys and article provenance stay outside the model process."""
from corpus import *
import shutil,subprocess,tempfile,psutil,datetime
M=2**20
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def free():return psutil.virtual_memory().available/M
def gpu():
    s=subprocess.check_output(['nvidia-smi','--query-gpu=memory.free,temperature.gpu,utilization.gpu','--format=csv,noheader,nounits'],timeout=10,creationflags=subprocess.CREATE_NO_WINDOW)
    return list(map(int,s.decode().strip().split(',')))
def pilot():
    sys.path.insert(0,str(R))
    import ref as old
    return {sha_text(v['text']):v['text']for v in old.docs().values()}
def surface(group):
    if group=='pilot':return pilot()
    if group=='base':p=B
    else:
        assert group=='extra'
        p=B/'extra'
    index=read(p/'inventory.json')
    assert sha(p/'researcher.json')==index['graph'] and sha(p/'design.md')==index['plan']
    return {k:(p/'text'/(k+'.txt')).read_bytes().decode('utf8')for k in index['order']}
def check_receipt(directory,m,key):
    v=read(directory/'receipt.json')
    assert (v['model'],v['sha'],v['weight'])==(m,key,MODELS[m]['expected_sha256'])
    assert v['low']>=1536 and v['peak']<=2450 and 0<v['size']<=2048 and v['layers']==(32 if m=='smol'else 24)
    assert set(v['files'])=={'output.json','observations.npz'}
    for f,h in v['files'].items():assert sha(directory/f)==h
    return v
def run(group,m,label):
    assert m in K and label.isalnum()
    base=B/('runs_'+group)/m
    base.mkdir(parents=True,exist_ok=True)
    samples=surface(group)
    assert all(sha_text(v)==u for u,v in samples.items())
    pending={}
    for u,v in samples.items():
        if (base/u).is_dir():check_receipt(base/u,m,u)
        else:pending[u]=v
    if not pending:return
    if group!='pilot':
        done=read(B/'calibration.json')
        assert done['worker']==sha(B/'record.py') and done['passes']
    start=free();vram,temp,load=gpu()
    assert start>=3500 and vram>4850 and temp<81 and shutil.disk_usage(B).free>(18*1024+len(pending)*100)*M,(start,vram,temp,load)
    prefix=base/label
    rec=dict(group=group,model=m,start=utc(),start_free=start,low=start,peak=0,temp=temp,gpu_min=vram,
             worker=sha(B/'record.py'),ops=sha(B/'operations.md'),launcher=sha(B/'pool.py'),pin=MODELS[m],inputs=sorted(pending))
    with tempfile.TemporaryDirectory(prefix='causal_')as tmp:
        w=Path(tmp);(w/'text').mkdir();(w/'out').mkdir()
        for h,s in pending.items():(w/'text'/(h+'.txt')).write_bytes(s.encode())
        put(w/'model.json',MODELS[m]);shutil.copyfile(B/'record.py',w/'record.py')
        rec['before']={p.relative_to(w).as_posix():sha(p)for p in w.rglob('*')if p.is_file()}
        put(prefix.with_suffix('.start.json'),rec)
        env={k:v for k,v in os.environ.items()if k.upper()in ['WINDIR','SYSTEMROOT','USERPROFILE','TEMP','TMP','PATH','LOCALAPPDATA','APPDATA','PROGRAMDATA','HOMEDRIVE','HOMEPATH']}
        env.update({k:'1' for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','RAYON_NUM_THREADS','HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','HF_HUB_DISABLE_TELEMETRY','NUMEXPR_NUM_THREADS','DO_NOT_TRACK')})
        env.update(TOKENIZERS_PARALLELISM='false',CUDA_VISIBLE_DEVICES='0',PYTHONDONTWRITEBYTECODE='1')
        with prefix.with_suffix('.log').open('xb')as out:
            tic=time.monotonic();next_sample=tic+4
            p=subprocess.Popen([sys.executable,'-I','-B','-X','utf8','-u','record.py',m,str(folder(m))],env=env,cwd=w,stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS)
            child=psutil.Process(p.pid)
            try:
                while p.poll()is None:
                    rec['low']=min(rec['low'],free())
                    try:rec['peak']=max(rec['peak'],child.memory_info().peak_wset/M)
                    except psutil.NoSuchProcess:break
                    if time.monotonic()>next_sample:
                        v,te,_=gpu();rec['temp']=max(rec['temp'],te);rec['gpu_min']=min(rec['gpu_min'],v);next_sample=time.monotonic()+4
                    reason=('memory'if rec['low']<1950 or rec['peak']>2450 else 'GPU'if rec['temp']>=86 or rec['gpu_min']<1300 else 'timeout'if time.monotonic()-tic>1500 else None)
                    if reason:rec['stopped']=reason;break
                    time.sleep(.085)
            finally:
                if p.poll()is None:p.kill()
                rec['rc']=p.wait();rec['time']=time.monotonic()-tic;rec['finish']=utc()
        rec['log']=sha(prefix.with_suffix('.log'))
        assert all(sha(w/f)==h for f,h in rec['before'].items())
        assert all(path.name in ['out','text','model.json','record.py']for path in w.iterdir())
        rec['receipts']={}
        for dest in (w/'out').iterdir():
            assert dest.name in pending and not dest.is_symlink() and not (base/dest.name).exists()
            ok=(dest/'receipt.json').is_file()
            if ok:check_receipt(dest,m,dest.name)
            name=dest.name if ok else label+'-incomplete-'+dest.name
            dest.rename(base/name)
            if ok:rec['receipts'][name]=sha(base/name/'receipt.json')
        put(prefix.with_suffix('.done.json'),rec)
        print(m,group,len(rec['receipts']),rec['rc'],rec.get('stopped'),round(rec['time']),round(rec['peak']),round(rec['low']),rec['gpu_min'],rec['temp'],flush=True)
        if rec['rc'] or set(rec['receipts'])!=set(pending):raise RuntimeError(prefix.with_suffix('.log').read_text(encoding='utf8',errors='replace')[-1500:])
if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('pilot','base','extra') and len(sys.argv)>=4
    for m in sys.argv[3:]:run(sys.argv[1],m,sys.argv[2])
