"""Fresh process per model / batch. Reference records never reach the GPU worker."""
from render import L,blob
import sys
sys.path.insert(0,str(L.parent))
from pool import *
ROOT=Path('D:/OpenO1-research/20261224')
def registry(kind):
    if kind=='short':
        v=pilot()
        return v,sha(B/'calibration.json')
    a=L/kind
    charter=read(a/'input.json')
    assert charter['graph']==sha(a/'private.json')and charter['plan']==sha(L/'design.md')
    return {h:(a/'text'/(h+'.txt')).read_bytes().decode()for h in charter['order']},sha(a/'input.json')
def verifyone(p,m,h,chunk):
    r=read(p/'receipt.json')
    assert r['sha']==h and r['model']==m and r['weight']==MODELS[m]['expected_sha256']and r['chunk']==chunk
    assert r['low']>=1536 and r['peak']<=2450 and r['layers']==24 and 1<r['size']<=16384
    assert sorted(r['files'])==['observations.npz','output.json']
    for key in r['files']:assert sha(p/key)==r['files'][key]
    return r
def loc(kind,mode,m):
    return ROOT/'long'/kind/mode/m
def launch(kind,mode,m,tag):
    assert m in ('qwen','dec')and tag.isalnum()
    assert mode in ('main','other','trial')
    assert (kind=='short')==(mode=='trial')
    texts,seal=registry(kind)
    if kind!='short':
        assert read(L/'short_ok.json')['worker']==sha(L/'reader.py')
        if mode=='main' and not tag.startswith('test'):
            assert read(L/'dev'/'long_ok.json')['worker']==sha(L/'reader.py')
    assert (L/'reader.py').read_bytes()==blob()
    assert all(sha_text(v)==h for h,v in texts.items())
    chunk=256 if mode=='other'else 384
    root=loc(kind,mode,m);root.mkdir(parents=True,exist_ok=True)
    selected=sorted(texts)
    if mode=='other'or tag.startswith('test')and kind!='short':
        selected=[read(L/kind/'input.json')['longest']]
    todo=[]
    for h in selected:
        if (root/h).exists():verifyone(root/h,m,h,chunk)
        else:todo.append(h)
    if not todo:return
    # Bound duration, retries only collect missing texts.
    if len(todo)>26:
        for i in range(0,len(todo),26):batch(kind,mode,m,root,tag+'p'+str(i//26),chunk,{h:texts[h]for h in todo[i:i+26]},seal)
    else:batch(kind,mode,m,root,tag,chunk,{h:texts[h]for h in todo},seal)
def batch(kind,mode,m,root,tag,chunk,texts,seal):
    start=free();vram,temp,load=gpu()
    assert start>=3500 and vram>4850 and temp<81 and shutil.disk_usage(ROOT).free>30*(2**30)+len(texts)*600*M,(start,vram,temp,load)
    rec=dict(kind=kind,mode=mode,model=m,start=utc(),source=sha(Path(__file__)),ops=sha(L/'forward.md'),reader=sha(L/'reader.py'),manifest=seal,pin=MODELS[m],inputs=sorted(texts),chunk=chunk)
    log=root/(tag+'.log');p0=root/(tag+'.start.json')
    with tempfile.TemporaryDirectory(dir=ROOT,prefix='long_')as tmp:
        w=Path(tmp);(w/'text').mkdir();(w/'out').mkdir()
        for h,t in texts.items():(w/'text'/(h+'.txt')).write_bytes(t.encode())
        put(w/'model.json',MODELS[m]);shutil.copyfile(L/'reader.py',w/'read.py')
        rec['before']={p.relative_to(w).as_posix():sha(p)for p in w.rglob('*')if p.is_file()}
        assert rec['before']=={**{'text/'+h+'.txt':h for h in texts},'read.py':rec['reader'],'model.json':sha_text(json.dumps(rec['pin'],ensure_ascii=False,indent=1))}
        put(p0,rec)
        rec.update(low=start,peak=0,temp=temp,gpu_min=vram,init=sha(p0))
        env={k:v for k,v in os.environ.items()if k.upper()in ['WINDIR','SYSTEMROOT','USERPROFILE','TEMP','TMP','PATH','LOCALAPPDATA','APPDATA','PROGRAMDATA','HOMEDRIVE','HOMEPATH']}
        env.update({k:'1' for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','RAYON_NUM_THREADS','HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','HF_HUB_DISABLE_TELEMETRY','NUMEXPR_NUM_THREADS','DO_NOT_TRACK')})
        env.update(TOKENIZERS_PARALLELISM='false',CUDA_VISIBLE_DEVICES='0',PYTHONDONTWRITEBYTECODE='1')
        with log.open('xb')as out:
            tic=time.monotonic();next_sample=tic+4
            p=subprocess.Popen([sys.executable,'-I','-B','-X','utf8','-u','read.py',m,str(folder(m)),str(chunk)],env=env,cwd=w,stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS)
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
                    time.sleep(.08)
            finally:
                if p.poll()is None:p.kill()
                rec['rc']=p.wait();rec['time']=time.monotonic()-tic;rec['finish']=utc()
        rec['log']=sha(log);rec['receipts']={}
        assert all(sha(w/f)==h for f,h in rec['before'].items())
        assert sorted(t.name for t in w.iterdir())==['model.json','out','read.py','text']
        for p in (w/'out').iterdir():
            h=p.name;assert h in texts and not p.is_symlink() and not(root/h).exists()
            if (p/'receipt.json').is_file():
                verifyone(p,m,h,chunk);p.rename(root/h);rec['receipts'][h]=sha(root/h/'receipt.json')
            else:p.rename(root/(tag+'-partial-'+h))
        put(root/(tag+'.done.json'),rec)
        print(kind,mode,m,tag,len(rec['receipts']),rec['rc'],rec.get('stopped'),round(rec['time']),round(rec['peak']),round(rec['low']),rec['gpu_min'],rec['temp'],flush=True)
        if rec['rc']or set(rec['receipts'])!=set(texts):raise RuntimeError(log.read_text(encoding='utf8',errors='replace')[-1800:])
if __name__=='__main__':
    assert __debug__ and sys.argv[1]in ('short','dev','test')
    for m in sys.argv[4:]or ('qwen','dec'):launch(*sys.argv[1:3],m,sys.argv[3])
