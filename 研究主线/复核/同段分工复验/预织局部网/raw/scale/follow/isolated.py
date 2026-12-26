"""Run CPU extractors on text plus sealed observations. No graph, XML, DOI or experiment key in worker."""
from observations import *
import subprocess,tempfile,time
def launch(out,tag,cache,code,inputs,files,main,args,expected,pin,secs=2100):
    assert tag.isalnum()and (not(out/'seal.json').exists())
    dest=out/tag;dest.mkdir(parents=True)
    assert pool.free()>3050 and shutil.disk_usage(cache).free>20*2**30
    with tempfile.TemporaryDirectory(dir=cache,prefix='blind_')as wd:
        t=Path(wd);(t/'out').mkdir();record={}
        def install(src,n,h):
            target=t/n;target.parent.mkdir(parents=True,exist_ok=True)
            if src.drive.lower()==target.drive.lower() and src.stat().st_size>1e6:os.link(src,target)
            else:shutil.copyfile(src,target)
            assert not target.is_symlink()and sha(target)==h
            record[n]=h
        for n,src in code.items():install(src,n,sha(src))
        for n,src in inputs.items():install(src,n,sha(src))
        for n,(src,h)in files.items():install(src,n,h)
        assert {q.relative_to(t).as_posix()for q in t.rglob('*')if q.is_file()}==set(record)
        put(dest/'start.json',dict(pin=pin,inputs=record,utc=now(),entry=main,args=args))
        env={k:v for k,v in os.environ.items()if k.upper()in ('WINDIR','SYSTEMROOT','TEMP','TMP','PATH','LOCALAPPDATA','USERPROFILE')}
        env.update({k:'1'for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','RAYON_NUM_THREADS','HF_HUB_OFFLINE')})
        env.update(PYTHONDONTWRITEBYTECODE='1',CUDA_VISIBLE_DEVICES='',TOKENIZERS_PARALLELISM='false')
        start=time.monotonic();lo=pool.free();peak=0;reason=None
        with (dest/'run.log').open('xb')as outlog:
            p=subprocess.Popen([sys.executable,'-I','-B','-X','utf8','-u',main,*args],cwd=wd,env=env,stdin=subprocess.DEVNULL,stdout=outlog,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS)
            child=psutil.Process(p.pid)
            try:
                while p.poll()is None:
                    lo=min(lo,pool.free())
                    try:peak=max(peak,child.memory_info().peak_wset/2**20)
                    except psutil.NoSuchProcess:break
                    reason='memory'if lo<1950 or peak>1450 else 'time'if time.monotonic()-start>secs else None
                    if reason:break
                    time.sleep(.04)
            finally:
                if p.poll()is None:p.kill()
                rc=p.wait()
        took=time.monotonic()-start
        assert all(sha(t/n)==h for n,h in record.items())
        assert {q.relative_to(t).as_posix()for q in t.rglob('*')if q.is_file() and q.parent!=t/'out'}==set(record)
        outputs={}
        for f in (t/'out').iterdir():
            assert f.name in expected and not f.is_symlink()
            shutil.copyfile(f,dest/f.name);outputs[f.name]=sha(dest/f.name)
        data=dict(start=sha(dest/'start.json'),log=sha(dest/'run.log'),utc=now(),rc=rc,stop=reason,seconds=took,low=lo,peak=peak,outputs=outputs)
        put(dest/'done.json',data)
        print(out.name,rc,reason,len(outputs),round(lo),round(peak),round(took),flush=True)
        if set(outputs)!=expected or rc or reason:raise RuntimeError((dest/'run.log').read_text(encoding='utf8',errors='replace')[-1200:])
        put(out/'seal.json',dict(tag=tag,receipt=sha(dest/'done.json')))
def verify(out,code,inputs,files,main,args,expected,pin):
    s=read(out/'seal.json');dest=out/s['tag']
    assert s['receipt']==sha(dest/'done.json')
    d=read(dest/'done.json');a=read(dest/'start.json')
    assert d['start']==sha(dest/'start.json')and d['log']==sha(dest/'run.log')
    assert not d['rc']and not d['stop']and d['peak']<=1450 and d['low']>=1950
    assert a['pin']==pin and a['entry']==main and a['args']==args
    assert a['inputs']=={**{k:sha(t)for k,t in {**code,**inputs}.items()},**{k:h for k,(src,h)in files.items()}}
    assert all(sha(f)==h for f,h in files.values())
    assert set(d['outputs'])==expected
    for n,h in d['outputs'].items():assert sha(dest/n)==h
    return dest
