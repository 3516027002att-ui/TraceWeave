"""Serial worker supervisor. Refuse repeat attempts. Bounded, offline and CPU only."""
from pathlib import Path
from datetime import datetime,timezone
import os,json,time,subprocess,sys,hashlib,psutil
assert __debug__
B=Path(__file__).resolve().parent
M=2**20
now=lambda:datetime.now(timezone.utc).isoformat()
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,rec):
    with p.open('x',encoding='utf8') as f:json.dump(rec,f,indent=2,ensure_ascii=False)
def main(k):
    seal=sha(B/'seal.json')
    for p,h in json.loads((B/'seal.json').read_bytes())['pins']['files'].items():
        if p.endswith(('/guard.py','/engine.py')):assert sha(B/Path(p).name)==h
    name=lambda suffix:B/(k+'.'+suffix)
    if name('start.json').exists():
        assert (name('guard.json').is_file() and json.loads(name('guard.json').read_bytes())['status']=='ok'),k+' already attempted'
        return
    assert not any(name(f).exists() for f in ('json','input.json','log','states.npz','guard.json'))
    cpu=psutil.cpu_percent(.25)
    free=psutil.virtual_memory().available/M
    base=dict(key=k,when=now(),seal=seal,start_free=free,cpu_percent=cpu)
    if free<2350:
        write(name('low-'+str(time.time_ns())+'.json'),base)
        raise SystemExit(f'{k}: free={free} MiB, no launch')
    write(name('start.json'),base)
    start=time.monotonic()
    stats=dict(**base,peak=0,min_free=free,samples=0)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',
             OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',
             RAYON_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',BLIS_NUM_THREADS='1',
             HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
    with name('log').open('xb') as out:
        p=subprocess.Popen([sys.executable,'-B','-X','utf8',str(B/'engine.py'),'worker',k],cwd=B,
                           stdout=out,stderr=subprocess.STDOUT,env=env,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        proc=psutil.Process(p.pid)
        status='ok'
        try:
            while p.poll() is None:
                try:info=proc.memory_info()
                except psutil.NoSuchProcess:break
                stats['samples']+=1
                stats['peak']=max(stats['peak'],info.rss/M,getattr(info,'peak_wset',0)/M)
                stats['min_free']=min(stats['min_free'],psutil.virtual_memory().available/M)
                if time.monotonic()-start>300:status='timeout'
                if stats['min_free']<1750:status='low_memory'
                if stats['peak']>850:status='peak'
                if status!='ok':break
                time.sleep(.05)
        finally:
            if p.poll() is None:p.kill()
            rc=p.wait()
    if time.monotonic()-start>300:status='timeout'
    files={a.name:sha(a) for a in map(name,['json','input.json','states.npz','log','start.json']) if a.is_file()}
    if status=='ok' and (rc or len(files)!=5):status='failed'
    stats.update(files=files,status=status,seconds=time.monotonic()-start,exit=rc,finish=now())
    write(name('guard.json'),stats)
    print(k,status,stats['seconds'],stats['peak'],stats['min_free'],flush=True)
    if status!='ok':raise SystemExit(1)
if __name__=='__main__':
    if not __debug__:raise SystemExit('保留断言')
    assert len(sys.argv)==1
    for k in ('qwen','dec','bloom','smol'):main(k)
