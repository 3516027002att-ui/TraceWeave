"""Lock the rules, use blind source data, and freeze all outputs before reference scoring."""
from run_hold import *
from pathlib import Path
def pins():
    return {k:sha(A/k)for k in ('numeric.md','method.md','features.md','ranker.py','rank_job.py','test_scores.py','no_peek.json','no_peek.py','addresses.py','run_hold.py','numeric/input.json')}
def checkpins():
    assert read(A/'features.json')['files']==pins()
    assert read(A/'no_peek.json')['worker']==sha(A/'ranker.py')
def origin_set(m,kind):
    group='new'if kind=='train'else 'hold'
    root=B if group=='new'else ROOT
    stream=read(B/'new/complete.json')['read'][m]if kind=='train'else read(P/'complete.json')['models'][m]['results']
    loc=B/'new/text' if kind=='train'else P/'text'
    notes={}
    for h,tok in sorted(stream.items()):
        v=root/('runs_'+group)/m/h;u=root/('reads_'+group)/m/h
        tr=read(v/'receipt.json')
        assert sha(u/'read.json')==tok and tr['sha']==h and tr['model']==m
        files={'input.txt':loc/(h+'.txt'),'output.json':v/'output.json','read.json':u/'read.json','read.npz':u/'read.npz'}
        checks={'input.txt':h,'output.json':tr['files']['output.json'],'read.json':tok,'read.npz':read(u/'read.json')['sha']}
        notes[h]=(files,checks)
    return notes
def launch(m,tag):
    checkpins()
    assert m in Q and tag.isalnum()
    folder=P/'blind'/m;folder.mkdir(parents=True,exist_ok=True)
    if (folder/'seal.json').is_file():verify(m);return
    assert free()>2800 and shutil.disk_usage(ROOT).free>23*2**30
    target=folder/tag;target.mkdir()
    with tempfile.TemporaryDirectory(dir=ROOT,prefix='links_')as tmp:
        w=Path(tmp);(w/'out').mkdir();shutil.copyfile(A/'ranker.py',w/'ranker.py')
        info={}
        for kind in ['train','test']:
            items=origin_set(m,kind);info[kind]={}
            for h,(files,checks)in items.items():
                q=w/kind/h;q.mkdir(parents=True)
                for name,f in files.items():
                    shutil.copyfile(f,q/name)
                    assert sha(q/name)==checks[name]
                info[kind][h]=checks
        assert not set(info['train'])&set(info['test'])
        assert sorted(p.name for p in w.iterdir())==['out','ranker.py','test','train']
        assert sha(w/'ranker.py')==sha(A/'ranker.py')
        put(target/'start.json',dict(inputs=info,utc=utc(),m=m,pin=sha(A/'features.json')))
        env={k:v for k,v in os.environ.items()if k.upper()in ('WINDIR','SYSTEMROOT','TEMP','TMP','USERPROFILE','PATH','APPDATA','LOCALAPPDATA')}
        env.update({k:'1'for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','RAYON_NUM_THREADS')})
        env.update(PYTHONDONTWRITEBYTECODE='1',CUDA_VISIBLE_DEVICES='',TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1')
        tic=time.monotonic();lo=free();peak=0;reason=None
        with (target/'run.log').open('xb')as out:
            child=subprocess.Popen([sys.executable,'-I','-B','-X','utf8','-u','ranker.py'],cwd=w,env=env,stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS)
            handle=psutil.Process(child.pid)
            try:
                while child.poll()is None:
                    lo=min(lo,free())
                    try:peak=max(peak,handle.memory_info().peak_wset/M)
                    except psutil.NoSuchProcess:break
                    reason='memory'if lo<1900 or peak>1250 else 'time'if time.monotonic()-tic>1550 else None
                    if reason:break
                    time.sleep(.03)
            finally:
                if child.poll()is None:child.kill()
                rc=child.wait()
        outputs={}
        for p in (w/'out').iterdir():
            assert not p.is_symlink() and (p.stem in info['test']or p.stem=='train') and p.suffix=='.json'
            shutil.copyfile(p,target/p.name)
            outputs[p.name]=sha(target/p.name)
        data=dict(start=sha(target/'start.json'),log=sha(target/'run.log'),exit=rc,stop=reason,low=lo,peak=peak,
            seconds=time.monotonic()-tic,outputs=outputs,utc=utc())
        put(target/'done.json',data)
        print(m,rc,reason,len(outputs),round(lo),round(peak),round(data['seconds']),flush=True)
        if rc or reason:raise RuntimeError((target/'run.log').read_text(encoding='utf8',errors='replace')[-1600:])
        assert set(outputs)=={h+'.json'for h in list(info['test'])+['train']}
        put(folder/'seal.json',dict(tag=tag,receipt=sha(target/'done.json')))
    verify(m)
def verify(m):
    checkpins()
    folder=P/'blind'/m
    mark=read(folder/'seal.json');p=folder/mark['tag']
    assert sha(p/'done.json')==mark['receipt']
    data=read(p/'done.json')
    assert not data['exit']and not data['stop']and data['low']>=1900 and data['peak']<=1250
    assert data['log']==sha(p/'run.log') and data['start']==sha(p/'start.json')
    a=read(p/'start.json')
    assert a['pin']==sha(A/'features.json')and a['m']==m
    assert all(a['inputs'][kind]=={h:t[1]for h,t in origin_set(m,kind).items()}for kind in ('train','test'))
    assert set(data['outputs'])=={h+'.json'for h in list(a['inputs']['test'])+['train']}
    for f,z in data['outputs'].items():assert sha(p/f)==z
    assert set(read(p/'train.json')['windows'])==set(a['inputs']['train'])
    return p
if __name__=='__main__':
    assert __debug__
    if sys.argv[1:] == ['freeze']:put(A/'features.json',dict(utc=utc(),files=pins()))
    elif sys.argv[1]=='run':
        for m in sys.argv[3:]or Q:launch(m,sys.argv[2])
    elif sys.argv[1]=='check':
        for m in Q:print(verify(m))
    else:raise ValueError()
