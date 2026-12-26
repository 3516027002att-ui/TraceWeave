"""File-isolated proposal launcher & verification. No XML or private graph inside worker."""
from pool import *
from extend import groups,prev
import sys
def meta(g):
    assert g in groups
    return B if g=='base'else B/g
def index(g):return read(meta(g)/'inventory.json')
def obs(g,m):return B/('runs_'+g)/m
def dest(g,m):return B/('reads_'+g)/m
def reuse(g):
    if g in ('base','extra'):return {}
    f=read(meta(g)/'reuse.json')
    assert f==dict(source=sha(B/'extend.py'),inventory=sha(meta(g)/'inventory.json'),launcher=sha(B/'pool.py'),reused=prev(g))
    return f['reused']
def origin(g,h):
    if g in ('base','extra'):return g
    return read(meta(g)/'reuse.json')['reused'].get(h,g)
def textfile(g,h):return meta(g)/'text'/(h+'.txt')
def pins():
    return {p:sha(B/p)for p in ('readout.md','design.md','extra/design.md','new/design.md','correct/design.md','correct_long/design.md','corrected.py','extend.py','record.py','pool.py','blind.py','batch.py','corpus.py','assess.py','verify_scores.py')}
def check_locked():
    assert read(B/'frozen.json')['files']==pins()
def sealed():
    put(B/'frozen.json',dict(utc=utc(),files=pins()))
    check_locked()
    print('frozen',sha(B/'frozen.json'))
def check_runs(g,m,full=False):
    ix=index(g)
    assert ix['plan']==sha(meta(g)/'design.md')and ix['graph']==sha(meta(g)/'researcher.json')
    expected=set(ix['order']);assert len(expected)==len(ix['order'])
    expected.difference_update(reuse(g))
    folder_=obs(g,m);verified={};logs={}
    for done in sorted(folder_.glob('*.done.json')):
        label=done.name.split('.')[0]
        r=read(done);start=read(folder_/(label+'.start.json'))
        assert all(r[k]==v for k,v in start.items()if k not in ('peak','low','temp','gpu_min'))
        assert r['worker']==sha(B/'record.py') and r['launcher']==sha(B/'pool.py')and r['ops']==sha(B/'operations.md')
        assert r['pin']==MODELS[m]and (r['model'],r['group'])==(m,g)
        assert r['log']==sha(folder_/(label+'.log'))
        assert r['before']=={**{'text/'+h+'.txt':h for h in r['inputs']},'record.py':r['worker'],'model.json':sha_text(json.dumps(r['pin'],allow_nan=False,ensure_ascii=False,indent=1))}
        assert set(r['receipts'])<=set(r['inputs'])<=expected and not set(r['receipts'])&set(verified)
        if not r['rc']:
            assert r['peak']<=2450 and r['low']>=1950 and r['temp']<86 and r['gpu_min']>=1300 and r['time']<=1505
        for h,hash_ in r['receipts'].items():
            assert sha(folder_/h/'receipt.json')==hash_
            receipt=check_receipt(folder_/h,m,h)if full else read(folder_/h/'receipt.json')
            assert receipt['sha']==h==sha(textfile(g,h))and receipt['model']==m
            verified[h]=receipt
        logs[label]=sha(done)
    assert set(verified)==expected
    return verified,logs
def check_reads(g,m,full=False):
    verified,logs=check_runs(g,m,full)
    base=dest(g,m);received={}
    for p in sorted(base.glob('*.done.json')):
        r=read(p);f=p.name.split('.')[0]
        assert r['start']==sha(base/(f+'.start.json'))and r['log']==sha(base/(f+'.log'))
        q=read(base/(f+'.start.json'))
        assert q['lock']==sha(B/'frozen.json') and q['logs']==logs
        assert q['weight']==MODELS[m]['expected_sha256']and q['worker']==sha(B/'blind.py')and (q['model'],q['group'])==(m,g)
        assert q['inputs']=={h:verified[h]['files']for h in q['inputs']}
        if r['rc']==0:
            assert 0<r['peak']<=920 and r['min_free']>=1750 and set(r['read'])==set(q['inputs'])
        for h,z in r['read'].items():
            path=base/h
            assert h not in received and h in q['inputs']and z==sha(path/'read.json')
            u=read(path/'read.json')
            assert sha(path/'read.npz')==u['sha']and max(u['err_true'],u['err_best'])<.003
            received[h]=z
    assert set(received)==set(verified)
    return received
def launch(g,m,label):
    check_locked()
    assert m in K and label.isalnum()
    ok,logs=check_runs(g,m,False);base=dest(g,m)
    base.mkdir(exist_ok=True,parents=True)
    need={h:v['files'] for h,v in ok.items()if not (base/h).exists()}
    if not need:check_reads(g,m);return
    wgt=folder(m)/MODELS[m]['weight']
    assert free()>=2650 and sha(wgt)==MODELS[m]['expected_sha256']
    assert shutil.disk_usage(B).free>18*(2**30)+sum((obs(g,m)/h/f).stat().st_size for h,z in need.items()for f in z)
    start=base/(label+'.start.json');log=base/(label+'.log')
    with tempfile.TemporaryDirectory(prefix='readout_')as tmp:
        w=Path(tmp);(w/'out').mkdir();(w/'data').mkdir()
        shutil.copyfile(B/'blind.py',w/'blind.py')
        assert sha(w/'blind.py')==sha(B/'blind.py')
        for h,files in need.items():
            d=w/'data'/h;d.mkdir()
            shutil.copyfile(textfile(g,h),d/'input.txt')
            for f,hash_ in files.items():
                shutil.copyfile(obs(g,m)/h/f,d/f)
                assert sha(d/f)==hash_
            assert sorted(t.name for t in d.iterdir())==['input.txt','observations.npz','output.json']
        assert free()>=2450
        env={k:v for k,v in os.environ.items()if k.upper()in ('WINDIR','SYSTEMROOT','TEMP','TMP')}
        env.update({k:'1'for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS')})
        env.update(PYTHONDONTWRITEBYTECODE='1',CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1')
        put(start,dict(utc=utc(),group=g,model=m,worker=sha(w/'blind.py'),lock=sha(B/'frozen.json'),weight=sha(wgt),inputs=need,logs=logs))
        lo=free();peak=0;tic=time.monotonic();reason=None
        with log.open('xb')as out:
            p=subprocess.Popen([sys.executable,'-I','-B','-X','utf8','-u','blind.py',m,str(wgt)],cwd=w,env=env,stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS)
            client=psutil.Process(p.pid)
            try:
                while p.poll()is None:
                    lo=min(lo,free())
                    try:peak=max(peak,client.memory_info().peak_wset/M)
                    except psutil.NoSuchProcess:break
                    reason='memory'if lo<1750 or peak>920 else 'time'if time.monotonic()-tic>1700 else None
                    if reason:break
                    time.sleep(.03)
            finally:
                if p.poll()is None:p.kill()
                rc=p.wait()
        files={}
        for d in (w/'out').iterdir():
            h=d.name
            assert h in need and not d.is_symlink()
            if not(d/'read.json').is_file():
                d.rename(base/(label+'-partial-'+h));continue
            assert read(d/'read.json')['sha']==sha(d/'read.npz')
            files[h]=sha(d/'read.json')
            d.rename(base/h)
        put(base/(label+'.done.json'),dict(utc=utc(),start=sha(start),log=sha(log),rc=rc,stop=reason,seconds=time.monotonic()-tic,min_free=lo,peak=peak,read=files))
        print(g,m,len(files),rc,reason,round(time.monotonic()-tic,2),round(lo),round(peak),flush=True)
        if rc or reason or set(files)!=set(need):raise RuntimeError(log.read_text(encoding='utf8')[-1000:])
    check_reads(g,m)
def finish(g,write,full=False):
    check_locked()
    results={m:check_reads(g,m,full)for m in K}
    shared=reuse(g)
    for o in set(shared.values()):
        a=read(meta(o)/'complete.json')
        assert a['frozen']==sha(B/'frozen.json')and a['inventory']==sha(meta(o)/'inventory.json')
        for m in K:
            earlier=check_reads(o,m,full)
            for h in (k for k in shared if shared[k]==o):
                assert h==sha(textfile(g,h)) and h not in results[m]
                assert earlier[h]==a['read'][m][h]
                results[m][h]=earlier[h]
    assert all(set(d)==set(index(g)['order'])for d in results.values())
    values=dict(frozen=sha(B/'frozen.json'),inventory=sha(meta(g)/'inventory.json'),read=results)
    p=meta(g)/'complete.json'
    if write:put(p,values)
    assert read(p)==values
    print(g,'complete',sha(p),len(results[K[0]])*len(K),flush=True)
if __name__=='__main__':
    assert __debug__
    if sys.argv[1:]==['freeze']:sealed()
    elif sys.argv[1]=='run':
        g,label=sys.argv[2:4]
        for m in sys.argv[4:]or K:launch(g,m,label)
        if len(sys.argv)==4:finish(g,True)
    elif sys.argv[1] in ['check','full']:
        for g in sys.argv[2:]:finish(g,False,sys.argv[1]=='full')
    else:raise ValueError(sys.argv[1:])
