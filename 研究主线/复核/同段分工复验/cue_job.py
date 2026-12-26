"""One code-only request to the designated dsh. Run only after source review."""
from pathlib import Path
import sys,time,os,psutil,subprocess,tempfile,shutil,json
from dispatch_fifty import HERE as D,READER as B,d,digest
from return_code import save

TK=Path('D:/model/OpenO1/Qwen/Qwen3.5-0.8B-Base/dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68/tokenizer.json')
SOURCE=D/'原位续接'
SPEC=D/'自动选词.txt'
PLAN=D/'自动选词前.md'

def inputs():
    seal=D/'原位续接封存.json'
    assert digest(seal)=='e841cbb8681cea5d47aac109e525c21b11e59e8992a549009eff3744458d86bb'
    facts=d.read(seal)['files']
    take={}
    for name in ['pack.json','tap.json','qwen.json','qwen-h0.bin','qwen-h12.bin']:
        p=SOURCE/name
        assert not p.is_symlink() and digest(p)==facts['原位续接/'+name]
        if name!='qwen.json':take[name]=p
    assert digest(TK)==d.read(SOURCE/'qwen.json')['hashes']['tokenizer.json']
    return dict(take,**{'tokenizer.json':TK})

def room():
    # The original blind trial always has priority.
    return d.free()>=4750 or ((B/'开答前.json').is_file() and d.free()>=2820)

def ask(dest):
    assert not dest.exists()
    if not room():raise SystemExit('No slot, no request')
    d.verify(B/'阅读前.json')
    if (B/'开答前.json').exists():d.verify(B/'开答前.json')
    pins={k:digest(p)for k,p in inputs().items()}
    with tempfile.TemporaryDirectory(prefix='o1_cue_spec_') as cwd:
        args,route=d.route(cwd)
        assert (route['provider'],route['endpoint'],route['model'])==(
            'opencode-free','https://opencode.ai/inference/go/v1','deepseek-v4.1-flash')
        assert route['overlay_sha256']==digest(B/'opencode-go.yml')
        if not room(): raise SystemExit('Lost slot, no request')
        dest.mkdir(exist_ok=False)
        stop=2900 if not (B/'开答前.json').is_file() else 1810
        r=dict(**route,start=d.utc(),inputs=pins,scope='code only',files={p.name:digest(p) for p in
               [Path(__file__),SPEC,PLAN,D/'return_code.py',D/'dispatch_fifty.py',B/'dispatch.py']},
               timeout=900,limit=910,reserve=stop,minimum=d.free(),maximum=0,outputs={})
        d.write(dest/'start.json',r)
        t=time.monotonic()
        with tempfile.TemporaryFile() as out,tempfile.TemporaryFile() as err:
            proc=subprocess.Popen(args+['--permission-mode','read-only','--approval-policy','never','-'],
                  cwd=cwd,stdin=subprocess.PIPE,stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW)
            try:
                child=psutil.Process(proc.pid)
                proc.stdin.write(SPEC.read_bytes())
                proc.stdin.close()
                while proc.poll() is None:
                    r['minimum']=min(r['minimum'],d.free())
                    try:
                        rss=sum(p.memory_info().rss for p in [child,*child.children(recursive=True)])/2**20
                        r['maximum']=max(r['maximum'],round(rss,2))
                    except psutil.NoSuchProcess:pass
                    reason=('memory' if r['minimum']<stop else 'working_set' if r['maximum']>r['limit']
                            else 'timeout' if time.monotonic()-t>r['timeout'] else None)
                    if reason:
                        r['aborted']=reason
                        break
                    time.sleep(.5)
            except Exception as e:
                r['aborted']=type(e).__name__
            finally:
                if proc.poll() is None:d.release(proc)
                r.update(exit=proc.wait(timeout=25),duration=time.monotonic()-t,end=d.utc())
            out.seek(0)
            err.seek(0)
            log=err.read().lower()
            data=out.read()
            r.update(stdout_bytes=len(data),stderr_bytes=len(log),extra=len(list(Path(cwd).iterdir())),
                     diagnostics=[s for s in ['429','403','billing','timeout','unauthorized','network error',
                     'connection error','overloaded','rate limit','quota']if s.encode() in log])
            if r['exit']==0 and not r.get('aborted'):
                r['issue']=save(dest,data,'cue.py')
                if not r['issue']:r['outputs']={'cue.py':digest(dest/'cue.py')}
            d.write(dest/'run.json',r)
            print({k:r.get(k) for k in ['end','outputs','exit','aborted','diagnostics','issue','extra','minimum','maximum']})
            assert r['outputs'] and not r['extra']

def run(dest,accepted):
    r=d.read(dest/'run.json')
    assert (r['provider'],r['endpoint'],r['model'])==('opencode-free','https://opencode.ai/inference/go/v1','deepseek-v4.1-flash')
    assert r['exit']==0 and not r.get('aborted') and not r.get('issue') and not r['extra']
    assert r['outputs']=={'cue.py':accepted} and r['files'][PLAN.name]==digest(PLAN) and r['files'][SPEC.name]==digest(SPEC)
    src=dest/'cue.py'
    assert digest(src)==accepted and not src.is_symlink()
    input_map=inputs()
    assert {k:digest(p)for k,p in input_map.items()}==r['inputs']
    assert (B/'开答前.json').is_file() or d.free()>4400
    assert d.free()>2250
    out=dest/'output'
    out.mkdir(exist_ok=False)
    rep=dict(start=d.utc(),source=accepted,run=digest(dest/'run.json'),launcher=digest(Path(__file__)),
             maximum=0,minimum=d.free(),timeout=150,limit=480,inputs=r['inputs'])
    with tempfile.TemporaryDirectory(prefix='o1_cue_check_') as temp:
        w=Path(temp)
        for name,path in dict(input_map,**{'cue.py':src}).items():
            shutil.copyfile(path,w/name)
            assert digest(path)==digest(w/name)
        env={k:v for k,v in os.environ.items() if k.upper() in ('SYSTEMROOT','WINDIR','TEMP','TMP')}
        env.update({k:'1' for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','RAYON_NUM_THREADS')})
        env['TOKENIZERS_PARALLELISM']='false'
        t=time.monotonic()
        with (out/'stdout.txt').open('xb') as log,(out/'stderr.txt').open('xb') as err:
            proc=subprocess.Popen([sys.executable,'-I','-B','-X','utf8','cue.py'],cwd=w,env=env,
                stdin=subprocess.DEVNULL,stdout=log,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW)
            try:
                child=psutil.Process(proc.pid)
                while proc.poll() is None:
                    try:rep['maximum']=max(rep['maximum'],child.memory_info().peak_wset/2**20)
                    except psutil.NoSuchProcess:break
                    rep['minimum']=min(rep['minimum'],d.free())
                    if time.monotonic()-t>150 or rep['maximum']>480 or rep['minimum']<1690:
                        rep['aborted']='resource'
                        break
                    time.sleep(.02)
            finally:
                if proc.poll() is None:d.release(proc)
                rep.update(exit=proc.wait(timeout=10),duration=time.monotonic()-t,end=d.utc())
        rep['unchanged']=all(digest(w/n)==v for n,v in dict(rep['inputs'],**{'cue.py':accepted}).items())
        rep['extra']=sorted({p.name for p in w.iterdir()}-set(input_map)-{'cue.py','cues.json'})
        if (w/'cues.json').is_file() and not (w/'cues.json').is_symlink():
            shutil.copyfile(w/'cues.json',out/'cues.json')
            rep['output']=digest(out/'cues.json')
        for name in ['stdout.txt','stderr.txt']:
            if (out/name).stat().st_size==0:(out/name).unlink()
    d.write(out/'receipt.json',rep)
    print({k:rep.get(k) for k in ('end','exit','duration','minimum','maximum','unchanged','extra','output','aborted')})
    assert rep['exit']==0 and not rep.get('aborted') and rep['unchanged'] and not rep['extra'] and rep['output']

if __name__=='__main__':
    assert __debug__ and sys.argv[2] in ('1','2')
    folder=D/('自动选词程序'+sys.argv[2])
    if sys.argv[1]=='ask' and len(sys.argv)==3:
        if sys.argv[2]=='2':
            prev=d.read(D/'自动选词程序1'/'run.json')
            assert not prev['outputs'] and (prev['exit'] or prev.get('issue') or prev.get('aborted'))
        ask(folder)
    elif sys.argv[1]=='run' and len(sys.argv)==4:
        run(folder,sys.argv[3])
    else:raise SystemExit('ask N | run N accepted_sha256')
