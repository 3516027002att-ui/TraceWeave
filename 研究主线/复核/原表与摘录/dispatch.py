"""Launch one isolated headless job. Inspect composed routing before every launch."""
import hashlib,json,os,shutil,subprocess,sys,tempfile,time,yaml,psutil
from datetime import datetime,timezone
from pathlib import Path
from threading import Lock
R=Path(__file__).resolve().parent
M=2**20
lock=Lock()
def free():return round(psutil.virtual_memory().available/M,2)
def utc():return datetime.now(timezone.utc).isoformat()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def write(p,v):
    with Path(p).open('x',encoding='utf8') as fp:json.dump(v,fp,ensure_ascii=False,indent=1)
def seal(path,files):
    write(path,dict(when=utc(),files={Path(p).resolve().relative_to(R).as_posix():sha(p) for p in files}))
def verify(path):
    for f,h in read(path)['files'].items():
        assert sha(R/f)==h,f
def route(work):
    patch=R/'opencode-go.yml'
    js=Path(shutil.which('dsh.cmd')).parent/'node_modules/@deepseek-ai/dsh/lib/bin.js'
    args=[shutil.which('node'),str(js),'--profile','headless','--patch',str(patch)]
    try:
        tree=yaml.load(subprocess.check_output(args+['--dump-config'],cwd=work,timeout=35,stderr=subprocess.DEVNULL),Loader=yaml.BaseLoader)
        active,=[x for x in tree if x.get('id')=='agent-default-model']
        nodes,=[x for x in tree if x.get('id')=='llm-pi-ai']
        assert active.get('disabled')!='true' and nodes.get('disabled')!='true'
        meta=active['config']
        provider,model=meta['provider'],meta['model']
        spec=nodes['config']['providers'][provider]
        url=spec['baseURL']
        assert (provider,url,model)==('opencode-free','https://opencode.ai/inference/go/v1','deepseek-v4.1-flash')
        assert [m['id'] for m in spec['models']].count(model)==1
        assert all(any(x.get('id')==nm and x.get('disabled')=='true' for x in tree)
                   for nm in ['llm-deepseek','llm-deepseek-account'])
    except Exception:
        raise RuntimeError('routing not verified') from None
    return args,dict(provider=provider,endpoint=url,model=model,overlay_sha256=sha(patch),launcher_sha256=sha(js))
def release(proc):
    try:
        root=psutil.Process(proc.pid)
        for node in reversed(root.children(recursive=True)):
            try:node.terminate()
            except psutil.NoSuchProcess:pass
        if proc.poll() is None:proc.terminate()
    except psutil.NoSuchProcess:pass
def run(out,spec,inputs,outputs,seconds=1320,need=3300,stop=2550,peak=1000):
    out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    assert __debug__ and free()>=need
    work=Path(tempfile.mkdtemp(prefix='o1_task_'))
    names=[str(k) for k in inputs]
    assert all(Path(n).name==n for n in names)
    for name,inp in inputs.items():shutil.copyfile(inp,work/name)
    prompt=Path(spec).read_text(encoding='utf-8-sig')
    args,routing=route(work)
    tic=time.monotonic()
    rec=dict(start=utc(),**routing,spec_sha256=sha(spec),inputs={n:sha(work/n) for n in names},
             minimum=free(),maximum=0,time_limit=seconds,reserve=stop,limit=peak)
    write(out/'start.json',rec)
    flags=getattr(subprocess,'CREATE_NO_WINDOW',0)
    with tempfile.TemporaryFile() as log, tempfile.TemporaryFile() as err:
        proc=subprocess.Popen(args+['--permission-mode','workspace-write','--approval-policy','never','-'],
              stdin=subprocess.PIPE,stdout=log,stderr=err,cwd=work,creationflags=flags)
        proc.stdin.write(prompt.encode('utf8'))
        proc.stdin.close()
        child=psutil.Process(proc.pid)
        while proc.poll() is None:
            rec['minimum']=min(free(),rec['minimum'])
            try:
                rss=sum(c.memory_info().rss for c in [child]+child.children(recursive=True))
                rec['maximum']=max(round(rss/M,2),rec['maximum'])
            except psutil.NoSuchProcess:pass
            reason=('memory' if rec['minimum']<stop else 'timeout' if time.monotonic()-tic>seconds else
                    'working_set' if rec['maximum']>peak else None)
            if reason:
                rec['aborted']=reason
                release(proc)
                break
            time.sleep(.8)
        rec.update(exit=proc.wait(timeout=20),duration=round(time.monotonic()-tic,2),end=utc())
        log.seek(0);err.seek(0)
        std=log.read();errbytes=err.read()
        rec.update(stdout_size=len(std),stderr_size=len(errbytes))
        rec['diagnostics']=[w for w in ['permission denied','rate limit','timeout','billing','context length','connection error','unauthorized','model not found','insufficient','quota','forbidden','invalid api','overloaded','rejected','retry','403','429','access denied','read-only'] if w in (errbytes+std).decode('utf8','ignore').lower()]
        rec['input_unchanged']=all((work/n).exists() and sha(work/n)==h for n,h in rec['inputs'].items())
        rec['outputs']={}
        for name in outputs:
            f=work/name
            assert Path(name).name==name and not f.is_symlink()
            if f.is_file():
                shutil.copyfile(f,out/name)
                rec['outputs'][name]=sha(out/name)
        rec['unexpected_count']=len([p for p in work.iterdir() if p.name not in inputs and p.name not in outputs])
        write(out/'run.json',rec)
        if not rec['outputs'] or rec['exit'] or not rec['input_unchanged']:
            print('problem',out.name,rec['exit'],rec.get('aborted'),rec['diagnostics'],work.name,flush=True)
        else:
            print('returned',out.name,len(rec['outputs']),rec['duration'],rec['minimum'],rec['maximum'],flush=True)
    return rec
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]==['--fetch']
    verify(R/'取件前.json')
    out=R/'取件'
    files=['log.jsonl',*[k+'.json' for k in 'abcd'],*[k+str(i).zfill(2)+'.xml' for k in 'abcd' for i in range(16)]]
    r=run(out,R/'取件.txt',{n:R/n for n in ['fetch.py','old.json']},files,seconds=2160)
    seal(R/'取件后.json',[R/'取件前.json',*out.glob('*')])
    print('status',r['exit'],r.get('aborted'),len(r['outputs']))
