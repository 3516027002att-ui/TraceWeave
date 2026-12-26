"""Restart scoring from an allow-list in a fresh directory with no XML, graph, judge or target key.
This is an information-flow check on existing code, not a system security boundary."""
from pathlib import Path
import json,os,subprocess,sys,hashlib,time,tempfile,shutil,psutil
B=Path(__file__).resolve().parent
C=B/'continuous'
KEYS=('qwen','dec','bloom','smol')
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_bytes())
def put(p,r):
    with p.open('x',encoding='utf8',newline='\n')as f:json.dump(r,f,ensure_ascii=False,indent=1)
def copy(src,dest,name):
    p=src/name
    assert p.is_file()and not p.is_symlink()
    with p.open('rb')as f,(dest/name).open('xb')as g:shutil.copyfileobj(f,g,256*1024)
    assert sha(p)==sha(dest/name)
def state(src,dest):
    for k in KEYS:
        for ext in ('input.json','states.npz','guard.json','start.json','log','json'):
            copy(src,dest,k+'.'+ext)
def prepare(where,mode):
    dest=where/'同段分工复验'/'预织局部网'
    stream=dest/'continuous'
    stream.mkdir(parents=True,exist_ok=False)
    copy(B,dest,'methods.py')
    copy(B,dest,'seal.json')
    assert sha(dest/'seal.json')=='5794ff56b43433ac618b87327990a6087d1ee3b9c8bc715965d2d18fba750406'
    if mode in ('stream','fixed'):state(B,dest)
    if mode=='fixed':
        copy(B,dest,'passages.json')
        return dest,['methods.py','write'],[B/'predictions.json']
    for name in ['stream.json','propose.py']:
        copy(C,stream,name)
    # Minimal manifest, with no coordinates from the scoring side.
    blank={'files':{n:sha(stream/n)for n in ['propose.py','stream.json','../methods.py']}}
    put(stream/'text.plan.json',blank)
    if mode=='text':return stream,['propose.py','write','text'],[C/'text.json']
    assert mode=='stream'
    for name in ['seal.json','guard.py','engine.py','design.md','build.py']:
        copy(C,stream,name)
    state(C,stream)
    return stream,['propose.py','write','model'],[C/(k+'.proposals.json')for k in KEYS]
def replay(mode):
    file=B/('isolated.'+mode+'.json')
    assert not file.exists()
    safety={'text':(170,70,90),'fixed':(610,260,200),'stream':(1500,900,250)}[mode]
    def room():return psutil.virtual_memory().available/2**20
    if room()<safety[0]:raise SystemExit('not enough memory')
    env={k:v for k,v in os.environ.items()if k.upper()in ('SYSTEMROOT','WINDIR','TEMP','TMP')}
    env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',RAYON_NUM_THREADS='1')
    with tempfile.TemporaryDirectory(prefix='replay_graph_')as temp:
        w=Path(temp)
        cwd,args,expected=prepare(w,mode)
        pins={p.relative_to(w).as_posix():sha(p)for p in w.rglob('*')if p.is_file()}
        assert not any(q.endswith(('judge.py','graph.json','text.checked.json','judge.lock.json','results.json','w01.xml')) for q in pins)
        if room()<safety[0]:raise SystemExit('not enough memory')
        start=time.monotonic()
        peak=0;free=room()
        flags=getattr(subprocess,'CREATE_NO_WINDOW',0)|getattr(subprocess,'BELOW_NORMAL_PRIORITY_CLASS',0)
        child=subprocess.Popen([sys.executable,'-I','-B','-X','utf8',*args],cwd=cwd,env=env,creationflags=flags,
              stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        proc=psutil.Process(child.pid)
        try:
            while child.poll()is None:
                try:peak=max(peak,proc.memory_info().peak_wset/2**20)
                except psutil.NoSuchProcess:break
                free=min(free,room())
                if free<safety[1]or peak>safety[2]or time.monotonic()-start>120:raise RuntimeError('resource limit')
                time.sleep(.08)
            o,err=child.communicate(timeout=5)
            if child.returncode:raise RuntimeError(err.decode('utf8','replace')[:1400])
        finally:
            if child.poll()is None:child.kill()
            child.wait()
        assert all(sha(w/f)==h for f,h in pins.items())
        exact={}
        for ref in expected:
            p=cwd/ref.name
            assert read(p)==read(ref) and sha(p)==sha(ref)
            exact[ref.name]=sha(p)
        assert not any(p.name=='graph.json'or p.name=='judge.lock.json'for p in w.rglob('*'))
        result=dict(mode=mode,utc=time.strftime('%FT%TZ',time.gmtime()),code=sha(Path(__file__)),inputs=pins,outputs=exact,
            command=args,minimum=free,peak=peak,seconds=time.monotonic()-start)
        print(mode,exact,free,peak)
    put(file,result)
def verify(mode):
    p=read(B/('isolated.'+mode+'.json'))
    assert p['code']==sha(Path(__file__))and p['mode']==mode
    for q,h in p['inputs'].items():
        assert q.startswith('同段分工复验/预织局部网/')
        if q.endswith('continuous/text.plan.json'):
            blank={'files':{n:sha(C/n)for n in ['propose.py','stream.json','../methods.py']}}
            assert hashlib.sha256(json.dumps(blank,ensure_ascii=False,indent=1).encode()).hexdigest()==h
        else:assert sha(B.parent.parent/q)==h
    for name,h in p['outputs'].items():assert sha((B if mode=='fixed'else C)/name)==h
    print('PASS',mode,len(p['inputs']),len(p['outputs']))
if __name__=='__main__':
    assert __debug__ and sys.argv[1]in ('text','fixed','stream') and sys.argv[2]in ('write','check')
    if sys.argv[2]=='write':replay(sys.argv[1])
    verify(sys.argv[1])
