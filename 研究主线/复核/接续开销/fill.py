"""Four sealed routing controls with short free answers. No operational side effects."""
import json,sys,time,subprocess,psutil,tempfile
from pathlib import Path
from contextlib import redirect_stdout
from io import StringIO
from compare import hot as h,HERE as D
import recall as r
d=r.d
B=D/'填答'
S=D/'填答前.json'
ORDER=['entry','all','empty','parts']
KEY=['UTC','GPT-Luna','dsh','deepseek-v4.1-flash','https://opencode.ai/inference/go/v1',3,3,2,0,0,1,3,0,2,1,0,0,0]
FILES=[Path(__file__),D/'填答前.md',D/'填答.txt',Path(d.__file__),Path(r.__file__)]
def material():
    s=(h.ROOT/'AGENTS.md').read_text(encoding='utf8')+'\n'+h.lines(h.NOTES['aim'])[1]
    def add(args):
        out=StringIO()
        with redirect_stdout(out):h.notes(args)
        return s+'\n'+out.getvalue()
    return dict(entry=s,parts=add(['def.2-4','ops.1-2','test.3']),empty='',all=add(['def','ops','test','lit']))
def seal():
    B.mkdir(exist_ok=False)
    data=material()
    hashes={}
    for k in ORDER:
        v='项目规则引文开始\n'+data[k]+'\n项目规则引文结束\n'+(D/'填答.txt').read_text(encoding='utf8')
        p=B/(k+'.txt')
        with p.open('xb')as f:f.write(v.encode())
        hashes[k]=d.sha(p)
    d.write(S,dict(when=d.utc(),key=KEY,order=ORDER,files={p.name:d.sha(p) for p in FILES},inputs=hashes))
def pins():
    s=d.read(S)
    assert s['order']==ORDER and s['key']==KEY and len(KEY)==18
    assert s['files']=={p.name:d.sha(p) for p in FILES}
    assert s['inputs']=={k:d.sha(B/(k+'.txt'))for k in ORDER}
def decode(raw):
    try:x=json.loads(raw)
    except (ValueError,UnicodeError):return None
    if not(isinstance(x,list) and len(x)==18 and all(type(v)in(str,int)and len(str(v))<110 for v in x)):return None
    return x
def collect(k,a):
    pins()
    dst=B/(k+str(a))
    if dst.exists():return d.read(dst/'run.json')
    if d.free()<2820:raise SystemExit('No slot, no dispatch')
    text=(B/(k+'.txt')).read_bytes()
    with tempfile.TemporaryDirectory(prefix='o1_fill_') as cwd:
        args,route=d.route(cwd)
        assert (route['provider'],route['endpoint'],route['model'])==('opencode-free',KEY[4],KEY[3])
        assert d.free()>=2820 and r.sha(text)==d.read(S)['inputs'][k]
        dst.mkdir(exist_ok=False)
        rec=dict(**route,start=d.utc(),input=r.sha(text),minimum=d.free(),peak=0,reserve=1800,limit=910,timeout=480)
        d.write(dst/'start.json',rec)
        t=time.monotonic()
        with tempfile.TemporaryFile()as log:
            proc=subprocess.Popen(args+['--permission-mode','read-only','--approval-policy','never','-'],cwd=cwd,
                  stdin=subprocess.PIPE,stdout=log,stderr=subprocess.DEVNULL,creationflags=subprocess.CREATE_NO_WINDOW)
            try:
                child=psutil.Process(proc.pid)
                proc.stdin.write(text)
                proc.stdin.close()
                while proc.poll()is None:
                    rec['minimum']=min(rec['minimum'],d.free())
                    try:rec['peak']=max(rec['peak'],round(sum(p.memory_info().rss for p in [child,*child.children(recursive=True)])/2**20,2))
                    except psutil.NoSuchProcess:pass
                    if rec['minimum']<1800 or rec['peak']>910 or time.monotonic()-t>480:
                        rec['aborted']='resource or timeout'
                        break
                    time.sleep(.4)
            finally:
                if proc.poll()is None:d.release(proc)
                rec.update(exit=proc.wait(timeout=22),seconds=round(time.monotonic()-t,2),end=d.utc())
            log.seek(0)
            raw=log.read().strip()
            rec.update(bytes=len(raw),sha=r.sha(raw),extra=len(list(Path(cwd).iterdir())),valid=decode(raw)is not None)
            if rec['valid']:
                with (dst/'values.json').open('xb')as f:f.write(raw)
            d.write(dst/'run.json',rec)
            print(k,a,rec['exit'],rec['valid'],rec['minimum'],rec['peak'],flush=True)
            return rec
def ask():
    for k in ORDER:
        z=collect(k,1)
        if not z['bytes']and(z['exit']or z.get('aborted')):collect(k,2)
    if not (B/'close.json').exists():
        d.write(B/'close.json',dict(when=d.utc(),receipts={v.parent.name:d.sha(v) for v in B.glob('*/run.json')}))
def check():
    pins()
    receipts=d.read(B/'close.json')['receipts']
    assert receipts=={v.parent.name:d.sha(v) for v in B.glob('*/run.json')}
    enc=h.offline_encoding()
    for k in ORDER:
        pick=k+'2'if k+'2'in receipts else k+'1'
        for name in [k+'1',pick]:
            rec=d.read(B/name/'run.json')
            assert rec['input']==d.sha(B/(k+'.txt'))
            assert (rec['provider'],rec['endpoint'],rec['model'])==('opencode-free',KEY[4],KEY[3])
        if not rec['valid']or rec['extra']or rec['exit']or rec.get('aborted'):
            print(k,'invalid');continue
        raw=(B/pick/'values.json').read_bytes()
        assert r.sha(raw)==rec['sha']
        xs=decode(raw)
        miss=[];wrong=[]
        for j,(s,y)in enumerate(zip(xs,KEY,strict=True),1):
            a,b=str(s).strip(),str(y)
            if j not in(4,5):a,b=a.casefold(),b.casefold()
            if a!=b:(miss if a in ('?','')else wrong).append(j)
        text=(B/(k+'.txt')).read_text(encoding='utf8').split('项目规则引文开始\n',1)[1].split('\n项目规则引文结束\n',1)[0]
        print(k,len(enc.encode_ordinary(text)),18-len(miss)-len(wrong),'missing',miss,'wrong',wrong,'same_live',material()[k]==text)
if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2
    {'seal':seal,'ask':ask,'check':check}[sys.argv[1]]()
