"""Sealed two-call selection cost vs. a one-call packet. No interactive project access."""
from pathlib import Path
from io import StringIO
from contextlib import redirect_stdout
import json,sys,os,hashlib,subprocess,tempfile,time,psutil
import fill
h,d,D=fill.h,fill.d,fill.D
B=D/'选段'
PIN=D/'选段前.json'
ORDER=['pick','all','entry','chosen']
KEY=[92,'dsh','opencode-free','deepseek-v4.1-flash',3,0,1,0,1,2,3,2,25,'H',6,'maxima',2,'SCITAB']
ROUTE=('opencode-free','https://opencode.ai/inference/go/v1','deepseek-v4.1-flash')
FILES=[Path(__file__),D/'选段前.md',D/'选段.txt',Path(d.__file__),Path(fill.__file__)]
def sha(b):return hashlib.sha256(b).hexdigest()
def data():
    sections={}
    for topic,count in [('def',7),('ops',3),('test',4),('lit',1)]:
        for n in range(count):
            name=topic if topic=='lit' else topic+'.'+str(n+1)
            buf=StringIO()
            with redirect_stdout(buf):h.notes([name])
            sections[name]=buf.getvalue()
    return dict(rules=(h.ROOT/'AGENTS.md').read_text(encoding='utf8'),menu=h.MAP,
                body=sections,tasks=(D/'选段.txt').read_text(encoding='utf8'))
def seal():
    s=data()
    assert len(s['body'])==15 and len(KEY)==18
    B.mkdir(exist_ok=False)
    d.write(B/'snapshot.json',s)
    d.write(PIN,dict(when=d.utc(),files={p.name:d.sha(p) for p in FILES},snap=d.sha(B/'snapshot.json'),
                      order=ORDER,key=KEY,cap=7))
def pinned():
    g=d.read(PIN)
    assert g['key']==KEY and g['order']==ORDER and g['cap']==7
    assert g['files']=={p.name:d.sha(p)for p in FILES}
    assert g['snap']==d.sha(B/'snapshot.json')
    return d.read(B/'snapshot.json')
def choice():
    r,path=last('pick')
    return None if not ok(r) else validate('pick',(path/'values.json').read_bytes())
def message(k):
    s=pinned()
    if k=='pick':
        return '这是可选段落的目录。请为另一个只读项目规则和你选中段落的答题者选至多7个最有用的段落。只返回 JSON 字符串数组，段号要补齐前缀如 def.1，整份 lit 用 lit。不答题。不得使用工具、访问文件或网络。\n'+s['menu']+'\n'+s['tasks'],''
    choose=list(s['body']) if k=='all' else [] if k=='entry' else choice()
    assert choose is not None
    source=s['rules']+''.join(v for n,v in s['body'].items()if n in choose)
    return '项目材料开始\n'+source+'项目材料结束\n'+s['tasks']+'只返回一个一维 JSON 数组，按题号填 18 个整数或短字符串。整数编号不保留前导零，不知填 ?。禁止解释或使用工具。\n',source
def validate(k,raw):
    if k!='pick':return fill.decode(raw)
    try:a=json.loads(raw)
    except (ValueError,UnicodeError):return None
    if isinstance(a,list)and len(a)<=7 and all(type(x)is str and x in pinned()['body']for x in a)and len(set(a))==len(a):return a
def ok(r):return not(r['exit']or r['extra']or r.get('aborted'))and r['valid']
def last(k):
    folder=B/(k+'2')if (B/(k+'2')).is_dir()else B/(k+'1')
    r=d.read(folder/'run.json')
    assert (r['provider'],r['endpoint'],r['model'])==ROUTE
    if r['valid']:assert r['sha']==d.sha(folder/'values.json')
    return r,folder
def ask_one(k,n):
    slot=B/(k+str(n))
    content=message(k)[0].encode()
    if slot.exists():
        rec=d.read(slot/'run.json')
        assert rec['input']==sha(content)
        return rec
    if d.free()<2820:raise SystemExit('low RAM. No dispatch')
    with tempfile.TemporaryDirectory(prefix='o1_select_')as cwd:
        args,route=d.route(cwd)
        assert (route['provider'],route['endpoint'],route['model'])==ROUTE
        if d.free()<2820:raise SystemExit('lost slot. No dispatch')
        slot.mkdir(exist_ok=False)
        rec=dict(**route,when=d.utc(),input=sha(content),peak=0,minimum=d.free(),reserve=1800,timeout=480,limit=910)
        d.write(slot/'start.json',rec)
        with tempfile.TemporaryFile()as out,tempfile.TemporaryFile()as err:
            start=time.monotonic()
            proc=subprocess.Popen(args+['--permission-mode','read-only','--approval-policy','never','-'],
                   cwd=cwd,stdin=subprocess.PIPE,stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW)
            try:
                child=psutil.Process(proc.pid)
                proc.stdin.write(content)
                proc.stdin.close()
                while proc.poll()is None:
                    rec['minimum']=min(rec['minimum'],d.free())
                    try:
                        rss=sum(p.memory_info().rss for p in [child,*child.children(recursive=True)])/2**20
                        rec['peak']=max(rec['peak'],round(rss,2))
                    except psutil.NoSuchProcess:pass
                    if rec['minimum']<1800 or rec['peak']>910 or time.monotonic()-start>480:
                        rec['aborted']='resource or timeout'
                        break
                    time.sleep(.4)
            finally:
                if proc.poll()is None:d.release(proc)
                rec.update(exit=proc.wait(timeout=25),seconds=round(time.monotonic()-start,2),end=d.utc())
            out.seek(0)
            raw=out.read().strip()
            err.seek(0)
            log=err.read().lower()
            flags=[x for x in ('429','billing','timeout','network error','overloaded','quota','unauthorized')if x.encode()in log]
            rec.update(bytes=len(raw),sha=sha(raw),extra=len(list(Path(cwd).iterdir())),valid=validate(k,raw)is not None,diag=flags)
            if rec['valid']:
                with (slot/'values.json').open('xb')as f:f.write(raw)
            d.write(slot/'run.json',rec)
            print(k,n,rec['exit'],rec['valid'],rec['minimum'],rec['peak'],flags,flush=True)
            return rec
def ask():
    assert not(B/'close.json').exists()
    for k in ORDER:
        if k=='chosen'and choice()is None:continue
        r=ask_one(k,1)
        if not r['bytes']and (r['exit']or r.get('aborted')):ask_one(k,2)
    d.write(B/'close.json',dict(when=d.utc(),receipts={p.parent.name:d.sha(p)for p in B.glob('*/run.json')}))
def check():
    s=pinned()
    c=d.read(B/'close.json')['receipts']
    assert c=={p.parent.name:d.sha(p)for p in B.glob('*/run.json')}
    enc=h.offline_encoding()
    count=lambda v:len(enc.encode_ordinary(v))
    print('snapshot=live',s==data(),'chosen',choice())
    tally={}
    for k in ORDER:
        if k=='chosen'and choice()is None:continue
        text,source=message(k)
        r,folder=last(k)
        used=[p for p in c if p.startswith(k)]
        assert len(used) in (1,2) and (k+'1')in used
        for item in used:
            v=d.read(B/item/'run.json')
            assert (v['provider'],v['endpoint'],v['model'])==ROUTE and v['input']==sha(text.encode())
            if len(used)==2 and item==k+'1':assert not v['bytes'] and (v['exit']or v.get('aborted'))
        if not ok(r):
            print(k,'missing',r['exit'],r.get('diag'))
            continue
        raw=(folder/'values.json').read_bytes()
        xs=validate(k,raw)
        tally[k]=(count(source),count(text)*len(used),count(raw.decode()))
        if k=='pick':print(k,tally[k]);continue
        errors=[];absent=[]
        for n,(x,y)in enumerate(zip(xs,KEY,strict=True),1):
            if str(x).strip()!=str(y):(absent if str(x).strip()in ('?','') else errors).append(n)
        print(k,tally[k],18-len(errors)-len(absent),'wrong',errors,'unknown',absent,'values',xs)
    if 'chosen'in tally:print('with chooser',tuple(map(sum,zip(tally['pick'],tally['chosen']))))
if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2
    {'seal':seal,'ask':ask,'check':check}[sys.argv[1]]()
