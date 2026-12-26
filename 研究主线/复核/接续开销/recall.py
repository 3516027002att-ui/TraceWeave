"""Fixed-input execution checks. All runs isolated, no live project data or model file access."""
from pathlib import Path
from contextlib import redirect_stdout
from io import StringIO
import json,sys,re,psutil,subprocess,time,tempfile,hashlib
from compare import hot as h,HERE as D
sys.path.insert(0,str(D.parent/'原表与摘录'))
import dispatch as d
BASE=D/'操作题'
SEAL=D/'操作题前.json'
KEY='ABAB BABA BB AA BABA BB AA BABA BB AB AA BB'.replace(' ','')
ORDER=('EN','empty','live','CN')
assert len(KEY)==32
def sha(s):return hashlib.sha256(s).hexdigest()
def build():
    source=(D/'中英对照.json').read_bytes()
    assert sha(source)=='e458725848a971c634669279bfb80eb8936333ebbab2d7198ef51f85f0c10d31'
    historical=json.loads(source)
    def lang(n):return '\n'.join(a[n] for items in historical.values()for a in items)
    sink=StringIO()
    with redirect_stdout(sink):h.notes(['def','ops','test','lit'])
    aim=h.lines(h.NOTES['aim'])[1]
    live=(h.ROOT/'AGENTS.md').read_text(encoding='utf8')+'\n'+aim+'\n'+sink.getvalue()
    tests=(D/'操作题.txt').read_text(encoding='utf8')
    assert re.findall(r'^([0-9]{2}) ',tests,re.M)==[f'{j:02}' for j in range(1,33)]
    return {k:'仅供答题的参考资料开始\n'+s+'\n参考资料结束\n'+tests for k,s in
            [('EN',lang(1)),('empty',''),('live',live),('CN',lang(0))]}
def seal():
    BASE.mkdir(exist_ok=False)
    reports={}
    for name,text in build().items():
        p=BASE/(name+'.txt')
        with p.open('xb')as f:f.write(text.encode())
        reports[name]=d.sha(p)
    d.write(SEAL,dict(when=d.utc(),key=KEY,order=list(ORDER),inputs=reports,files={
        p.name:d.sha(p) for p in [Path(__file__),D/'操作题前.md',D/'操作题.txt',D/'中英对照.json',Path(d.__file__)]}))
    print('sealed',KEY)
def check():
    s=d.read(SEAL)
    assert s['order']==list(ORDER)and s['key']==KEY
    for p in (Path(__file__),D/'操作题前.md',D/'操作题.txt',D/'中英对照.json',Path(d.__file__)):
        assert d.sha(p)==s['files'][p.name]
    for n,x in s['inputs'].items():assert d.sha(BASE/(n+'.txt'))==x
    return s
def collect(n,attempt):
    seal=check()
    dest=BASE/(n+str(attempt))
    if dest.exists():return d.read(dest/'run.json')
    if d.free()<2820:raise SystemExit('No slot. No dispatch.')
    prompt=(BASE/(n+'.txt')).read_bytes()
    with tempfile.TemporaryDirectory(prefix='o1_read_') as cwd:
        args,route=d.route(cwd)
        assert (route['provider'],route['endpoint'],route['model'])==('opencode-free','https://opencode.ai/inference/go/v1','deepseek-v4.1-flash')
        assert d.free()>=2820 and sha(prompt)==seal['inputs'][n]
        dest.mkdir(exist_ok=False)
        rep=dict(**route,when=d.utc(),input=sha(prompt),minimum=d.free(),peak=0,limit=910,reserve=1800,timeout=480)
        d.write(dest/'start.json',rep)
        tic=time.monotonic()
        with tempfile.TemporaryFile()as log:
            p=subprocess.Popen(args+['--permission-mode','read-only','--approval-policy','never','-'],
              cwd=cwd,stdin=subprocess.PIPE,stdout=log,stderr=subprocess.DEVNULL,creationflags=subprocess.CREATE_NO_WINDOW)
            try:
                pr=psutil.Process(p.pid)
                p.stdin.write(prompt)
                p.stdin.close()
                while p.poll()is None:
                    rep['minimum']=min(rep['minimum'],d.free())
                    try:rep['peak']=max(rep['peak'],round(sum(c.memory_info().rss for c in [pr,*pr.children(recursive=True)])/2**20,2))
                    except psutil.NoSuchProcess:pass
                    if rep['minimum']<1800 or rep['peak']>910 or time.monotonic()-tic>480:
                        rep['aborted']='resource or timeout'
                        break
                    time.sleep(.5)
            finally:
                if p.poll()is None:d.release(p)
                rep.update(exit=p.wait(timeout=25),seconds=round(time.monotonic()-tic,2),end=d.utc())
            log.seek(0)
            raw=log.read().strip()
            rep.update(bytes=len(raw),sha=sha(raw),extra=len(list(Path(cwd).iterdir())))
            if re.fullmatch(rb'[AB]{32}',raw):
                with (dest/'output.txt').open('xb')as f:f.write(raw)
                rep['format']='exact'
            else:rep['format']='invalid'
            d.write(dest/'run.json',rep)
            print(n,attempt,rep['exit'],rep['format'],rep['peak'],rep['minimum'],flush=True)
            return rep
def ask():
    for n in ORDER:
        r=collect(n,1)
        if not r['bytes']and (r['exit']or r.get('aborted')):collect(n,2)
    path=BASE/'close.json'
    if not path.exists():d.write(path,dict(when=d.utc(),receipts={v.parent.name:d.sha(v)for v in BASE.glob('*/run.json')}))
def grade():
    check()
    pins=d.read(BASE/'close.json')['receipts']
    a={}
    for n in ORDER:
        pick=n+'2'if n+'2'in pins else n+'1'
        for x in [n+'1',pick]:
            r=BASE/x/'run.json'
            assert d.sha(r)==pins[x]
            v=d.read(r)
            assert v['input']==d.sha(BASE/(n+'.txt'))
            assert (v['provider'],v['endpoint'],v['model'])==('opencode-free','https://opencode.ai/inference/go/v1','deepseek-v4.1-flash')
        if v['format']!='exact' or v.get('aborted')or v['exit']or v['extra']:
            print(n,'invalid');continue
        p=BASE/pick/'output.txt'
        assert d.sha(p)==v['sha']
        y=p.read_text(encoding='utf8')
        a[n]=[j for j,(u,w) in enumerate(zip(y,KEY,strict=True),1) if u!=w]
        print(n,len(KEY)-len(a[n]),a[n],y)
    if len(a)==4:
        print('live missed / CN correct / empty missed',sorted(set(a['live'])&set(a['empty'])-set(a['CN'])))
        print('shared success incl. empty',len(KEY)-len(set().union(*a.values())))
if __name__=='__main__':
    assert __debug__
    {'seal':seal,'ask':ask,'check':grade}[sys.argv[1]]()
