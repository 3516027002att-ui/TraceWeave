"""Run a different, sealed case set without modifying the archived fill.py or its inputs."""
from pathlib import Path
import sys
import fill as f
from io import StringIO
from contextlib import redirect_stdout
h=f.h
D=f.D
d=f.d
f.B=D/'迁移'
f.S=D/'迁移前.json'
f.ORDER=['parts','empty','all']
KEY=['GPT-Luna','max','dsh','/go/v1','v4.1-flash',3,0,0,67,0,1,0,1,0,2,1,2,50]
f.FILES=[Path(__file__),D/'迁移前.md',D/'迁移.txt',Path(f.__file__),Path(d.__file__),Path(f.r.__file__)]
def material():
    s=(h.ROOT/'AGENTS.md').read_text(encoding='utf8')+'\n'+h.lines(h.NOTES['aim'])[1]
    def add(args):
        out=StringIO()
        with redirect_stdout(out):h.notes(args)
        return s+'\n'+out.getvalue()
    return dict(empty='',parts=add(['def.2-4','ops','test.3-4']),all=add(['def','ops','test','lit']))
def seal():
    f.B.mkdir(exist_ok=False)
    hashes={}
    for k,text in material().items():
        p=f.B/(k+'.txt')
        with p.open('xb')as g:g.write(('项目规则引文开始\n'+text+'\n项目规则引文结束\n'+(D/'迁移.txt').read_text(encoding='utf8')).encode())
        hashes[k]=d.sha(p)
    d.write(f.S,dict(when=d.utc(),answer_key=KEY,order=f.ORDER,files={p.name:d.sha(p)for p in f.FILES},inputs=hashes))
def pins():
    s=d.read(f.S)
    assert s['answer_key']==KEY and s['order']==f.ORDER and len(KEY)==18
    assert s['files']=={p.name:d.sha(p)for p in f.FILES}
    assert s['inputs']=={k:d.sha(f.B/(k+'.txt'))for k in f.ORDER}
def check():
    pins()
    close=d.read(f.B/'close.json')['receipts']
    assert close=={p.parent.name:d.sha(p)for p in f.B.glob('*/run.json')}
    for k in f.ORDER:
        p=f.B/(k+'.txt')
        text=p.read_text(encoding='utf8').split('项目规则引文开始\n',1)[1].split('\n项目规则引文结束\n',1)[0]
        for a in range(1,3 if k+'2'in close else 2):
            folder=f.B/(k+str(a));v=d.read(folder/'run.json')
            assert v['input']==d.sha(p)
            assert (v['provider'],v['endpoint'],v['model'])==('opencode-free','https://opencode.ai/inference/go/v1','deepseek-v4.1-flash')
        if v['exit']or v['extra']or not v['valid']or v.get('aborted'):
            print(k,'invalid');continue
        raw=(folder/'values.json').read_bytes()
        assert f.r.sha(raw)==v['sha']
        misses=[];wrong=[]
        for i,(x,y)in enumerate(zip(f.decode(raw),KEY,strict=True),1):
            u,w=str(x).strip(),str(y)
            if i not in (4,5):u,w=u.casefold(),w.casefold()
            if u!=w:(misses if u in ('?','')else wrong).append(i)
        print(k,len(h.offline_encoding().encode_ordinary(text)),18-len(misses)-len(wrong),'missing',misses,'wrong',wrong,'current',material()[k]==text)
if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2
    f.pins=pins
    assert f.KEY[3:5]==['deepseek-v4.1-flash','https://opencode.ai/inference/go/v1']
    {'seal':seal,'ask':f.ask,'check':check}[sys.argv[1]]()
