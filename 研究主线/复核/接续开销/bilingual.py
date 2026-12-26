"""Paired fresh questions on equivalent compact reference notes. All requests sealed, no tool use by answerers."""
from pathlib import Path
import sys,os
from io import StringIO
from contextlib import redirect_stdout
import select_parts as driver
d,h,D=driver.d,driver.h,driver.D
B=D/'双语'
S=D/'双语前.json'
order=['CN','EN','none']
key=['all','test,ops','# done tiger',0,1,0,0,1,4,12,60,'B',147,'9613e9',3,'cut',1,'I']
files=[Path(__file__),D/'双语前.md',D/'双语中文.txt',D/'双语题.txt',Path(driver.__file__),Path(driver.fill.__file__),Path(d.__file__)]
driver.B=B
driver.ORDER=order
driver.PIN=S

def build():
    s=StringIO()
    with redirect_stdout(s):h.main(['all'])
    en=(h.ROOT/'AGENTS.md').read_text(encoding='utf8')+h.lines(h.NOTES['aim'])[1]+'\n'+s.getvalue()
    cn=(D/'双语中文.txt').read_text(encoding='utf8')
    assert len([v for v in cn.splitlines()if v])==len([v for v in en.splitlines()if v])==23
    return dict(EN=en,CN=cn,none='')
def seal():
    bodies=build()
    B.mkdir(exist_ok=False)
    d.write(B/'snapshot.json',bodies)
    d.write(S,dict(utc=d.utc(),snap=d.sha(B/'snapshot.json'),files={p.name:d.sha(p) for p in files},order=order,key=key))
def pinned():
    pin=d.read(S)
    assert pin['key']==key and pin['order']==order and len(key)==18
    assert pin['files']=={p.name:d.sha(p)for p in files}
    assert pin['snap']==d.sha(B/'snapshot.json')
    return d.read(B/'snapshot.json')
def message(k):
    s=pinned()[k]
    return '参考材料开始\n'+s+'参考材料结束\n'+(D/'双语题.txt').read_text(encoding='utf8'),s
driver.message=message
driver.pinned=pinned
def check():
    import json
    import compare
    os.environ['TOKENIZERS_PARALLELISM']='false'
    from tokenizers import Tokenizer
    assert d.sha(compare.DEFAULT)=='fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927'
    enc=Tokenizer.from_file(str(compare.DEFAULT))
    enc.no_padding()
    enc.no_truncation()
    lex=h.offline_encoding()
    def counts(text):return [len(lex.encode_ordinary(text)),len(enc.encode(text,add_special_tokens=False).ids)]
    bodies=pinned()
    print('current',bodies==build())
    c=d.read(B/'close.json')['receipts']
    assert c=={p.parent.name:d.sha(p)for p in B.glob('*/run.json')}
    result={}
    for name in order:
        prompt,body=message(name)
        lengths=[counts(line) for line in body.splitlines()if line]
        print(name,'sum',list(map(sum,zip(*lengths))),'combined',counts(body),'input',counts(prompt))
        r,folder=driver.last(name)
        for token in [k for k in c if k.startswith(name)]:
            v=d.read(B/token/'run.json')
            assert v['input']==driver.sha(prompt.encode()) and (v['provider'],v['endpoint'],v['model'])==driver.ROUTE
            if token==name+'1'and name+'2'in c:assert not v['bytes'] and (v['exit'] or v.get('aborted'))
        if not driver.ok(r):
            print(name,'missing sample',r['exit'],r.get('diag'));continue
        xs=json.loads((folder/'values.json').read_bytes())
        result[name]=[str(x).strip()==str(y)for x,y in zip(xs,key,strict=True)]
        print('correct',sum(result[name]),'discrepancies',[(n+1,x,key[n])for n,x in enumerate(xs) if not result[name][n]],'spaced',[n+1 for n,x in enumerate(xs)if str(x).strip()!=str(x)])
    if 'EN' in result and 'CN' in result:
        for a,b in [('CN','EN'),('EN','CN')]:
            print(a,'only',[n for n,(x,y)in enumerate(zip(result[a],result[b],strict=True),1)if x and not y])

if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2
    {'seal':seal,'ask':driver.ask,'check':check}[sys.argv[1]]()
