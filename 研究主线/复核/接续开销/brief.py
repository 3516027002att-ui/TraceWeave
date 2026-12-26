"""Sealed short-answer check of the active notes. Only ask uses the verified remote runner."""
import sys,json,os
from pathlib import Path
import select_parts as dr
import bilingual as bi
from compare import DEFAULT
d,h,D=dr.d,dr.h,dr.D
B=D/'末稿'
S=D/'末稿前.json'
ORDER=['empty','full','rules']
KEY=['fork_turns=none','opencode-free',0,3,92,0,'! iris','all',0,0,0,1,124,'P',50,'text',0,200]
FILES=[Path(__file__),D/'末稿前.md',D/'末稿题.txt',Path(dr.__file__),Path(dr.fill.__file__),Path(bi.__file__),Path(d.__file__)]
dr.B=B
dr.ORDER=ORDER
def body():
    return dict(empty='',full=bi.build()['EN'],rules=(h.ROOT/'AGENTS.md').read_text(encoding='utf8'))
def seal():
    assert not S.exists() and not B.exists()
    texts=body()
    B.mkdir(exist_ok=False)
    d.write(B/'snapshot.json',texts)
    d.write(S,dict(utc=d.utc(),snap=d.sha(B/'snapshot.json'),files={p.name:d.sha(p)for p in FILES},order=ORDER,key=KEY))
def pin():
    r=d.read(S)
    assert r['key']==KEY and len(KEY)==18 and r['order']==ORDER
    assert r['files']=={p.name:d.sha(p)for p in FILES} and r['snap']==d.sha(B/'snapshot.json')
    return d.read(B/'snapshot.json')
def message(k):
    s=pin()[k]
    return '参考材料开始\n'+s+'参考材料结束\n'+(D/'末稿题.txt').read_text(encoding='utf8'),s
dr.pinned=pin
dr.message=message
def check():
    os.environ['TOKENIZERS_PARALLELISM']='false'
    from tokenizers import Tokenizer
    assert d.sha(DEFAULT)=='fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927'
    tk=Tokenizer.from_file(str(DEFAULT))
    tk.no_padding()
    tk.no_truncation()
    enc=h.offline_encoding()
    def cost(s):return len(enc.encode_ordinary(s)),len(tk.encode(s,add_special_tokens=False).ids)
    frozen=pin()
    closed=d.read(B/'close.json')['receipts']
    assert closed=={p.parent.name:d.sha(p)for p in B.glob('*/run.json')}
    print('live',frozen==body())
    right={}
    for k in ORDER:
        prompt,s=message(k)
        names=[p for p in closed if p.startswith(k)]
        assert set(names)in ({k+'1'},{k+'1',k+'2'})
        for name in names:
            r=d.read(B/name/'run.json')
            assert (r['provider'],r['endpoint'],r['model'])==dr.ROUTE and r['input']==dr.sha(prompt.encode())
            if len(names)==2 and name==k+'1':assert not r['bytes']and(r['exit'] or r.get('aborted'))
        r,folder=dr.last(k)
        print(k,len(names),cost(s),cost(prompt),r['minimum'],r['peak'],r.get('diag'))
        if not dr.ok(r):
            print('missing',k)
            continue
        raw=(folder/'values.json').read_bytes()
        assert dr.sha(raw)==r['sha']
        xs=json.loads(raw)
        ok={i for i,(x,y)in enumerate(zip(xs,KEY,strict=True),1)if str(x).strip()==str(y)}
        right[k]=ok
        print('correct',len(ok),sorted(ok),'miss',[(n,x,KEY[n-1])for n,x in enumerate(xs,1)if n not in ok])
    if 'rules' in right and 'full' in right:print('rules only',sorted(right['rules']-right['full']))
if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2
    {'seal':seal,'ask':dr.ask,'check':check}[sys.argv[1]]()
