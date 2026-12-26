"""Check the 23 live instructions as one packet. Historical short-answer runners stay read-only."""
from pathlib import Path
import sys,os,json,hashlib
import brief as prev
dr,d,h,D=prev.dr,prev.d,prev.h,prev.D
B=D/'对读'
S=D/'对读前.json'
FILES=[Path(__file__),D/'对读前.md',D/'对读题.txt',D/'对读中文.txt',Path(prev.__file__),Path(dr.__file__),
       Path(dr.fill.__file__),Path(prev.bi.__file__),Path(d.__file__),Path(dr.fill.r.__file__),D/'compare.py']
ORDER=['EN','none','rules','CN']
KEY=[0,'dsh','lead',1,0,2,'# done qos8','XY',1,0,0,0,231,224,0,0,'macro','diagnosis']
dr.B=B
dr.ORDER=ORDER
def body():
    en=prev.bi.build()['EN']
    cn=(D/'对读中文.txt').read_text(encoding='utf8')
    assert len([l for l in cn.splitlines()if l])==len([l for l in en.splitlines()if l])==23
    return dict(none='',EN=en,CN=cn,rules=(h.ROOT/'AGENTS.md').read_text(encoding='utf8'))
def files():return {p.name:d.sha(p) for p in FILES}
def seal():
    assert not S.exists() and not B.exists()
    assert len(KEY)==18 and len(set(p.name for p in FILES))==len(FILES)
    B.mkdir(exist_ok=False)
    d.write(B/'snapshot.json',body())
    d.write(S,dict(utc=d.utc(),snap=d.sha(B/'snapshot.json'),files=files(),order=ORDER,key=KEY))
def pin():
    r=d.read(S)
    assert r['key']==KEY and len(KEY)==18 and r['order']==ORDER
    assert r['files']==files() and r['snap']==d.sha(B/'snapshot.json')
    return d.read(B/'snapshot.json')
def message(k):
    s=pin()[k]
    return '参考材料开始\n'+s+'参考材料结束\n'+(D/'对读题.txt').read_text(encoding='utf8'),s
dr.pinned=pin
dr.message=message
def check():
    os.environ['TOKENIZERS_PARALLELISM']='false'
    from tokenizers import Tokenizer
    assert d.sha(prev.DEFAULT)=='fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927'
    tk=Tokenizer.from_file(str(prev.DEFAULT))
    tk.no_padding()
    tk.no_truncation()
    enc=h.offline_encoding()
    def cost(s):return len(enc.encode_ordinary(s)),len(tk.encode(s,add_special_tokens=False).ids)
    frozen=pin()
    closed=d.read(B/'close.json')['receipts']
    assert closed=={p.parent.name:d.sha(p)for p in B.glob('*/run.json')}
    assert all(a[:-1]in ORDER and a[-1]in '12' for a in closed)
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
        print(k,len(names),'sum',list(map(sum,zip(*(cost(z)for z in s.splitlines()if z)))),cost(s),cost(prompt),r['minimum'],r['peak'],r.get('diag'))
        if not dr.ok(r):
            print('missing',k)
            continue
        raw=(folder/'values.json').read_bytes()
        assert dr.sha(raw)==r['sha']
        xs=dr.validate(k,raw)
        ok={i for i,(x,y)in enumerate(zip(xs,KEY,strict=True),1)if str(x).strip()==str(y)}
        right[k]=ok
        print('correct',len(ok),'blanks',sum(str(x).strip()=='?' for x in xs),'miss',[(n,x,KEY[n-1])for n,x in enumerate(xs,1)if n not in ok])
    if 'EN'in right and 'CN'in right:print('CN only',sorted(right['CN']-right['EN']),'EN only',sorted(right['EN']-right['CN']))
if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2
    {'seal':seal,'ask':dr.ask,'check':check}[sys.argv[1]]()
