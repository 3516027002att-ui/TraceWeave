"""Independent fixed-format actions for the revised compact instructions."""
from pathlib import Path
import os,sys
import weights as prior
D,d,h,dr=prior.D,prior.d,prior.h,prior.dr
B=D/'边界'
S=D/'边界前.json'
ORDER=['prev','CN','live']
KEY=['# done br6','! br6','fork_turns=none',1,1,0,8,0,0,1,0,2,0,0,2,3,50,0]
FILES=[Path(__file__),D/'边界前.md',D/'边界题.txt',D/'边界中文.txt',*prior.FILES]
def files():
    m={p.name:d.sha(p)for p in FILES}
    assert len(m)==len(FILES)
    return m
def body():
    x=dict(prev=prior.pin()['mix'],CN=(D/'边界中文.txt').read_text(encoding='utf8'),live=prior.prior.old.body()['EN'])
    assert all(len([v for v in y.splitlines()if v])==23 for y in x.values())
    return x
def seal():
    assert not S.exists() and len(KEY)==18
    assert len((D/'边界题.txt').read_text(encoding='utf8').splitlines())==19
    packet=body()
    pins=files()
    if B.exists():
        assert list(B.iterdir())==[B/'snapshot.json']
        assert d.sha(B/'snapshot.json')=='c856055a9d40d139ee5470dadd4c7d7790b9db2802a499e7b0e7780d27110916'
        assert d.read(B/'snapshot.json')==packet
    else:
        B.mkdir(exist_ok=False)
        d.write(B/'snapshot.json',packet)
    d.write(S,dict(utc=d.utc(),snap=d.sha(B/'snapshot.json'),files=pins,order=ORDER,key=KEY))
    print('sealed',d.sha(S),flush=True)
def pin():
    p=d.read(S)
    assert p['key']==KEY and p['order']==ORDER and p['files']==files()
    assert p['snap']==d.sha(B/'snapshot.json')
    return d.read(B/'snapshot.json')
def message(k):
    text=pin()[k]
    return '参考材料开始\n'+text+'参考材料结束\n'+(D/'边界题.txt').read_text(encoding='utf8'),text
def check():
    from tokenizers import Tokenizer
    import compare
    os.environ['TOKENIZERS_PARALLELISM']='false'
    assert d.sha(compare.DEFAULT)=='fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927'
    tk=Tokenizer.from_file(str(compare.DEFAULT))
    tk.no_truncation()
    tk.no_padding()
    enc=h.offline_encoding()
    def count(s):return [len(enc.encode_ordinary(s)),len(tk.encode(s,add_special_tokens=False).ids)]
    print('live',body()==pin())
    closed=d.read(B/'close.json')['receipts']
    assert closed=={p.parent.name:d.sha(p)for p in B.glob('*/run.json')}
    assert all(a[:-1]in ORDER and a[-1]in '12' for a in closed)
    scores={}
    for k in ORDER:
        prompt,s=message(k)
        attempts={key for key in closed if key[:-1]==k}
        assert attempts in ({k+'1'},{k+'1',k+'2'})
        for a in attempts:
            rec=d.read(B/a/'run.json')
            assert (rec['provider'],rec['endpoint'],rec['model'])==dr.ROUTE
            assert rec['input']==dr.sha(prompt.encode())
            if len(attempts)==2 and a==k+'1':assert not rec['bytes']and(rec['exit']or rec.get('aborted'))
        v,p=dr.last(k)
        print(k,count(s),count(prompt),v['peak'],v['minimum'],v['diag'])
        if not dr.ok(v):
            print(k,'missing')
            continue
        xs=dr.validate(k,(p/'values.json').read_bytes())
        miss={n:(x,y)for n,(x,y)in enumerate(zip(xs,KEY,strict=True),1)if str(x).strip()!=str(y)}
        scores[k]=set(miss)
        print('right',len(KEY)-len(miss),'miss',miss)
    if 'CN'in scores and 'live'in scores:
        print('CN only',sorted(scores['live']-scores['CN']),'live only',sorted(scores['CN']-scores['live']))
if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2
    dr.B,dr.ORDER,dr.message,dr.pinned=B,ORDER,message,pin
    {'seal':seal,'ask':dr.ask,'check':check}[sys.argv[1]]()
