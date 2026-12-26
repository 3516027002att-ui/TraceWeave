"""Closed-book operations. All scoring is local, on strings, after receipt closure."""
from pathlib import Path
import inspect, os, sys
import packet as old
D,h,d,dr=old.D,old.h,old.d,old.dr
B=D/'回放'
S=D/'回放前.json'
ORDER=['EN','blank','old','CN','rules']
KEY=['# done reed4','! glint9','# done reed40','! reed4','# done glint9','! glint90','# done reed4','def',0,0,0,0,0,'actual',1,0,50,0]
START=['! reed4','! reed40']
WANT=[{'reed40'},{'reed40','glint9'},{'glint9'},{'reed4','glint9'},{'reed4'},{'reed4','glint90'},{'glint90'}]
FILES=[Path(__file__),D/'回放前.md',D/'回放题.txt',D/'回放中文.txt',*old.FILES]
dr.B,dr.ORDER=B,ORDER
def files():
    return {p.name:d.sha(p)for p in FILES}
def body():
    en=old.body()['EN']
    cn=(D/'回放中文.txt').read_text(encoding='utf8')
    assert len([l for l in cn.splitlines() if l])==len([l for l in en.splitlines() if l])==23
    return dict(EN=en,blank='',old=old.pin()['EN'],CN=cn,rules=(h.ROOT/'AGENTS.md').read_text(encoding='utf8'))
def parser():
    return dr.sha(inspect.getsource(h.pending).encode())
def seal():
    assert not S.exists() and not B.exists() and len(files())==len(FILES)
    assert replay(KEY)==([True]*7,[True]*7)
    assert not replay(['# reed4',*KEY[1:]])[0][0]
    data=body()
    B.mkdir(exist_ok=False)
    d.write(B/'snapshot.json',data)
    d.write(S,dict(utc=d.utc(),snap=d.sha(B/'snapshot.json'),files=files(),order=ORDER,key=KEY,parser=parser()))
def pin():
    r=d.read(S)
    assert r['key']==KEY and len(KEY)==18 and r['order']==ORDER
    assert r['files']==files() and r['snap']==d.sha(B/'snapshot.json') and r['parser']==parser()
    return d.read(B/'snapshot.json')
def message(k):
    s=pin()[k]
    return '参考材料开始\n'+s+'参考材料结束\n'+(D/'回放题.txt').read_text(encoding='utf8'),s
dr.pinned,dr.message=pin,message
def replay(ans):
    def ok(seq,i):
        if any(len(t.splitlines())!=1 for t in seq):return False
        try:return {k for k,v in h.pending(START+seq).items()if v}==WANT[i]
        except ValueError:return False
    a=[str(x).strip()for x in ans[:7]]
    return ([ok(KEY[:i]+[s],i)for i,s in enumerate(a)],[ok(a[:i+1],i)for i in range(7)])
def check():
    os.environ['TOKENIZERS_PARALLELISM']='false'
    from tokenizers import Tokenizer
    assert d.sha(old.prev.DEFAULT)=='fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927'
    tk=Tokenizer.from_file(str(old.prev.DEFAULT))
    tk.no_padding()
    tk.no_truncation()
    e=h.offline_encoding()
    def cost(s):return len(e.encode_ordinary(s)),len(tk.encode(s,add_special_tokens=False).ids)
    print('live',pin()==body())
    closed=d.read(B/'close.json')['receipts']
    assert closed=={p.parent.name:d.sha(p)for p in B.glob('*/run.json')}
    assert all(a[:-1]in ORDER and a[-1]in '12' for a in closed)
    allright={}
    for k in ORDER:
        prompt,s=message(k)
        names={p for p in closed if p[:-1]==k}
        assert names in ({k+'1'},{k+'1',k+'2'})
        for name in names:
            r=d.read(B/name/'run.json')
            assert (r['provider'],r['endpoint'],r['model'])==dr.ROUTE and r['input']==dr.sha(prompt.encode())
            if len(names)==2 and name==k+'1':assert not r['bytes']and(r['exit']or r.get('aborted'))
        r,folder=dr.last(k)
        print(k,len(names),cost(s),cost(prompt),r['minimum'],r['peak'],r.get('diag'))
        if not dr.ok(r):
            print('missing',k)
            continue
        raw=(folder/'values.json').read_bytes()
        assert dr.sha(raw)==r['sha']
        xs=dr.validate(k,raw)
        right={i for i,(x,y)in enumerate(zip(xs,KEY,strict=True),1)if str(x).strip()==str(y)}
        allright[k]=right
        print('correct',len(right),'blanks',sum(str(x).strip()=='?'for x in xs),
              'miss',[(n,x,KEY[n-1])for n,x in enumerate(xs,1)if n not in right])
        print('actions single/chain',*[(''.join(str(int(ok))for ok in row),sum(row)) for row in replay(xs)])
    if 'CN'in allright and 'EN'in allright:
        print('CN only',sorted(allright['CN']-allright['EN']),'EN only',sorted(allright['EN']-allright['CN']))
if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2
    {'seal':seal,'ask':dr.ask,'check':check}[sys.argv[1]]()
