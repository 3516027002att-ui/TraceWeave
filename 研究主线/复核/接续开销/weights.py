"""Audit the changed aggregation clause against exact rational calculations."""
from fractions import Fraction
from pathlib import Path
import re,sys
import replay as prior
D,d,h,dr=prior.D,prior.d,prior.h,prior.dr
B=D/'等权'
S=D/'等权前.json'
ORDER=['old','CN','mix']
def scores():
    q=(D/'等权题.txt').read_text(encoding='utf8').splitlines()
    result=[]
    for i,s in enumerate(q[2:10],1):
        assert s.startswith('%02d '%i)
        pairs=[tuple(map(int,x))for x in re.findall(r'\((\d+)/(\d+)\)',s)]
        assert len(pairs)>=2 and all(0<=a<=b and b>0 for a,b in pairs)
        equal=100*sum(Fraction(a,b)for a,b in pairs)/len(pairs)
        u,v=map(sum,zip(*pairs))
        pooled=100*Fraction(u,v)
        assert equal.denominator==1 and abs(equal-pooled)>1
        result.append([int(equal),str(pooled)])
    return result
KEY=[x for x,_ in scores()]+['# done fx2','! fx2',0,0,0,3,1,0,1,0]
FILES=[Path(__file__),D/'等权前.md',D/'等权题.txt',D/'等权中文.txt',*prior.FILES]
def files():return {p.name:d.sha(p) for p in FILES}
def body():
    frozen=prior.pin()
    mix=prior.old.body()['EN']
    zh=(D/'等权中文.txt').read_text(encoding='utf8')
    assert len([s for s in zh.splitlines()if s])==23
    assert frozen['EN'].replace(', context macro. Empty','. 宏平均按情境等权，禁合并计数。Empty')==mix
    assert frozen['CN'].replace('情境宏平均。','宏平均按情境等权，禁合并计数。')==zh
    return dict(old=frozen['EN'],CN=zh,mix=mix)
def seal():
    assert len(files())==len(FILES) and not S.exists()and not B.exists()
    assert KEY[:8]==[50,50,50,40,50,60,50,40]
    data=body()
    B.mkdir(exist_ok=False)
    d.write(B/'snapshot.json',data)
    d.write(S,dict(utc=d.utc(),snap=d.sha(B/'snapshot.json'),files=files(),order=ORDER,key=KEY,contrasts=scores()))
def pin():
    a=d.read(S)
    assert a['files']==files() and a['order']==ORDER and a['key']==KEY and a['contrasts']==scores()
    assert d.sha(B/'snapshot.json')==a['snap']
    return d.read(B/'snapshot.json')
def message(k):
    s=pin()[k]
    return '参考材料开始\n'+s+'参考材料结束\n'+(D/'等权题.txt').read_text(encoding='utf8'),s
def check():
    from tokenizers import Tokenizer
    assert d.sha(prior.old.prev.DEFAULT)=='fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927'
    tk=Tokenizer.from_file(str(prior.old.prev.DEFAULT))
    tk.no_padding()
    tk.no_truncation()
    e=h.offline_encoding()
    def cost(s):return len(e.encode_ordinary(s)),len(tk.encode(s,add_special_tokens=False).ids)
    print('live',pin()['mix']==prior.old.body()['EN'])
    closed=d.read(B/'close.json')['receipts']
    assert closed=={p.parent.name:d.sha(p)for p in B.glob('*/run.json')}
    assert all(a[:-1]in ORDER and a[-1]in '12'for a in closed)
    print('equal/pooled',scores())
    right={}
    for k in ORDER:
        prompt,s=message(k)
        names={p for p in closed if p[:-1]==k}
        assert names in ({k+'1'},{k+'1',k+'2'})
        for name in names:
            v=d.read(B/name/'run.json')
            assert (v['provider'],v['endpoint'],v['model'])==dr.ROUTE and v['input']==dr.sha(prompt.encode())
            if len(names)==2 and name==k+'1':assert not v['bytes']and(v['exit'] or v.get('aborted'))
        r,folder=dr.last(k)
        print(k,len(names),cost(s),cost(prompt),r['minimum'],r['peak'],r.get('diag'))
        if not dr.ok(r):
            print('missing',k)
            continue
        xs=dr.validate(k,(folder/'values.json').read_bytes())
        right[k]={i for i,(x,y)in enumerate(zip(xs,KEY,strict=True),1)if str(x).strip()==str(y)}
        print('correct',len(right[k]),'aggregation',sum(n<=8 for n in right[k]),'miss',[(n,x,KEY[n-1])for n,x in enumerate(xs,1)if n not in right[k]])
    if 'CN'in right and 'mix'in right:
        print('CN only',sorted(right['CN']-right['mix']),'mix only',sorted(right['mix']-right['CN']))
if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2
    dr.B,dr.ORDER,dr.message,dr.pinned=B,ORDER,message,pin
    {'seal':seal,'ask':dr.ask,'check':check}[sys.argv[1]]()
