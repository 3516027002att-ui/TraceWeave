"""Independent finite certificates, on saved decimal cosines and actual aligned token IDs."""
from pathlib import Path
from itertools import combinations, product
import json,hashlib
from fractions import Fraction as F
from tokenizers import Tokenizer
from cue_job import TK
D=Path(__file__).resolve().parent

def read(name,h):
    b=Path(name).read_bytes()
    assert hashlib.sha256(b).hexdigest()==h
    return b

def joint():
    tk=Tokenizer.from_str(read(TK,'fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927').decode())
    tk.no_truncation()
    tk.no_padding()
    p=json.loads(read(D/'原位续接/pack.json','659791a56e3423fd14abfbcb683852047d12ef1bce1a8312ac9a41566e933ce6'))['w17']['p'][9]
    root='from income inequality to tourism development'
    alts=[root,'from tourism development to income inequality',
          'to tourism development from income inequality','to income inequality from tourism development']
    ids=[tk.encode(p.replace(root,v,1),add_special_tokens=False).ids for v in alts]
    assert all(len(row)==234 for row in ids)
    mods=[{i for i,(a,b)in enumerate(zip(ids[0],x,strict=True)) if a!=b}for x in ids]
    N={164,165,167,168}
    P={163,166}
    assert mods==[set(),N,N|P,P]
    def supports(domain,labels):
        ans=[]
        for k in range(7):
            for S in map(frozenset,combinations(sorted(N|P),k)):
                if not any(T<=S for T in ans)and all(labels[i]==labels[0]or S&mods[i]for i in domain):
                    ans.append(S)
        return set(ans)
    single=lambda X:{frozenset([k])for k in X}
    assert supports([0,1],[1,-1])==single(N)
    all4=range(4)
    assert supports(all4,[1,-1,-1,1])==single(N)
    assert supports(all4,[1,1,-1,-1])==single(P)
    assert supports(all4,[1,-1,1,-1])=={frozenset(x)for x in product(N,P)}
    assert supports(all4,[0]*4)=={frozenset()}
    for k in [2,3,4]:
        for s in combinations(range(4),k):
            if len({i in (0,2) for i in s})==1:continue
            single_ok=any(not ({ids[i][j]for i in s if i in (0,2)} & {ids[i][j]for i in s if i in (1,3)}) for j in N|P)
            assert single_ok==(k==2)
            # Test separability on the *two orders*, independently of the saved score geometry.
            a=(1,-1,-1,1)
            b=(1,1,-1,-1)
            additive=any(all((c+u*a[i]+v*b[i])*a[i]*b[i]>0 for i in s)
                         for c,u,v in product((-1,0,1),repeat=3))
            assert additive==(k<4)
    print('two to four versions: 4 singleton supports -> 8 pairs. Fixed order/address fields 4,2,1.')
def sub(x,y):return tuple(a-b for a,b in zip(x,y,strict=True))
def cross(x,y):return x[0]*y[1]-x[1]*y[0]
def check():
    out=json.loads(read(D/'先后与方向结果.json','02a0880a6ebebd7d52b19854febcc66a7eae270514514c4ff8c2253ce0218e95'),parse_float=F)
    for n,row in out['layers']['12'].items():
        pts=[(a-b,c-d)for a,b,c,d in row['sim']]
        assert all(x<0 and y>0 for x,y in pts)
        m=[(x+y)/2 for x,y in pts]
        assert sum((s if i in (0,2) else -s)>F(1,10**6)for i,s in enumerate(m))==3
        assert m[0]>m[1] and m[2]>m[3]
        gap=min(m[0],m[2])-max(m[1],m[3])
        assert (gap>0)==(n=='169')
        (p,q,r,s)=pts
        v,w,z=sub(r,p),sub(s,q),sub(q,p)
        a,b=cross(z,w)/cross(v,w),cross(z,v)/cross(v,w)
        assert [(1-a)*x+a*y for x,y in zip(p,r)]==[(1-b)*x+b*y for x,y in zip(q,s)]
        assert (0<a<1 and 0<b<1)==(n=='193')
        # A sufficient determinant error bound for independent <=1e-6 errors in each saved cosine.
        # After two differences a coordinate of each edge vector can move by <=4e-6.
        E=F(4,10**6)
        margins=[]
        for u,t in [(v,sub(q,p)),(v,sub(s,p)),(w,sub(p,q)),(w,sub(r,q))]:
            margins.append(abs(cross(u,t))/(E*sum(map(abs,u+t))+2*E*E))
        assert min(margins)>1
        print(n, 'min projection gap',float(gap),'intersection',float(a),float(b),'min determinant/bound',float(min(margins)))
if __name__=='__main__':
    assert __debug__
    joint()
    check()
