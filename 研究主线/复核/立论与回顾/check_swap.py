"""Independently enumerate quotation-preserving edits and verify dual certificates."""
from extract import *
from collections import Counter
from itertools import product
import bisect
PAIRS=[s.split() for s in (P/'交换.txt').read_text('utf8').splitlines() if re.fullmatch('[a-z]+ [a-z]+',s)]
assert len(PAIRS)==18 and len(set(sum(PAIRS,[])))==36
def swap(s,i,j,a,b):
    assert s.startswith(a,i) and s.startswith(b,j)
    if i>j:return swap(s,j,i,b,a)
    return s[:i]+b+s[i+len(a):j]+a+s[j+len(b):]
def details(x,p):
    return [(v[0],v[0]+n) for a in x['spans'].values() for q,n,v in a if q==p]
def ranges(s,x,p):
    cited=details(x,p)
    assert cited
    cells=re.split(r'(?<=[.!?])(\s+)',s)
    assert ''.join(cells)==s
    sent=[];offset=0
    for i,v in enumerate(cells):
        if i%2==0 and any(offset<b and offset+len(v)>a for a,b in cited):
            sent.append((offset,offset+len(v)))
        offset+=len(v)
    return cited,sent
def enumerate_edges(doc,x):
    for p,s in doc.items():
        cited,sent=ranges(s,x,p)
        pos={}
        for m in re.finditer(r'\b\w+\b',s):
            if not any(a<m.end() and b>m.start() for a,b in cited):
                pos.setdefault(m.group(),[]).append(m.start())
        # Only addresses where the character itself differs matter, even near a shared prefix.
        for t,(a,b) in enumerate(PAIRS):
            for i,j in product(pos.get(a,[]),pos.get(b,[])):
                other=swap(s,i,j,a,b)
                if any(s[k:l]!=other[k:l] for k,l in cited):continue
                changes=[z for z in range(min(i,j),max(i+len(a),j+len(b))) if s[z]!=other[z]]
                assert changes
                radius=min(max(k-z,z-l+1) for k,l in cited for z in changes)
                same=all(other[k:l]==s[k:l] for k,l in sent)
                yield [int(p),t,i,j,radius,int(same)]
def finite_words():
    verify('交换前');verify('交换再算前');verify('交换封存')
    ref=load('词对再算/swap.json')
    result={}
    raw=load('首读核对.json')
    cases=[('first',21,'false, let us assume','true, and examine'),
           ('first',34,'false, and some other','true; or that'),
           ('second',20,'more frequently','less probable')]
    for kind in ['first','second']:
        doc=load(kind+'.json');x=raw[kind]
        rows=sorted(enumerate_edges(doc,x))
        z=ref[kind]
        assert rows==z['edges']
        cover={tuple(k) for k in z['cover']};match=z['matching']
        assert len(cover)==len(z['cover'])==len(match)
        assert all(0<=k<len(rows) for k in match)
        endpoints=lambda v:{(v[0],v[2]),(v[0],v[3])}
        assert len(set.union(*(endpoints(rows[i]) for i in match)))==2*len(match)
        assert all(cover&endpoints(v) for v in rows)
        special=[]
        for f,p,a,b in cases:
            if kind!=f:continue
            s=doc[str(p)]
            assert s.count(a)==s.count(b)==1
            i,j=s.index(a),s.index(b)
            [edge]=[r for r in rows if r[0]==p and set(r[2:4])=={i,j}]
            _,t,h,k,c,d=edge
            e=swap(s,h,k,*PAIRS[t])
            assert sum(c!=v for c,v in zip(s,e,strict=True))
            special.append(dict(edge=edge,word1=a,word2=b,index=rows.index(edge)))
        stats=dict(n=len(rows),p=len({r[0] for r in rows}),matching=len(match),
                   survive_sent=sum(r[-1] for r in rows),
                   survive_radius={str(k):sum(z[4]>k for z in rows) for k in (0,10,30,60,90,120,180,240,480)},
                   maximum=max(r[4] for r in rows),selected=special)
        result[kind]=stats
        print(kind,stats)
    return {'词对核对.json':result}
if __name__=='__main__':handle(finite_words)
