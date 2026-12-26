"""Check grounded quotations, interval differences and independently named public-data controls."""
from ck_data import *
from itertools import combinations
from decimal import Decimal
from collections import defaultdict

def cents(x,closed,is_lower):
    if x is None:
        assert not closed
        return None
    v=100*Decimal(x)
    assert v==int(v)
    return int(v)+(0 if closed else 1 if is_lower else -1)

def inside(q,a):
    l,h=q
    return (l is None or l<=a) and (h is None or h>=a)

def probe(ivs):
    # For any pair of intervals over integer cents, their truth table can only change at
    # a finite boundary or just inside/outside it. Witnesses from this pool are sufficient.
    ends=sorted({x for iv in ivs for x in iv if x is not None})
    tests=sorted({u+t for u in ends for t in [-1,0,1] if u+t>0}|{1})
    signature={k:tuple(x for x in tests if inside(iv,x)) for k,iv in enumerate(ivs)}
    groups=defaultdict(list)
    for i,sig in signature.items():groups[sig].append(i)
    unique=[v[0] for v in groups.values()]
    def classify(i,j):
        a,b=map(set,(signature[i],signature[j]))
        flag='equal' if a==b else 'subset' if a<b else 'superset' if b<a else 'disjoint' if not a&b else 'overlap'
        return flag,[min(t) if t else None for t in (a-b,a&b,b-a)]
    raw=[(i,j,*classify(i,j)) for i,j in combinations(range(len(ivs)),2)]
    one=[(i,j,*classify(i,j)) for i,j in combinations(unique,2)]
    return dict(tests=tests,groups=list(groups.values()),raw=raw,unique=one,
                before=Counter(a[2] for a in raw),after=Counter(a[2] for a in one))

def audit():
    verify('首读前','首读封存','核表前','范围前','范围封存','复算封存','来源封存')
    text=read('passage.json')
    proposal=read('首读/proposal.json')
    ids=[s['id'] for s in proposal['steps']]
    assert len(set(ids))==len(ids)==15
    links=[]
    anchors=[]
    pos={}
    for s in proposal['steps']:
        assert s['evidence']
        for p,q in s['evidence']:
            assert len(q)<=160 and q and text[p].count(q)==1
            a=text[p].index(q)
            anchors.append([s['id'],p,a,a+len(q)])
        for k,f,g in s['uses']:
            assert k in ids and k!=s['id'] and f and g
            links.append([k,s['id']])
    assert len(anchors)==71 and len(links)==19
    assert ['row3_diff','highwage_test'] in links and any('GAP' in o and '赋值为0' in o for o in proposal['open'])
    items=read('范围/ranges.json')['items']
    ivs=[]; shared=set()
    for i,v in enumerate(items):
        p=v['p'];q=v['quote']
        assert q and text[p].count(q)==1 and len(q)<=250
        a=text[p].index(q)
        pos[str(i)]=[p,a,a+len(q)]
        shared.add(tuple(v[k] for k in ('scope','var','unit','time')))
        ivs.append((cents(v['lo'],v['lc'],True),cents(v['hi'],v['hc'],False)))
    assert len(shared)==1 and 'unknown' not in next(iter(shared))
    # Last complement is implied by "other", not a literal upper bound.
    assert 'other stores in New Jersey' in items[7]['quote']
    assert ivs==[(425,425),(426,499),(500,None),(425,425),(500,None),(500,None),(505,None),(None,504)]
    assert [(k['p']) for k in items]==['1','1','1','4','4','5','6','6']
    d=records()
    money=d['w100']
    nj=d['nj']&np.isfinite(money)
    mask=np.array([[bool(active and inside(iv,float(x))) for active,x in zip(nj,money)] for iv in ivs])
    assert (mask[:3].sum(axis=0)==nj).all()
    assert (mask[6]==(nj&(d['g']==0))).all() and (mask[7]==(nj&(d['g']>0))).all()
    assert mask[:3].sum(axis=1).tolist()==[101,140,73]
    joint=mask[4]&mask[7]
    assert np.array_equal(joint,mask[4]&~mask[6])
    assert np.all(money[joint]==500) and int(joint.sum())==45
    close(d['g'][joint],.01)
    observed=[]
    for name,keep in [('specified',nj)]+[(k,d[k]) for k in ('active','strict','actual')]:
        observed.append([name,int((keep&mask[4]).sum()),int((keep&mask[6]).sum()),int((keep&joint).sum())])
    tested=probe(ivs)
    assert (2,6,'superset',[500,505,None]) in tested['unique']
    assert (2,7,'overlap',[505,500,1]) in tested['unique']
    # Compare the unconstrained currency pair pool with matches by the same spelling.
    occ=[(p,m.start(),m.group()) for p,s in text.items() for m in re.finditer(r'\$\d+\.\d+',s)]
    equal=sum(q[2]==r[2] for q,r in combinations(occ,2))
    excerpt=Counter([k[1] for k in anchors])
    print(len(anchors),len(links),observed,tested['before'],tested['after'])
    print('amounts',len(occ),len(list(combinations(occ,2))),equal)
    return dict(steps=ids,quotes=anchors,links=links,by_paragraph=excerpt,locations=pos,
                fields=next(iter(shared)),intervals=ivs,paired=tested,rows=positions(joint),
                counts=observed,dollar_signs=occ,equal_amount_pairs=equal,explicit=7,derived=1)

if __name__=='__main__':
    run(audit)
