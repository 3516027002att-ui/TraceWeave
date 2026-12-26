"""Independently certify the disputed means, three-statistic survivors and downstream availability."""
from ck_data import *
from itertools import combinations
from collections import defaultdict
from bisect import bisect_left,bisect_right
from math import comb
from fractions import Fraction as F

def hits_from_split(d):
    # Six selections from 33. Split once into 16 and 17, all PA rows in left.
    # To verify the conflict and downstream qualification we need only combinations
    # passing either the mean or the state coefficient, without searching a million sets.
    y=d['change']
    active=d['active']; fixed=d['strict']
    ids=positions(active&~fixed)
    vals={j:int(round(y[j-1]*20)) for j in positions(active)}
    assert all(abs(vals[j]-20*y[j-1])<1e-9 for j in vals)
    assert all(vals[j]%5==0 for j in ids)
    assert len(ids)==33 and all(d['nj'][j-1] for j in ids[16:])
    def stats(keys):
        pa=[j for j in keys if not d['nj'][j-1]]
        return (len(pa),sum(vals[j] for j in pa),sum(vals[j] for j in keys),sum(vals[j]**2 for j in keys))
    n=357
    l0,p0,s0,q0=stats(positions(fixed))
    tab=defaultdict(lambda:defaultdict(list))
    for k in range(7):
        for el in combinations(ids[16:],k):
            _,_,total,q=stats(el)
            tab[k][total].append((q,el))
    sorted_s={k:sorted(v) for k,v in tab.items()}
    # Mean and coefficient are monotone in the sum of the right-hand side.
    allowed=set()
    results=defaultdict(list)
    possible_ints=range(-1696,-1688)
    mean_totals=[s for s in possible_ints if -2375*n*20<=s*10000<=-2365*n*20 and (s-s0)%5==0]
    assert mean_totals==[-1691]
    count=0
    for k in range(7):
        keys=sorted_s[6-k]
        for left in combinations(ids[:16],k):
            a,b,c,e=stats(left)
            pa,p,s,q=l0+a,p0+b,s0+c,q0+e
            nj=n-pa
            offset=F(n*p,pa)-s
            lo=offset+F(2325*nj*20,1000)
            hi=offset+F(2335*nj*20,1000)
            keep=set(keys[bisect_left(keys,lo):bisect_right(keys,hi)])
            keep.add(mean_totals[0]-s)
            for extra in keep:
                tot=s+extra
                mean=tot==mean_totals[0]
                beta=F(tot-p,20*nj)-F(p,20*pa)
                slope=F(2325,1000)<=beta<=F(2335,1000)
                assert mean or slope
                for q2,right in tab[6-k].get(extra,()):
                    count+=1
                    fullq=q+q2
                    var=F(n*fullq-tot*tot,20**2*n*(n-1))
                    standard=F(88245,10000)**2<=var<=F(88255,10000)**2
                    within=F(fullq,400)-F(p*p,400*pa)-F((tot-p)**2,400*nj)
                    se2=within*F(n,pa*nj*(n-2))
                    se=F(1185,1000)**2<=se2<=F(1195,1000)**2
                    code=''.join(str(int(bit)) for bit in (mean,standard,slope,se))
                    results[code].append(left+right)
    return ids,{k:sorted(v) for k,v in results.items()},count,mean_totals

def audit_members():
    verify('接收前','资格前','资格封存','补算封存','并查封存','单删前','复算封存')
    tables=read('表格核对.json')
    masks=read('并查/masks.json')
    extra=read('补算/extra.json')
    qual=read('资格/eligible.json')
    d=records()
    ids,allsets,checks,sums=hits_from_split(d)
    available={j for j in ids if np.isfinite(d['g'][j-1])}
    assert len(available)==17
    assert sum(e['count'] for e in masks.values())==comb(33,6)==1107568
    assert sum(qual['valid'].values())==comb(17,6)
    for code,v in masks.items():
        assert len(v['freq'])==33 and sum(v['freq'])==v['count']*6
        if code[0]==code[2]=='0':continue
        found=allsets.get(code,[])
        assert [list(t) for t in found[:3]]==v['examples'] and len(found)==v['count']
        appear=Counter(a for t in found for a in t)
        assert [appear[j] for j in ids]==v['freq']
        assert qual['valid'][code]==sum(set(t)<=available for t in found)
    real=tuple(tables['added'])
    for i,st in enumerate(extra['filters']):
        if i==0:
            assert st['count']==comb(33,6) and st['actual']
            continue
        t=sorted(e for code,rows in allsets.items() if code.startswith('1'*i) for e in rows)
        assert (st['count'],st['actual'],st['examples'])==(len(t),real in t,[list(z) for z in t[:3]])
    survivors=allsets['0111']
    assert len(survivors)==8 and real in survivors
    assert qual['hits']==[dict(rows=list(z),missing=sorted(set(z)-available)) for z in survivors]
    assert [t for t in survivors if set(t)<=available]==[real]
    assert all(set(real).isdisjoint(t) and 86 in t and 89 in t for t in survivors if t!=real)
    # Maximal satisfiable subfamilies and minimal conflicts (no vote weights).
    def subsets(code):
        return frozenset(i for i,x in enumerate(code) if x=='1')
    universe=[f'{i:04b}' for i in range(16)]
    def count(c,records):
        return sum(m for r,m in records.items() if subsets(c)<=subsets(r))
    def compatibility(records):
        z={c:count(c,records) for c in universe}
        incompatible=[c for c,v in z.items() if not v and all(z[b] for b in z if subsets(b)<subsets(c))]
        maximal=[c for c,v in z.items() if v and all(not z[b] for b in z if subsets(b)>subsets(c))]
        minimal_unique=[c for c,v in z.items() if v==1 and all(z[b]>1 for b in z if subsets(b)<subsets(c))]
        return dict(count=z,min_conflict=incompatible,max_compatible=maximal,min_unique=minimal_unique)
    free=compatibility({c:v['count'] for c,v in masks.items()})
    restricted=compatibility(qual['valid'])
    assert set(free['max_compatible'])=={'1010','1001','0111'}
    assert set(free['min_conflict'])=={'1100','1011'}
    assert set(restricted['min_unique'])=={'0110','0101'}
    # Test all cross-boundary single-record substitutions by equality of the actual regression rows.
    r=d['row']; a=d['actual']
    names=['STATE','CHAIN','CO_OWNED','SOUTHJ','CENTRALJ','PA1','PA2']
    def signature(j):
        return tuple([v[j-1] for v in (d['change'],d['g'],*(r[n] for n in names))])
    lookup=defaultdict(list)
    for j in positions(d['active']&~a&np.isfinite(d['g'])):
        lookup[signature(j)].append(j)
    pairs=[[i,j] for i in positions(a) for j in lookup[signature(i)]]
    assert pairs==qual['swaps']==[[79,29]]
    assert np.isfinite(r['WAGE_ST2'][78]) and np.isnan(r['WAGE_ST2'][28])
    assert r['WAGE_ST'][78]!=r['WAGE_ST'][28] and d['change'][28]==d['change'][78]==-3.5
    print('exact combinations checked',checks,'implied sums in twentieths',sums)
    print('before',free)
    print('after',restricted)
    print('swap',pairs)
    return dict(candidates=ids,independent=checks,mean_sums=sums,without_gap=free,with_gap=restricted,
                ineligible=sorted(set(ids)-available),solutions=qual['hits'],swaps=pairs,
                missing_before=positions(a&~np.isfinite(r['WAGE_ST'])),
                missing_after=positions(a&~np.isfinite(r['WAGE_ST2'])),
                exact_modes=sorted(code for code in masks if code[0]=='1' or code[2]=='1'))

if __name__=='__main__':
    run(audit_members)
