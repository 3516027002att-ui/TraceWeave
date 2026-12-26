"""Lower bounds by concrete swaps. Upper bounds by a forced remaining count.
Nothing depends on the solver's internal search or the cost of a token."""
from check_bounds import read, digest, cube, BASE, math, json, argparse
from itertools import product, permutations, combinations
from collections import Counter


def changes(original,replacement):
    return frozenset(k+i for k,v in replacement.items() for i,a,b in zip('abc',v,original[k]) if a!=b)


def hit(edges,budget):
    # Every full solution must hit this finite subfamily of competing reconstructions.
    edges=sorted(set(edges),key=lambda t:(len(t),sorted(t)))
    seen=set()
    out=set()
    def go(t):
        if t in seen:return
        seen.add(t)
        e=next((u for u in edges if u.isdisjoint(t)),None)
        if e is None:
            out.add(t);return
        if len(t)<budget:
            for cell in sorted(e):go(t|{cell})
    go(frozenset())
    return sorted(s for s in out if not any(t<s for t in out))


def solve():
    for p,h in read('读格封存.json')['files'].items():assert digest(p)==h
    data=read('bits.json');raw=read('读格/proof.json')
    n0,n1=cube(data);assert [n0,n1]==raw['tables']
    minus,plus=[[f'{i:03b}' for i in range(8) if (n1[i]-n0[i])==t] for t in [-1,1]]
    groups=[[k for k,s in data.items() if s==t] for t in minus]
    assert n0[1]==1 and n1[1]==0 and data['CAF']=='001' and n0[0]==1
    # All changes leave SSA itself untouched.
    trade=[changes(data,dict(zip(names,values))) for names in product(*groups) for values in permutations(plus)]
    # Same multiset of triples, different identity.
    swap=[changes(data,{k:'000','SSA':s}) for k,s in data.items() if s!='000']
    # Stronger rivals may restore one of the touched cells by reassigning another row.
    for key,edges,cost in [('count',trade,3),('identity',trade+swap,5)]:
        candidates=hit(edges,cost)
        print(key,len(edges),len(candidates),[sorted(t) for t in candidates[:5]])
        target=frozenset(['CAFa','CAFb','CAFc']+(['SSAa','SSAb'] if key=='identity' else []))
        assert candidates==[target]
        assert raw[key]['totals']==[math.comb(135,h) for h in range(cost+1)]
        assert raw[key]['wins']==[0]*cost+[1]
        assert raw[key]['solutions']==[[[x[:-1],x[-1]] for x in sorted(target)]]
    # An observed 001 excludes n1. In n0, it consumes the only nonzero completion of 00*.
    assert data['SSA'][:2]=='00' and sum(n0[:2])==2 and data['SSA']=='000'
    # Counts as the coarseness or amount of background varies.
    unanchored=Counter(data.values())
    no_count=3+len(data)-1
    no_sets=math.prod(x.count('1') for x in data.values() if x!='000')
    # With all one-dimensional counts, all 41 heat increases, plus the three zeros and
    # one positive in each of the three remaining non-heat rows, determines identity.
    # The heat positive column can alternatively be fixed by just its four zero addresses.
    zeros=[k for k,t in data.items() if t[0]=='0']
    assert sorted(zeros)==['CAF','CNA','ENA','SSA']
    print('no counts',no_count,no_sets,'a=0',zeros)
    return dict(countRivals=len(trade),swapRivals=len(swap),target=raw,withoutAggregates=dict(cost=no_count,sets=no_sets))


if __name__=='__main__':
    assert __debug__
    a=argparse.ArgumentParser()
    g=a.add_mutually_exclusive_group()
    g.add_argument('--out',type=str);g.add_argument('--check',type=str)
    args=a.parse_args();obj=solve()
    if args.out:
        with (BASE/args.out).open('x',encoding='utf8') as f:json.dump(obj,f,ensure_ascii=False,indent=1)
    if args.check:assert read(args.check)==obj
