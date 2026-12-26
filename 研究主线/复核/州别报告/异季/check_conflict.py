"""Check feasibility by name restrictions and subset counts, not by enumerating winner assignments."""
from pathlib import Path
from itertools import combinations
from collections import Counter
import json,hashlib,argparse,math
from make_conflict import HERE,read,build
def verify(name):
    for p,s in read(name)['files'].items():assert hashlib.sha256((HERE/p).read_bytes()).hexdigest()==s,p

def subsets(xs):
    xs=tuple(xs)
    for k in range(len(xs)+1):yield from combinations(xs,k)

def domains(row,scope,rule):
    d={};s=row['sgn']
    for name,(v,points) in row['states'].items():
        include=scope=='all' or (scope=='rule' and s<0) or s*v>0
        best=max([0]+[s*t for t in points])
        js={i for i,x in enumerate(points) if s*x==best and best and include}
        if len(js)>1 and rule=='omit':js=set()
        if not js or (len(js)>1 and rule=='either'):js.add(-1)
        d[name]=frozenset(js)
    return d

def restricted(dom,claims,active):
    d=dict(dom)
    q={}
    for k in active:
        _,j,tag,t=claims[k]
        if tag=='name':d[t]=d[t].intersection([j])
        else:
            assert tag=='total' and j not in q
            q[j]=t
    return d,q

def violates(dom,claims,active):
    d,q=restricted(dom,claims,active)
    for name,o in d.items():
        if not o:return {'empty':name}
    counts=Counter(d.values())
    for cols in subsets(q):
        j=set(cols)
        fixed=sum(n for a,n in counts.items() if a<=j)
        allowed=sum(n for a,n in counts.items() if a&j)
        want=sum(q[c] for c in j)
        if not fixed<=want<=allowed:
            return {'columns':list(cols),'lo':fixed,'target':want,'hi':allowed}
    return {}

def coefficient(dom,claims):
    # x_k marks a state's contribution to a constrained category. Every
    # other legal winner contributes the constant term, including abstention.
    d,q=restricted(dom,claims,range(len(claims)))
    keys=list(q); end=tuple(q.values())
    coeff=Counter({(0,)*len(keys):1})
    for a in d.values():
        c=Counter()
        for key,v in coeff.items():
            for j in a:
                nxt=tuple(x+int(j==idx) for x,idx in zip(key,keys))
                if all(x<=y for x,y in zip(nxt,end)):c[nxt]+=v
        coeff=c
    return coeff[end]

def test(row,scope,rule):
    dom=domains(row,scope,rule)
    claims=row['claims'];indices=range(len(claims))
    sub=list(subsets(indices))
    violations={a:violates(dom,claims,a) for a in sub}
    cores=[list(a) for a,x in violations.items() if x and
           all(not violations[tuple(i for i in a if i!=k)] for k in a)]
    repairs=[]
    for a in sub:
        if any(not set(a).intersection(b) for b in cores):continue
        if not any(set(b)<=set(a) for b in repairs):repairs.append(list(a))
    assert all(not violations[tuple(i for i in indices if i not in a)] for a in repairs)
    n=coefficient(dom,claims)
    assert bool(n)==(not cores)
    return (dict(choices=math.prod(map(len,dom.values())),joint=n,conflicts=cores,repairs=repairs),
            [dict(indices=a,claims=[claims[i] for i in a],reason=violations[tuple(a)]) for a in cores])

def report(compare):
    verify('合查前封存.json')
    state=build()
    assert state==(HERE/'合查输入.json').read_bytes()
    items=json.loads(state);ans={}
    if compare:
        verify('合查封存.json');other=read('合查/result.json')
        assert set(other)==set(items)
    for k,row in items.items():
        a=ans[k]={}
        for scope in ('all','same','rule'):
            g=a[scope]={}
            for rule in ('one','omit','either'):
                v,cores=test(row,scope,rule)
                if compare:
                    t=other[k][scope][rule]
                    assert t==v,(k,scope,rule,t,v)
                g[rule]=dict(**v,details=cores)
    if compare:
        assert all(len(v)==3 and all(len(u)==3 for u in v.values()) for v in other.values())
    for scope in ('all','same','rule'):
        for r in ('one','omit','either'):
            bad=[k for k,x in ans.items() if not x[scope][r]['joint']]
            print(scope,r,len(bad),bad)
    for k,x in ans.items():
        b=x['rule']['one']
        if b['details']:print(k,b['details'],b['repairs'])
    assert ans['2021Q4+']['rule']['one']['details'][0]['reason']=={'empty':'Tennessee'}
    assert len(ans['2023Q4+']['rule']['one']['details'][0]['indices'])==2
    return ans
if __name__=='__main__':
    assert __debug__
    p=argparse.ArgumentParser()
    g=p.add_mutually_exclusive_group()
    g.add_argument('--independent',action='store_true')
    g.add_argument('--out',type=Path);g.add_argument('--check',type=Path)
    a=p.parse_args();out=report(not a.independent)
    if a.out:
        with a.out.open('x',encoding='utf8') as f:json.dump(out,f,ensure_ascii=False,allow_nan=False,indent=1)
    if a.check:assert out==read(a.check)
