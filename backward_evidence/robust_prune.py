"""Single-flip lower bound, interval cert, disjoint unresolved cones and residual ROBDD."""
from collections import defaultdict,Counter
import robust_logic as r
import robust_cert as cert
import flipworld_logic as f

def forced(p,goals):
    size,marks,steps=f.solve(p,pairs=False)
    diff=0
    for g in goals:
        for a in (g,g^1):
            x=marks[a]
            diff|=x^(-int(x&1))
    return (diff>>1)&((1<<p.n)-1),steps

def uncertain(p,goals,keep):
    marks,steps=r.propagate(p,7,[0 if keep&(1<<i) else 4 for i in range(p.n)],
              lambda u,x,y:x|y if u else x&y,lambda x:5 if x else 7)
    return [g for g in goals if marks[g] not in (0,7) or marks[g^1] not in (0,7)],steps

def residual(p,goals,keep):
    """Fix forced bits to false by supplying zero flip diagrams. Preserve original rank."""
    b=r.BDD(p.n)
    for bit in r.lowbits(keep):b.flips[bit.bit_length()-1]=0
    b,root,items,steps=r.diagram(p,goals,b)
    extra=b.optimal(root)
    assert not extra&keep
    return keep|extra,dict(steps=steps,**b.stats())

def solve(p,goals,mode='single'):
    if mode=='single':
        keep,steps=forced(p,goals)
        stats=Counter(steps=steps,rows=1+p.n)
    elif mode=='pair':
        keep,work=r.approx(p,goals)
        stats=Counter(work)
    else:raise ValueError(mode)
    todo,steps=uncertain(p,goals,keep)
    stats.update(steps=steps,unresolved=len(todo),fallback=bool(todo))
    if not todo:return keep,stats
    if mode=='pair':
        # One feasible hitting set need not belong to a global optimum.
        # Keep only singletons before solving the full problem.
        keep,extra=forced(p,goals)
        stats.update(steps=extra,rows=1+p.n)
        todo=goals
    answer,work=residual(p,todo,keep)
    stats.update(work)
    return answer,stats

def prefix(p,goals):
    """Submit 1, 4, 8 and all goals in a stream with a shared optimum memo."""
    b=r.BDD(p.n)
    marks,steps=r.propagate(p,1,b.flips,b.op,b.inv)
    root=0
    results={}
    for i,g in enumerate(goals,1):
        for a in (g,g^1):
            z=marks[a]
            if b.zero[z]:z=b.inv(z)
            if z:root=b.union(root,z)
        if i in (1,4,8,len(goals)):
            results[i]=b.optimal(root)
    return results,dict(steps=steps,**b.stats())
