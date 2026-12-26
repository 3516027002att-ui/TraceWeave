"""Cheap backward ordering and separately checkable upper/lower certificates."""
import robust_logic as r
import flipworld_logic as f
import flipworld_audit as a
from collections import defaultdict

def reverse_order(p,goals):
    """Order edits by backward DFS on unsigned goal dependencies, latest rule first."""
    producers=defaultdict(list)
    for a,i,_ in p.facts:
        if i>=0:producers[a>>1].append(((),i))
    for parts,a,i,_ in p.rules:producers[a>>1].append((parts,i))
    order={}
    seen=set()
    pending=[(0,g>>1) for g in goals]
    while pending:
        role,x=pending.pop()
        if role:
            order[x]=None
            continue
        if x in seen:continue
        seen.add(x)
        for parts,i in producers[x]:
            for b,m in parts:
                pending.append((0,b>>1))
                if m>=0:pending.append((1,m))
            if i>=0:pending.append((1,i))
    for i in range(p.n):order[i]=None
    return list(order)
def ordered(p,goals):
    order=reverse_order(p,goals)
    b=r.BDD(p.n)
    for rank,original in enumerate(order):b.flips[original]=rank+2
    b,root,items,steps=r.diagram(p,goals,b)
    byrank=b.optimal(root)
    keep=sum(1<<original for rank,original in enumerate(order) if byrank&(1<<rank))
    return keep,dict(steps=steps,**b.stats())

def offline_replay(cls,cs,targets,keep,cuts):
    """Check every lower-bound witness using the independent signed-rule scan."""
    old=a.replay(cls,cls)
    def reads(reach):
        return tuple((g in reach,f.dual(g) in reach) for g in targets)
    base=reads(old)
    for bits in cuts:
        sel=[i for i in range(len(cs)) if bits&(1<<i)]
        altered=f.revised(cls,cs,sel)
        new=a.replay(altered,altered)
        assert reads(new)!=base and bits&keep
    return base

def min_cardinality(cuts,upper):
    """Independent decision proof by disjoint-edge lower bound and occurrence branching."""
    visits=0
    def smaller(edges,budget):
        nonlocal visits
        visits+=1
        if visits>100000:raise r.Limit('certificate_lower')
        if budget<0:return False
        if not edges:return True
        used=0
        for edge in edges:
            if edge&used:continue
            used|=edge
            budget-=1
            if budget<0:return False
        # restore budget, using a different branch scheme than the master.
        disjoint=0
        used=0
        counts=defaultdict(int)
        for edge in edges:
            if not edge&used:used|=edge;disjoint+=1
            for bit in r.lowbits(edge):counts[bit]+=1
        budget+=disjoint
        bit=max(counts,key=counts.get)
        if smaller([x for x in edges if not x&bit],budget-1):return True
        if bit in edges:return False
        return smaller([x&~bit for x in edges],budget)
    assert not smaller(sorted(cuts,key=int.bit_count),upper-1)
    return visits

def independent_upper(p,goals,keep,original,cap=40000):
    """No BDD, no full world masks. Ternary bounds from ordinary full rule scans."""
    visited=0
    n=p.n
    steps=0
    inputs=defaultdict(list)
    for a,i,_ in p.facts:
        if i>=0:inputs[a>>1].append(((),i))
    for parts,a,i,_ in p.rules:inputs[a>>1].append((parts,i))
    cones={}
    def cone(a):
        if a in cones:return cones[a]
        live=set()
        pending=[a>>1]
        relevant=0
        while pending:
            x=pending.pop()
            if x in live:continue
            live.add(x)
            for terms,i in inputs.get(x,()):
                if i>=0:relevant|=1<<i
                for atom,k in terms:
                    if k>=0:relevant|=1<<k
                    pending.append(atom>>1)
        cones[a]=relevant
        return relevant
    def certify(free,delete,items):
        nonlocal steps,visited
        visited+=1
        if visited>cap:raise r.Limit('certificate_upper')
        # 0 impossible, 1 possible, 2 inevitable (both possible and guaranteed).
        known=bytearray(len(p.names))
        def assign(a,i,v):
            if i>=0:
                bit=1<<i
                if bit&free:
                    x=not known[a] or not known[a^1]
                    if x:
                        if not known[a]:known[a]=1
                        if not known[a^1]:known[a^1]=1
                    return x
                if bit&delete:a^=1
            if known[a]<v:
                known[a]=v
                return True
            return False
        for a,i,_ in p.facts:assign(a,i,2)
        changed=True
        while changed:
            changed=False
            for terms,a,i,_ in p.rules:
                steps+=1
                degree=2
                for b,k in terms:
                    if k>=0 and free&(1<<k):
                        x,y=known[b],known[b^1]
                        value=2 if x==2 and y==2 else 1 if x or y else 0
                    else:
                        value=known[b^int(k>=0 and bool(delete&(1<<k)))]
                    if value<degree:degree=value
                    if not degree:break
                if degree and assign(a,i,degree):changed=True
        unresolved=[]
        for goal,(pos,neg) in items:
            if known[goal]==2*pos and known[goal^1]==2*neg:continue
            if (known[goal] in (0,2) and known[goal]!=2*pos) or (known[goal^1] in (0,2) and known[goal^1]!=2*neg):
                raise AssertionError(('violating_completion',free,delete,goal))
            unresolved.append((goal,(pos,neg)))
        if not unresolved:return
        # Check one goal's relevant variables first, avoiding cross-product of independent cones.
        for goal,answers in unresolved:
            scope=free&cone(goal)
            if not scope:raise AssertionError('uncertain fixed cone')
            bit=scope&-scope
            pool=[(goal,answers)]
            certify(scope^bit,delete,pool)
            certify(scope^bit,delete|bit,pool)
    certify(((1<<n)-1)^keep,0,list(zip(goals,original)))
    return visited,steps
def upper_from_targets(p,goals,keep,baseline):
    return independent_upper(p,goals,keep,baseline)
