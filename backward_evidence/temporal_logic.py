"""Append-only, signed Horn clauses. Maintain all order <=2 minimal deletion sets.

Raw text is parsed in proofext_logic. Ground instances are a shared front end.
Each source has one distinct unsigned bit, even with multiple groundings.
An absent atom has no proof. () / empty failure family means robust.
"""
from __future__ import annotations
from collections import Counter, defaultdict, deque
from itertools import combinations
from dataclasses import dataclass
from functools import lru_cache
from proofext_logic import instances, domain_of

EMPTY=frozenset()
def bits(x):
    while x:
        v=x&-x
        yield v
        x-=v

def cross(x,y):
    return {u|v for u in bits(x) for v in bits(y)}

def meet(left,right):
    """Both alternatives must be broken. Intersection of upward families."""
    a,p=left
    b,q=right
    s=a&b
    if not p and not q:
        if s==a:return left
        if s==b:return right
        return s,frozenset(cross(a^s,b^s))
    # Each singleton/pair of result must contain a left and a right cut.
    if left==right or not a and not p:return left
    pairs={v for v in p if v&b or v in q}
    pairs.update(v for v in q if v&a)
    if s!=a and s!=b:pairs.update(cross(a^s,b^s))
    return s,frozenset(pairs)

def product2(source,states,body):
    """Any conjunct can fail. Union, then remove pairs dominated by singles."""
    s=source
    p=EMPTY
    for atom in body:
        x=states[atom]
        if x is None: return None
        s|=x[0]
        if x[1]:p=p|x[1]
    if p:p=frozenset(v for v in p if not (v&s))
    return s,p

@dataclass(frozen=True,slots=True)
class Graph:
    groups:tuple
    atoms:tuple
    lookup:dict
    n:int
    @property
    def m(self):return len(self.atoms)

def graph(clauses):
    atoms={}
    def ident(a):
        if a not in atoms:atoms[a]=len(atoms)
        return atoms[a]
    domain=domain_of(clauses)
    groups=[]
    for ii,(k,(body,head)) in enumerate(clauses.items()):
        rows=[]
        for edge in instances(k,body,head,domain):
            rows.append((1<<ii,tuple(ident(a) for a in edge.body),ident(edge.head)))
        groups.append(tuple(rows))
    return Graph(tuple(groups),tuple(atoms),atoms,len(clauses))

def has(items,mask):
    s,p=items
    return bool((s&mask) or mask in p)

def up(t,s,log):
    if log and log[-1][0]==t:log[-1]=(t,s)
    else: log.append((t,s))

class Sparse:
    def __init__(self,g):
        self.a=[None]*g.m
    def apply(self,v,body,h):
        a=self.a
        r=product2(v,a,body)
        if r is None:return False
        old=a[h]
        if old is not None:
            r=meet(old,r)
            if r==old:return False
        a[h]=r
        return True
    def value(self,j):
        return self.a[j]

class Packed:
    """Strong exact baseline. Use one bit for each failed subset of size 0/1/2.
    n is a capacity parameter. It need not reveal any future source text.
    """
    def __init__(self,g):
        n=g.n
        pos=1+n
        singles=tuple(1<<i for i in range(n))
        labels=[0,*singles]
        inc={a:a<<1 for a in singles}
        for x,y in combinations(singles,2):
            labels.append(x|y)
            z=1<<pos
            inc[x]|=z
            inc[y]|=z
            pos+=1
        self.labels=labels
        self.all=(1<<pos)-1
        self.n=n
        self.low=(1<<n)-1
        self.inc=inc
        self.enabled={b:self.all^x for b,x in inc.items()}
        self.a=[0]*g.m
    def apply(self,v,body,h):
        a=self.a
        z=self.enabled[v]
        for j in body:
            z&=a[j]
            if not z:return False
        new=z|a[h]
        if new==a[h]:return False
        a[h]=new
        return True
    def value(self,j):
        missing=self.all^self.a[j]
        s=(missing>>1)&self.low
        for b in bits(s):missing &= ~self.inc[b]
        return s,frozenset(self.labels[l.bit_length()-1] for l in bits(missing))

@lru_cache(maxsize=32)
def world_layout(n):
    # Reusable purely structural table. No facts, proofs or answers retained.
    return Packed(Graph((),(),{},n))

class WarmPacked(Packed):
    def __init__(self,g):
        self.__dict__.update(world_layout(g.n).__dict__)
        self.a=[0]*g.m

class First:
    """First-proof baseline, under a fixed failure mask. Never expands a proven head."""
    def __init__(self,g,mask=0):
        self.a=[0]*g.m
        self.mask=mask
    def apply(self,v,body,h):
        if self.a[h] or self.mask&v:return False
        for j in body:
            if not self.a[j]:return False
            v|=self.a[j]
        self.a[h]=v
        return True
    def value(self,j):return self.a[j]

def events(g,algebra,record=None,request=None):
    """Insert groups strictly in order and settle the least fixed point.
    Nothing may inspect a future rule body to update the present state.
    """
    uses=[[] for _ in g.atoms]
    log=[[] for _ in g.atoms]
    fired=set()
    todo=deque()
    apply=algebra.apply
    for t,edges in enumerate(g.groups,1):
        for edge in edges:
            v,body,h=edge
            for j in body:uses[j].append(edge)
            if record is not None:
                record['attempt']+=1
                record['input_reads_bound']+=len(body)
            if apply(v,body,h):
                todo.append(h)
                fired.add(h)
                if record is not None:record['state_change']+=1
        while todo:
            j=todo.popleft()
            for v,body,h in uses[j]:
                if record is not None:
                    record['attempt']+=1
                    record['input_reads_bound']+=len(body)
                if apply(v,body,h):
                    todo.append(h)
                    fired.add(h)
                    if record is not None:record['state_change']+=1
        for j in fired:
            if request is None or j in request:
                log[j].append((t,algebra.value(j)))
                if record is not None:record['event']+=1
        fired.clear()
    return log

def sparse(g,request=None,record=None):return events(g,Sparse(g),record,request)
def packed(g,request=None,record=None):return events(g,Packed(g),record,request)

def intervals(log,n):
    """Normalize to (first proof, single-source expiry, pure pair intervals).
    T+1 denotes no restoration observed by end of text.
    """
    if not log:return None
    active=0
    p=EMPTY
    pairs={}
    singles={}
    first=log[0][0]
    for t,(s,q) in log:
        if t!=first:
            assert not (s&~active)
            for x in bits(active^s): singles[x]=t
        for v in p-q:
            a,_=pairs[v]
            pairs[v]=(a,t)
        for v in q-p:
            assert v not in pairs and not v&s
            pairs[v]=(t,n+1)
        active=s
        p=q
    for x in bits(active): singles[x]=n+1
    return (first,singles,pairs)

def segment(first,expiry,pair_expiry,n):
    single={b:t for b,t in expiry.items() if t>first}
    pairs={}
    for v,t in pair_expiry.items():
        a=v&-v
        b=v-a
        start=max(single.get(a,first),single.get(b,first))
        if start<t:pairs[v]=(start,t)
    return (first,single,pairs)

def witness(g,request=None,record=None):
    """Independent exact targeted search. Shared calls for a theory.
    A pair needs a member in the earliest proof. Having disabled that member,
    its partner must belong to the earliest remaining proof. Cache masks.
    """
    n=g.n
    end=n+1
    cache={}
    def evaluate(mask):
        if mask not in cache:
            cache[mask]=events(g,First(g,mask),record,request)
        return cache[mask]
    base=evaluate(0)
    out=[None]*g.m
    for j,z in enumerate(base):
        if not z:continue
        t,p=z[0]
        expiry={}
        cand=set()
        for u in bits(p):
            alt=evaluate(u)[j]
            expiry[u]=alt[0][0] if alt else end
            if alt:
                cand.update(u|v for v in bits(alt[0][1]))
        t2={}
        for v in cand:
            x=v&-v
            if expiry.get(x,t)==end or expiry.get(v^x,t)==end:continue
            alt=evaluate(v)[j]
            t2[v]=alt[0][0] if alt else end
        if record is not None:
            record['proved']+=1
            record['tested_single']+=len(expiry)
            record['tested_pair']+=len(t2)
            record['candidate_pair']+=len(cand)
        out[j]=segment(t,expiry,t2,n)
    if record is not None:record['calls']+=len(cache)
    return out

def solve(g,method='sparse',request=None,record=None):
    if method=='witness':return witness(g,request,record)
    if method=='sparse':return [intervals(v,g.n) for v in sparse(g,request,record)]
    if method=='packed':return [intervals(v,g.n) for v in packed(g,request,record)]
    if method=='warm_packed':return [intervals(v,g.n) for v in events(g,WarmPacked(g),record,request)]
    raise KeyError(method)

def from_proofs(proofs,n):
    """Independent definition using minimal supports from formal metadata."""
    if not proofs:return None
    order=sorted(proofs,key=int.bit_length)
    first=order[0].bit_length()
    expiry={}
    t2={}
    for i in range(n):
        v=1<<i
        expiry[v]=next((p.bit_length() for p in order if not p&v),n+1)
        for j in range(i):
            pair=v|(1<<j)
            t2[pair]=next((p.bit_length() for p in order if not p&pair),n+1)
    return segment(first,expiry,t2,n)
