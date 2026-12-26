"""Construct source-grouped Horn stress tests and independent closed forms."""
from __future__ import annotations
from collections import Counter
from itertools import combinations
import random
import temporal_logic as tl

SIZES={
    "facts":(8,16,32,64,96,128,192,256,384,512),
    "twin":(2,3,4,6,8,12,16,24,32,48,64,80,96,128,160),
    "fan":(3,4,6,8,12,16,24,32,48,64,96,128,192,256),
    "shared":(3,4,6,8,12,16,24,32,48,64,96,128,192,256,384),
    "tail":(2,3,4,6,8,12,16,24,32,48,64),
    "rescue":(2,3,4,6,8,12,16,24,32,48,64),
}

def graph(groups,m):
    rows=tuple(tuple((1<<i,b,h) for b,h in edges) for i,edges in enumerate(groups))
    return tl.Graph(rows,tuple(range(m)),{x:x for x in range(m)},len(groups))

def build(kind,k):
    blocks=[]
    def put(body,h):
        blocks.append(((body,h),))
    if kind=="facts":
        for i in range(k):put((),i)
        return graph(blocks,k),k-1
    if kind in ("twin","tail","rescue"):
        goal=0
        for chain in range(2):
            previous=()
            for step in range(k):
                h=goal if step==k-1 else 1+chain*(k-1)+step
                put(previous,h)
                previous=(h,)
        m=2*k-1
        if kind!="twin":
            for j in range(k//2):
                put((goal,),m)
                goal=m
                m+=1
            if kind=="rescue":put((),0)
        return graph(blocks,m),goal
    if kind=="fan":
        for i in range(k):
            put((),i)
            put((i,),k)
        return graph(blocks,k+1),k
    if kind=="shared":
        for i in range(k):put((),i)
        blocks.append(tuple(((i,),i+k) for i in range(k)))
        blocks.append(tuple(((i+k,),2*k) for i in range(k)))
        return graph(blocks,2*k+1),2*k
    raise ValueError(kind)

def formula(kind,k):
    """n clauses, m atoms, grounded edges, attempts, state changes, events,
    target intervals (single, pair), all intervals (single, pair), final state
    (single, pair), peak state (single, pair) as counts of logical memberships.
    """
    if kind=="facts":
        return (k,k,k,k,k,k,1,0,k,0,k,0,k,0)
    if kind=="fan":
        return (2*k,k+1,2*k,2*k,k+3,k+3,2,4,k+2,4,k,0,max(k,4),4)
    if kind=="shared":
        return (k+2,2*k+1,3*k,3*k,2*k+3,2*k+1,2,0,3*k+2,0,3*k+2,0,3*k+2,0)
    d=0 if kind=="twin" else k//2
    rescue=int(kind=="rescue")
    n=2*k+d+rescue
    m=2*k-1+d
    S=k*(k-1)+d*(d+1)//2
    P=k*k*(d+1)
    target_s=k if not d else d
    return (n,m,n,n+rescue*d,n+rescue*d,n+rescue*d,target_s,k*k,
            S+k,P,S,0 if rescue else P,max(k*k,S),P)

FIELDS=("sources","atoms","groundings","attempts","state_changes","events",
        "target_s","target_p","all_s","all_p","final_s","final_p","peak_s","peak_p")

def exact(g):
    """Independent tuple-set least model per prefix, with source groups omitted.
    Does not call tl.events, tl.meet, tl.product2, or any interval constructor.
    """
    log=[[] for _ in range(g.m)]
    w=0
    for t in range(1,g.n+1):
        def closure(remove):
            proven=set()
            while True:
                last=len(proven)
                for i,group in enumerate(g.groups[:t]):
                    if i in remove:continue
                    for _,body,h in group:
                        if set(body)<=proven:proven.add(h)
                if len(proven)==last:return proven
        masks=[gone for d in range(3) for gone in combinations(range(t),d)]
        w+=len(masks)
        truth={gone:closure(gone) for gone in masks}
        for h in truth[()]:
            one={i for i in range(t) if h not in truth[(i,)]}
            pairs={(1<<a)|(1<<b) for a,b in combinations(range(t),2)
               if a not in one and b not in one and h not in truth[(a,b)]}
            value=(sum(1<<i for i in one),frozenset(pairs))
            if not log[h] or log[h][-1][1]!=value:log[h].append((t,value))
    return log,w

def oracle(seed=561089):
    rng=random.Random(seed)
    facts=Counter()
    def check(g,mode):
        log,w=exact(g)
        s=tl.events(g,tl.Sparse(g))
        p=tl.events(g,tl.WarmPacked(g))
        if s!=log or p!=log:
            raise AssertionError((mode,g,log,s,p))
        facts[mode]+=1
        facts["world_prefixes"]+=w
        facts["events"]+=sum(map(len,log))
        facts["grouped_sources"]+=sum(len(group)>1 for group in g.groups)
    for name,ks in SIZES.items():
        for k in ks[:3]:check(build(name,k)[0],"structured")
    for _ in range(300):
        m=rng.randint(1,7)
        blocks=[]
        for i in range(rng.randint(1,10)):
            group=[]
            for __ in range(rng.randint(1,4)):
                b=tuple(rng.randrange(m) for _ in range(rng.choice((0,0,1,1,2,3))))
                group.append((b,rng.randrange(m)))
            blocks.append(tuple(group))
        check(graph(blocks,m),"random")
    return facts

