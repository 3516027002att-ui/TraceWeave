"""Workloads and independent oracles for persistent branch proofs."""
from __future__ import annotations
from collections import Counter,defaultdict
from itertools import combinations
from hashlib import sha256
from pathlib import Path
import json,hashlib,random
import temporal_logic as tl
from proofext_fetch import CACHE
from proofext_logic import parse_theory
import forkproof_logic as fp
INPUT=CACHE/"OWA-depth-5-meta-test.jsonl"
DATA_SHA="c09fad796aaf546d6fcbfc77ecf91f935ffed3c936c2b0e96f4aa57211fad842"
GRID=[(w,d,mode) for w in (32,128,512) for d in (1,3,5) for mode in ("sparse","dense")]+[(2048,5,"sparse"),(8192,5,"sparse")]

def make_case(width,depth,mode):
    # The root supplies a broad universe in independently sourced batches.
    # At each split the alternate parent references a different fact map.
    # A first group also declares a branch-specific fact; the second derives
    # one or all new layers, grouping all instances under one local source.
    n=min(width,32)
    root=[tuple(((),x) for x in range(i,width,n)) for i in range(n)]
    chunks=[(-1,root)]
    prev=[0]
    active=2 if mode=="sparse" else width
    for l in range(1,depth+1):
        nxt=[]
        for parent in prev:
            for flag in (0,1):
                cur=l*width
                old=cur-width
                local_fact=(((),cur+flag),)
                edges=tuple((((old+(j^flag)),),cur+j) for j in range(active))
                nxt.append(len(chunks))
                chunks.append((parent,(local_fact,edges)))
        prev=nxt
    return fp.make(chunks,tuple(range(width*(depth+1))))

def example():
    # Base A -> G, left adds a new direct proof of G, right adds B then G.
    # Descendant of left adds B -> G, then B. Descendant of right adds D -> G.
    # Unequal path lengths. At right, deleting A alone should still kill G.
    chunks=[(-1,((((),0),),(((0,),1),))),
            (0,((((),1),),)),
            (0,((((),2),),(((),1),))),
            (1,((((2,),1),),(((),2),))),
            (2,((((3,),1),),))]
    return fp.make(chunks,("A","G","B","D"))

def seen_depth():
    with INPUT.open("rb") as src:assert hashlib.file_digest(src,"sha256").hexdigest()==DATA_SHA
    emitted=0
    with INPUT.open("r",encoding="utf8") as src:
        for ix,line in enumerate(src):
            v=json.loads(line)
            clauses,_=parse_theory(v["theory"])
            g=tl.graph(clauses)
            if g.n<10 or g.m<4:continue
            original=[tuple((body,h) for _,body,h in group) for group in g.groups]
            start=g.n//2
            chunks=[(-1,original[:start])]
            current=[0]
            for level in range(3):
                nxt=[]
                lo=start+(g.n-start)*level//3
                hi=start+(g.n-start)*(level+1)//3
                for parent in current:
                    for flag in (0,1):
                        piece=original[lo:hi]
                        if flag:
                            h=(ix*31+13*parent+level*7)%g.m
                            piece=piece+[(((),h),)]
                        nxt.append(len(chunks))
                        chunks.append((parent,piece))
                current=nxt
            tree=fp.make(chunks,g.atoms)
            assert fp.graph(tree,current[0]).groups==g.groups
            yield ix,tree
            emitted+=1
            if emitted==24:return

def random_tree(r):
    m=r.randrange(2,6)
    chunks=[]
    for j in range(r.randrange(3,9)):
        parent=-1 if not j else (0 if j<3 else r.randrange(j))
        groups=[]
        for _ in range(r.randrange(1,3)):
            group=[]
            for __ in range(r.randrange(1,4)):
                b=tuple(r.randrange(m) for _ in range(r.choice((0,0,1,2,3))))
                group.append((b,r.randrange(m)))
            groups.append(tuple(group))
        chunks.append((parent,groups))
    return fp.make(chunks,tuple(range(m)))

def brute(g):
    """For every valid prefix and visible source subset, rescan to the least closure."""
    observed=defaultdict(list)
    minima=defaultdict(list)
    first={}
    n=0
    for t in range(1,g.n+1):
        def close(removed):
            state=set()
            while True:
                old=len(state)
                for i in range(t):
                    if i in removed:continue
                    for bit,body,h in g.groups[i]:
                        if set(body).issubset(state):state.add(h)
                if len(state)==old:return state
        known=close(())
        n+=1
        for h in known:first.setdefault(h,t)
        onedelete={}
        for i in range(t):
            onedelete[i]=close((i,))
            n+=1
            for h in known-onedelete[i]:
                observed[h,(i,)].append(t)
                minima[h,(i,)].append(t)
        for i,j in combinations(range(t),2):
            both=close((i,j))
            n+=1
            for h in known-both:
                observed[h,(i,j)].append(t)
                if h in onedelete[i] and h in onedelete[j]:minima[h,(i,j)].append(t)
    def span(m):
        if not m:return None
        assert m==list(range(m[0],m[-1]+1))
        return (m[0],m[-1]+1)
    records={}
    for h in range(g.m):
        for d in (1,2):
            for key in combinations(range(g.n),d):
                records[h,key]=(first.get(h),span(observed[h,key]),span(minima[h,key]))
    return records,n

def reference(tree):
    # Independent graph replay with original engine, including every interior node.
    out=[]
    for j,node in enumerate(tree.nodes):
        g=fp.graph(tree,j)
        logs=tl.events(g,tl.Sparse(g))
        delta={h:[v for v in log if v[0]>node.start] for h,log in enumerate(logs) if log and log[-1][0]>node.start}
        out.append(delta)
    return out

def polluted(tree,index,broken):
    """Compare branch-resolved current truth, provenance and local histories."""
    errors=Counter()
    for j,node in enumerate(tree.nodes):
        if not j:continue
        a={}
        b={}
        for n in tree.paths[j]:
            for h,row in index[n].items():a[h]=row[-1][1]
            for h,row in broken[n].items():b[h]=row[-1][1]
        common=a.keys()&b.keys()
        errors["versions"]+=1
        errors["history_wrong_versions"]+=int(index[j]!=broken[j])
        errors["proof_status_wrong_atoms"]+=len(a.keys()^b.keys())
        errors["same_status_wrong_cuts"]+=sum(a[x]!=b[x] for x in common)
        errors["current_comparisons"]+=len(a.keys()|b.keys())
        errors["current_wrong_versions"]+=int(a!=b)
    return errors

def audit(tree,full=False):
    counters=Counter()
    target=reference(tree)
    for name in ("copy","rollback","independent"):
        assert fp.build(tree,name)==target
        if name!="independent":assert fp.build(tree,name,reverse=True)==target
    wrong=fp.build(tree,"unsafe")
    counters.update(polluted(tree,target,wrong))
    counters["trees"]+=1
    counters["nodes"]+=len(tree.nodes)
    counters["local_events"]+=sum(len(log) for delta in target for log in delta.values())
    for j,node in enumerate(tree.nodes):
        if not full:continue
        g=fp.graph(tree,j)
        direct,k=brute(g)
        counters["world_prefixes"]+=k
        for (h,keys),ans in direct.items():
            refs=tuple(fp.source(tree,j,x) for x in keys)
            found=fp.lookup(tree,target,j,h,refs)
            assert found==ans,(tree,j,h,keys,ans,found)
            counters["source_queries"]+=1
            if len(keys)==2 and ans[1] and ans[2]!=ans[1]:
                counters["pair_loss_differs_from_minimal"]+=1
        for sib in tree.children[node.parent] if node.parent>=0 else ():
            if sib==j:continue
            try:fp.lookup(tree,target,j,0,((sib,0),))
            except KeyError:counters["foreign_rejected"]+=1
            else:raise AssertionError("cross-branch source alias")
    return counters

def golden():
    r=random.Random(48719)
    counts=Counter()
    tree=example()
    counts.update(audit(tree,True))
    direct=fp.build(tree,"rollback")
    bad=fp.build(tree,"unsafe")
    src=((0,0),)
    details={}
    for j in range(len(tree.nodes)):
        good=fp.lookup(tree,direct,j,1,src)
        mistaken=fp.lookup(tree,bad,j,1,src)
        details[j]=dict(parent=tree.nodes[j].parent,path=tree.paths[j],single_A_good=good,
                        single_A_wrong=mistaken,events_good=str(direct[j].get(1)),events_wrong=str(bad[j].get(1)))
    for _ in range(144):counts.update(audit(random_tree(r),True))
    return counts,details

