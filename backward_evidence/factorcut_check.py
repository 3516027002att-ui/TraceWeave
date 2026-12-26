"""Independent verification and adversarial cases for factored cut maintenance."""
from collections import Counter
from itertools import product,combinations
from hashlib import sha256
from pathlib import Path
import json,random
import factorcut_logic as f
import temporal_logic as tl
from proofext_logic import parse_theory
from proofext_fetch import CACHE
from temstress_cases import build,graph,exact
DATA=CACHE/"OWA-depth-5-meta-test.jsonl"
SHA="c09fad796aaf546d6fcbfc77ecf91f935ffed3c936c2b0e96f4aa57211fad842"
SIZES={"facts":(32,128,256),"twin":(4,16,64,128,160),"fan":(4,32,128),
       "shared":(8,64,192),"tail":(4,16,32,64),"rescue":(4,16,32,64),
       "match":(4,16,64,128),"ladder":(4,16,64,128)}
def construct(kind,k):
    if kind not in ("match","ladder"):return build(kind,k)
    groups=[]
    if kind=="match":
        # Each input has two alternative one-source proofs. The conjunction of
        # all inputs has exactly k disjoint pure pairs plus its rule singleton.
        for i in range(k):
            groups.extend([(((),i),),(((),i),)])
        groups.append(((tuple(range(k)),k),))
        return graph(groups,k+1),k
    # A sequence of binary merge rules; repeated union of a growing sparse family.
    # All k inputs have two alternative one-source proofs. The i-th conjunction
    # keeps i pair cuts and all i-1 earlier rule singletons.
    for i in range(k):groups.extend([(((),i),),(((),i),)])
    prior=0
    for i in range(1,k):
        h=k+i-1
        groups.append((((prior,i),h),))
        prior=h
    return graph(groups,2*k-1),prior

def check_queries(g,x,states,counter,all_masks):
    """On the final prefix check before digesting. No set materialization for queries."""
    for j,log in enumerate(x):
        if not log:continue
        s,p=log[-1][1]
        for name,state in states.items():
            _,count,first,point=f.METHODS[name]
            assert count(state,j)==len(p)
            lead=first(state,j)
            assert (lead in p if p else lead is None)
            if all_masks:
                masks=[(1<<a)|(1<<b) for a,b in combinations(range(g.n),2)]
            else:
                masks=[] if g.n<2 else [3,1|(1<<(g.n-1)),3<<(g.n-2)]
                if p:masks.append(next(iter(p)))
            for mask in masks:assert point(state,j,mask)==bool(s&mask or mask in p)
            counter[name+"_point"]+=len(masks)
        counter["final_heads"]+=1
        counter["final_pairs"]+=len(p)
        counter["heads_with_pairs"]+=int(bool(p))

def verify_graph(g,full=False):
    stats=Counter()
    states={}
    z={}
    for name,(cls,*_) in f.METHODS.items():
        state=cls(g)
        states[name]=state
        attempts=Counter()
        log=tl.events(g,state,attempts)
        if name=="factor":
            extracted=[[ (t,f.normalized(v)) for t,v in row ] for row in log]
            assert [f.intervals(row,g.n) for row in log]==[tl.intervals(row,g.n) for row in extracted]
            ids={}
            for value in state.a:
                if value is None or value[1] is None:continue
                s,r=value
                assert not r.support&s
                assert r.size==sum(js.bit_count() for js in r.rows.values())
                assert all(i and i&(i-1)==0 and js and not js&((i<<1)-1) for i,js in r.rows.items())
                ids[id(r)]=r
                stats["row_refs"]+=len(r.rows)
            stats["physical_row_entries"]=sum(len(r.rows) for r in ids.values())
            stats["distinct_row_stores"]=len(ids)
            log=extracted
        if name=="sparse":
            base_stats=attempts
            stats.update(attempts)
        else:assert base_stats==attempts
        z[name]=log
    assert z['factor']==z["sparse"]==z["warm_packed"]
    if full:
        oracle,worlds=exact(g)
        assert z['sparse']==oracle
        stats["world_prefixes"]+=worlds
    check_queries(g,z["sparse"],states,stats,full)
    stats["theories"]=1
    stats["atom_slots"]=g.m
    stats["sources"]=g.n
    counts=Counter()
    for row in z["sparse"]:
        if row:
            _,a,b=tl.intervals(row,g.n)
            stats["single_intervals"]+=len(a)
            stats["pair_intervals"]+=len(b)
    return stats

def independent():
    """All canonical singleton/pair antichains of four source IDs, including robust."""
    U=list(range(4))
    pairs=list(combinations(U,2))
    states=[]
    for s in range(16):
        possible=[(a,b) for a,b in pairs if not (s&((1<<a)|(1<<b)))]
        for pick in range(1<<len(possible)):
            cells={}
            proper=set()
            for j,(a,b) in enumerate(possible):
                if pick&(1<<j):
                    cells[1<<a]=cells.get(1<<a,0)|(1<<b)
                    proper.add((1<<a)|(1<<b))
            this=(s,f.freeze(cells))
            worlds=frozenset(z for z in range(1,16) if z.bit_count()<=2 and (s&z or z in proper))
            states.append((this,worlds))
    def inverse(worlds):
        mask=sum(v for v in worlds if v.bit_count()==1)
        return mask,frozenset(v for v in worlds if v.bit_count()==2 and not v&mask)
    for (left,la),(right,lb) in product(states,repeat=2):
        assert f.normalized(f.meet(left,right))==inverse(la&lb)
        assert f.normalized(f.product(0,[left,right],(0,1)))==inverse(la|lb)
        for i in range(4):
            bit=1<<i
            gone={v for v in range(1,16) if v.bit_count()<=2 and v&bit}
            assert f.normalized(f.product(bit,[left,right],(0,1)))==inverse(la|lb|gone)
    c=Counter(antichains=len(states),pairwise_algebra_checks=6*len(states)**2)
    possible=[(body,h) for body in ((),(0,),(1,),(0,1)) for h in range(2)]
    for rows in product(possible,repeat=4):
        g=graph([(row,) for row in rows],2)
        c.update(verify_graph(g,True))
        c["exhaustive"]+=1
    rng=random.Random(412731)
    for _ in range(700):
        m=rng.randint(1,7)
        groups=[]
        for t in range(rng.randint(1,10)):
            rows=[]
            for _ in range(rng.randint(1,4)):
                body=tuple(rng.randrange(m) for j in range(rng.choice([0,0,1,1,2,2,3,4])))
                rows.append((body,rng.randrange(m)))
            groups.append(tuple(rows))
        c.update(verify_graph(graph(groups,m),True))
        c["random"]+=1
    for kind in SIZES:
        k=3 if kind in ("fan","shared") else 2
        c.update(verify_graph(construct(kind,k)[0],True))
        c["structured"]+=1
    return c

def depth5():
    with DATA.open('rb') as src:assert __import__("hashlib").file_digest(src,"sha256").hexdigest()==SHA
    with DATA.open("r",encoding="utf8") as src:
        for line in src:
            # Construct exclusively from the rendered context, no proof or answer fields.
            raw=json.loads(line)["theory"]
            clauses,_=parse_theory(raw)
            yield tl.graph(clauses)

