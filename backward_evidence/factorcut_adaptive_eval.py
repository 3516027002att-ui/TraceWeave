"""Exploratory matched comparison, after the first benchmark. No packed layout."""
from pathlib import Path
from collections import Counter,defaultdict
from itertools import product
from hashlib import sha256
from time import perf_counter_ns as ns,process_time
from statistics import median
import json,random,sys,psutil,gc
import factorcut_main as primary
import factorcut_logic as f
import factorcut_check as c
import factorcut_adaptive as a
import temporal_logic as tl
LOCK=primary.BASE/"factorcut_adaptive_lock.json"
OUT=primary.BASE/"factorcut_adaptive_results.json"
ALGS={"sparse":tl.Sparse,"factor":f.Factor,"adaptive":a.Adaptive}
GRID=(("twin",160),("ladder",128),("tail",64),("rescue",64),("match",64),
      ("fan",128),("shared",192),("facts",256))
R=random.Random(156751)
def setup():
    return {"hashes":{p.name:sha256(p.read_bytes()).hexdigest() for p in
        (primary.LOCK,primary.OUT,Path(__file__),primary.BASE/"factorcut_adaptive.py")},
        "grid":[list(x) for x in GRID],"seed":156751,
        "method":"If both sides have >=2 exclusive singleton causes, promote product to rows. Preserve explicit representation for narrow sparse cuts. Compare mixed states by semantic equality before advertising an update.",
        "validation":"All 113 four-source antichains x four input representation assignments x every ordered pair. 300 random fresh graphs independently checked. Large and depth5 graph logs, event counters and intervals compared to the original Sparse algorithm.",
        "timings":"Matched state and full history. Warm medians of 5 randomized rounds or 3 if >=80000 interval pairs. Streaming depth5 repeated three times per graph and summed per round. No held-out claims."}

def algebra():
    states=[]
    for mask in range(16):
        bits=[v for v in range(1,16) if v.bit_count()==2 and not v&mask]
        for idx in range(1<<len(bits)):
            states.append((mask,frozenset(v for i,v in enumerate(bits) if idx&(1<<i))))
    tests=0
    for l,r in product(states,repeat=2):
        expected=tl.meet(l,r)
        prod=tl.product2(1,[l,r],(0,1))
        for x,y in product((l,a.rows(l)),(r,a.rows(r))):
            assert a.same(x,y)==(l==r)
            assert a.normalize(a.adaptive_meet(x,y))==expected
            assert a.normalize(a.sparse_join(1,[x,y],(0,1)))==prod
            tests+=3
    return tests

def check(g,oracle=False):
    base=Counter()
    ac=Counter()
    s=tl.events(g,tl.Sparse(g),base)
    ad=a.Adaptive(g)
    m=tl.events(g,ad,ac)
    assert ac==base
    out=Counter()
    for row1,row2 in zip(s,m):
        assert row1==[(t,a.normalize(v)) for t,v in row2]
        assert tl.intervals(row1,g.n)==a.intervals(row2,g.n)
        out["history_with_rows"]+=sum(isinstance(v[1],f.Rows) for t,v in row2)
        out["history_explicit_pairs"]+=sum(bool(v[1]) and not isinstance(v[1],f.Rows) for t,v in row2)
        out["history_events"]+=len(row2)
    if oracle:
        direct,n=c.exact(g)
        assert direct==s
        out["world_prefixes"]+=n
    out["graphs"]+=1
    return out
def apply(g,name,mode):
    if mode=="state":
        obj=ALGS[name](g)
        tl.events(g,obj,request=set())
        return obj
    if name=="adaptive":return a.solve(g)
    if name=="factor":return f.solve(g)
    return tl.solve(g,"sparse")
def times(g,r=3):
    order=list(product(ALGS,("state","all")))
    result=defaultdict(list)
    for _ in range(r):
        R.shuffle(order)
        for name,mode in order:
            t=ns()
            z=apply(g,name,mode)
            del z
            result[name+"/"+mode].append((ns()-t)/1000)
    return result
def verify_random():
    counter=Counter()
    for _ in range(300):
        m=R.randint(1,7)
        groups=[]
        for i in range(R.randint(2,10)):
            edges=[]
            for _ in range(R.randint(1,5)):
                body=tuple(R.randrange(m) for j in range(R.choice((0,0,1,1,2,3))))
                edges.append((body,R.randrange(m)))
            groups.append(tuple(edges))
        counter.update(check(c.graph(groups,m),True))
    return counter

def run():
    primary.verify()
    assert setup()==json.loads(LOCK.read_text(encoding="utf8"))
    t0=ns()
    cpu=process_time()
    out=dict(hash=sha256(LOCK.read_bytes()).hexdigest(),algebra=algebra(),random=verify_random(),synthetic=[])
    print("independent",out["algebra"],out["random"],flush=True)
    totals=Counter()
    times_real=defaultdict(lambda:[0.]*3)
    for g in c.depth5():
        totals.update(check(g))
        for key,vals in times(g).items():
            for i,val in enumerate(vals):times_real[key][i]+=val
    assert totals["graphs"]==948
    out["real"]=dict(counts=totals,times_us=times_real)
    print("real",totals,{k:median(v) for k,v in times_real.items()},flush=True)
    for kind,k in GRID:
        g,_=c.construct(kind,k)
        counts=check(g)
        gc.collect()
        vals=times(g,3 if kind in ("tail","rescue") else 5)
        out["synthetic"].append(dict(kind=kind,k=k,counts=counts,times_us=vals))
        print(kind,{k:median(v) for k,v in vals.items()},flush=True)
        assert primary.mem()["peak"]<135*2**20
    out.update(duration_s=(ns()-t0)/1e9,process_cpu_s=process_time()-cpu,memory=primary.mem())
    OUT.write_text(json.dumps(out,indent=1),encoding="utf8")
    print("done",out["duration_s"],out["memory"])

if __name__=="__main__":
    if sys.argv[1]=="freeze":
        with LOCK.open("x",encoding="utf8") as stream:json.dump(setup(),stream,indent=2)
        print(sha256(LOCK.read_bytes()).hexdigest())
    else:run()
