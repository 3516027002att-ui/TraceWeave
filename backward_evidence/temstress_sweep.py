"""Exploratory topology sweeps after the primary benchmark, held n and m fixed."""
from __future__ import annotations
from pathlib import Path
import sys,json,gc,random,psutil
from time import perf_counter_ns as ns,process_time
from statistics import median
from hashlib import sha256
from collections import Counter,defaultdict
import temporal_logic as tl
import temstress_cases as cs
import temstress_main as main
LOCK=main.BASE/"temstress_sweep_lock.json"
OUT=main.BASE/"temstress_sweep_results.json"
Ks=(1,2,3,4,6,8,12,16,24,32,48,64,96,128)
Fine={"fan":(24,28,32,36,40,44,48,52,56,64),
      "shared":(32,40,48,56,64,72,80,88,96,104)}
def setup():
    return {"sha256":[sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),main.LOCK,main.OUT)],
      "topology":"exploratory matched sweep, n=64/128/256, k<=n/2, two chains of length k produce goal, remainder disconnected single facts. Both orderings. All n attempts, n-1 atoms, n events, k^2 required pair intervals at goal, source groups are distinct. State timing only.",
      "fine":"Primary fan and shared curves, retime around apparent sign switches, post hoc.",
      "times":"state only, 13 paired rounds in random order. Inner repeats >=1 and roughly 0.45 ms of work when tiny. Report median of paired ratios and 13 paired times, 10% lead and >=10 wins required to label decisive.",
      "counts":"joint sparse logical peak post-source, exact memberships. Test observed attempts, all records and active bits.",
      "ks":list(Ks),"fine_grid":{k:list(v) for k,v in Fine.items()}}

def make(n,k,first):
    block=[]
    rest=n-2*k
    for path in range(2):
        body=()
        for t in range(k):
            h=0 if t==k-1 else 1+path*(k-1)+t
            block.append(((body,h),))
            body=(h,)
    padding=[(((),2*k-1+i),) for i in range(rest)]
    return cs.graph((padding+block if first else block+padding),n-1)

def memberships(log):
    edits=defaultdict(int)
    for row in log:
        prev=0
        for t,(s,p) in row:
            x=s.bit_count()+len(p)
            edits[t]+=x-prev
            prev=x
    peak=curr=0
    for t in sorted(edits):
        curr+=edits[t]
        peak=max(peak,curr)
    return dict(joint_peak=peak,final=curr)

def audit(g,k):
    counts=Counter()
    log=tl.events(g,tl.Sparse(g),counts)
    assert log==tl.events(g,tl.WarmPacked(g))
    looks=memberships(log)
    target=tl.intervals(log[0],g.n)
    assert counts["attempt"]==counts["state_change"]==counts["event"]==g.n
    assert g.m==g.n-1
    assert len(target[1])==k and len(target[2])==k*k
    assert looks['joint_peak']==looks['final']==(g.n-2*k)+k*(k-1)+k*k
    return dict(goal_pairs=k*k,attempts=counts["attempt"],state_changes=counts["state_change"],
         final_single=looks["final"]-k*k,**looks)

def measure(g,rng):
    def run(name,n):
        start=ns()
        for _ in range(n):
            z=main.invoke(g,0,name,"state")
            del z
        return (ns()-start)/n/1e3
    modes=["sparse","warm_packed"]
    warm=max(run(x,2) for x in modes)
    inner=min(40,max(1,int(450/warm)))
    samples=defaultdict(list)
    for _ in range(13):
        rng.shuffle(modes)
        for name in modes:
            samples[name].append(run(name,inner))
    s,p=samples["sparse"],samples["warm_packed"]
    ratios=[x/y for x,y in zip(s,p)]
    r=median(ratios)
    ws=sum(x<1 for x in ratios)
    wp=sum(x>1 for x in ratios)
    tag="sparse" if r<=1/1.10 and ws>=10 else "warm_packed" if r>=1.10 and wp>=10 else "mixed"
    return dict(samples=samples,inner=inner,sparse_us=median(s),packed_us=median(p),
                 median_ratio=r,sparse_wins=ws,packed_wins=wp,tag=tag)

def run():
    main.verify_config()
    assert setup()==json.loads(LOCK.read_text(encoding="utf8"))
    start=ns()
    cpu=process_time()
    rng=random.Random(1993)
    obj=dict(sha256=sha256(LOCK.read_bytes()).hexdigest(),exact_peaks=[],fine=[],matched=[])
    for kind,grid in cs.SIZES.items():
        for k in grid:
            g,_=cs.build(kind,k)
            stats=memberships(tl.events(g,tl.Sparse(g)))
            obj["exact_peaks"].append(dict(kind=kind,k=k,**stats))
    for kind,grid in Fine.items():
        for k in grid:
            g,_=cs.build(kind,k)
            tl.world_layout.cache_clear()
            tl.world_layout(g.n)
            gc.collect()
            obj["fine"].append(dict(kind=kind,k=k,**measure(g,rng)))
    print("fine sweep complete",flush=True)
    for n in (64,128,256):
        tl.world_layout.cache_clear()
        gc.collect()
        tl.world_layout(n)
        cells=[(k,first) for k in Ks if k*2<=n for first in (True,False)]
        rng.shuffle(cells)
        for k,first in cells:
            g=make(n,k,first)
            logical=audit(g,k)
            gc.collect()
            obj["matched"].append(dict(n=n,k=k,padding_first=first,**logical,**measure(g,rng)))
        print(n,main.rss(),flush=True)
    obj.update(duration_s=(ns()-start)/1e9,cpu_s=process_time()-cpu,memory=main.rss())
    assert obj["memory"]["peak"]<180*2**20
    OUT.write_text(json.dumps(obj,indent=1),encoding="utf8")

if __name__=="__main__":
    if sys.argv[1]=="freeze":
        with LOCK.open("x",encoding="utf8") as f:json.dump(setup(),f,indent=2)
        print(sha256(LOCK.read_bytes()).hexdigest())
    else:run()
