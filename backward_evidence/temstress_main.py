"""Independent, no network or model. One CPU. Timing and fresh-process RSS."""
from __future__ import annotations
from pathlib import Path
from hashlib import sha256
from collections import Counter,defaultdict
from statistics import median
from time import perf_counter_ns as ns,process_time
from itertools import chain
import os,sys,json,subprocess,gc,platform,psutil,random
import temporal_logic as tl
import temstress_cases as cases
PROC=psutil.Process()
PROC.cpu_affinity([PROC.cpu_affinity()[-1]])
BASE=Path(__file__).resolve().parent
LOCK=BASE/"temstress_lock.json"
OUT=BASE/"temstress_results.json"
SEED=561089
MODES=("state","target","all")
ALGS={"sparse":tl.Sparse,"warm_packed":tl.WarmPacked}
def config():
    names=["temstress_cases.py","temstress_main.py","temporal_logic.py","proofext_logic.py"]
    return dict(seed=SEED,
        sha256={name:sha256((BASE/name).read_bytes()).hexdigest() for name in names},
        grid={k:list(v) for k,v in cases.SIZES.items()},
        validation="300 random source-grouped cyclic graphs plus first three structured sizes per family. Independent closure under every omission of size 0,1,2 at every prefix. Closed-form counts and equality at each full grid point.",
        time="one logical CPU. Untimed correctness, cold structural build measured per n, warm medians of 5 interleaved rounds (3 if >=80,000 output records), no tracing in timed regions. Same immutable graph. Tiny cases repeated inside a round.",
        memory="fresh separate process at family maximum, one method x one mode per process, baseline just before warm table setup, OS peak working set, no tracemalloc. No time pooling across methods.",
        memory_cap="180 MiB child working set hard stop when sampled. No concurrent children. Decline to launch if <800 MiB available.",
        output="graph construction excluded. state=events with empty request, no value extraction. target and all=solve plus normalized interval records. Outer log skeleton still allocated in state-only.",
        measures="active state logical peaks are post-source settlement, not intermediates. Count each atom/cut membership once; do not multiply by lifetime. Packed worlds and structural bit capacities are logical cells; actual RSS independently measured.",
        crossing="First grid point whose median winner persists through all larger sizes in a family. Show raw curves and timing disagreements near ties.")
def verify_config():
    assert config()==json.loads(LOCK.read_text(encoding='utf8'))

def rss():
    mi=PROC.memory_info()
    return dict(rss=mi.rss,peak=getattr(mi,"peak_wset",mi.rss),private=getattr(mi,"private",0))
def invoke(g,goal,alg,mode):
    if mode=="state":
        a=ALGS[alg](g)
        # events still allocates the empty log skeleton. Retain state at return.
        tl.events(g,a,request=set())
        return a
    return tl.solve(g,alg,{goal} if mode=="target" else None)

def single(kind,k,alg,mode):
    verify_config()
    g,goal=cases.build(kind,k)
    gc.collect()
    base=rss()
    t0=ns()
    if alg=="warm_packed":tl.world_layout(g.n)
    prep_ns=ns()-t0
    warm=rss()
    t0=ns()
    result=invoke(g,goal,alg,mode)
    measured=ns()-t0
    end=rss()
    assert end["peak"]<180*2**20, (kind,k,alg,mode,end)
    print(json.dumps(dict(base=base,warm=warm,end=end,setup_ns=prep_ns,
         call_ns=measured,affinity=PROC.cpu_affinity(),logical_len=len(result.a if mode=="state" else result))))

def child(kind,k,alg,mode):
    if psutil.virtual_memory().available<800*2**20: raise RuntimeError("Low system memory")
    p=subprocess.Popen([sys.executable,'-B',__file__,'child',kind,str(k),alg,mode],
        stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    descendant=psutil.Process(p.pid)
    high=0
    available=psutil.virtual_memory().available
    while p.poll() is None:
        try:
            high=max(high,descendant.memory_info().rss)
            available=min(available,psutil.virtual_memory().available)
            if high>180*2**20:
                p.terminate()
                raise MemoryError("child over limit")
        except psutil.NoSuchProcess:pass
        try:p.wait(timeout=0.02)
        except subprocess.TimeoutExpired:pass
    stdout,stderr=p.communicate()
    if p.returncode:raise RuntimeError((kind,k,alg,mode,stderr))
    return dict(**json.loads(stdout),sampled_peak=high,min_system_available=available)

def count_output(rows):
    return tuple(sum(len(row[i]) for row in rows if row) for i in (1,2))

def inspect(g,goal,kind,k):
    targets=dict(zip(cases.FIELDS,cases.formula(kind,k)))
    s,p=Counter(),Counter()
    slog=tl.events(g,tl.Sparse(g),s)
    plog=tl.events(g,tl.WarmPacked(g),p)
    assert s==p and slog==plog
    pairs=singles=peak_p=peak_s=0
    changes=defaultdict(list)
    members=Counter()
    for log in slog:
        old_s=old_p=0
        for t,(mask,doubles) in log:
            n_s,n_p=mask.bit_count(),len(doubles)
            changes[t].append((n_s-old_s,n_p-old_p))
            members['single_memberships_emitted']+=n_s
            members['pair_memberships_emitted']+=n_p
            old_s,old_p=n_s,n_p
    for t in sorted(changes):
        singles+=sum(v[0] for v in changes[t])
        pairs+=sum(v[1] for v in changes[t])
        peak_s,peak_p=max(peak_s,singles),max(peak_p,pairs)
    intervals=[tl.intervals(log,g.n) for log in slog]
    observed=(g.n,g.m,sum(map(len,g.groups)),s['attempt'],s['state_change'],s['event'],
         *count_output([intervals[goal]]),*count_output(intervals),singles,pairs,peak_s,peak_p)
    assert observed==tuple(targets.values()),(kind,k,dict(zip(cases.FIELDS,observed)),targets)
    req={goal}
    tu=tl.events(g,tl.Sparse(g),request=req)
    assert tu[goal]==slog[goal] and sum(len(v) for v in tu)==len(slog[goal])
    assert tl.events(g,tl.WarmPacked(g),request=req)==tu
    world=1+g.n+g.n*(g.n-1)//2
    return dict(**targets,**members,read_bound=s["input_reads_bound"],target_events=len(slog[goal]),
          packed_worlds=world,packed_state_cells=g.m*world,packed_incidence_capacity_bits=2*g.n*world,
          sparse_single_capacity_bits=g.n*g.m,
          sparse_pair_occurrence_capacity_bits=peak_p*g.n,
          sparse_peak_independent_maxima_not_joint=peak_s+peak_p)

def timed(g,goal,kind,k,metrics,rng):
    worklist=[(alg,mode) for alg in ALGS for mode in MODES]
    samples=defaultdict(list)
    rounds=3 if metrics["all_p"]>=80000 else 5
    n=max(1,min(150,384//g.n))
    if metrics["all_p"]>5000:n=1
    for trial in range(rounds):
        rng.shuffle(worklist)
        for alg,mode in worklist:
            gc.collect(0)
            t=ns()
            for _ in range(n):
                z=invoke(g,goal,alg,mode)
                del z
            dt=ns()-t
            samples[alg+"/"+mode].append(dt/n/1000)
    return dict(inner=n,rounds=rounds,us={name:dict(median=median(v),samples=v) for name,v in samples.items()})

def run():
    verify_config()
    start=ns()
    cpu=process_time()
    rng=random.Random(SEED)
    out={"config_hash":sha256(LOCK.read_bytes()).hexdigest(),"python":sys.version,
       "platform":platform.platform(),"cpu_affinity":PROC.cpu_affinity(),"fields":cases.FIELDS,
       "oracle":cases.oracle(SEED),"measurements":[],"rss_fresh":[]}
    print("independent oracle",out["oracle"],flush=True)
    for kind,grid in cases.SIZES.items():
        for k in grid:
            g,goal=cases.build(kind,k)
            tl.world_layout.cache_clear()
            gc.collect()
            start_layout=ns()
            tl.world_layout(g.n)
            setup=ns()-start_layout
            measures=inspect(g,goal,kind,k)
            bench=timed(g,goal,kind,k,measures,rng)
            out["measurements"].append(dict(kind=kind,k=k,layout_cold_ns=setup,
                        metrics=measures,timing=bench,peak_so_far=rss()["peak"]))
            tl.world_layout.cache_clear()
            del g
            gc.collect()
            assert rss()["peak"]<180*2**20
        print(kind,"curves finished",rss(),flush=True)
    for kind,grid in cases.SIZES.items():
        k=grid[-1]
        for alg in ALGS:
            for mode in MODES:
                data=child(kind,k,alg,mode)
                out["rss_fresh"].append(dict(kind=kind,k=k,alg=alg,mode=mode,**data))
        print(kind,"fresh peaks done",flush=True)
    out.update(duration_s=(ns()-start)/1e9,parent_cpu_s=process_time()-cpu,parent_mem=rss())
    OUT.write_text(json.dumps(out,ensure_ascii=False,indent=1),encoding="utf8")
    print("wrote",OUT,out["duration_s"],rss(),flush=True)

if __name__=="__main__":
    if sys.argv[1]=="freeze":
        with LOCK.open("x",encoding="utf8") as f:json.dump(config(),f,indent=2)
        print(sha256(LOCK.read_bytes()).hexdigest())
    elif sys.argv[1]=="child":single(sys.argv[2],int(sys.argv[3]),sys.argv[4],sys.argv[5])
    elif sys.argv[1]=="run":run()
    else:raise SystemExit("run/freeze")
