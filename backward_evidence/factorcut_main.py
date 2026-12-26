"""Controlled CPU replay; no training, no model, no other data split."""
from __future__ import annotations
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter_ns as now,process_time
import sys,psutil,os,gc,subprocess,platform,random,json
import factorcut_logic as f
import factorcut_check as c
import temporal_logic as tl
BASE=Path(__file__).resolve().parent
LOCK=BASE/"factorcut_lock.json"
OUT=BASE/"factorcut_results.json"
P=psutil.Process()
P.cpu_affinity([P.cpu_affinity()[-1]])
RNG=random.Random(412731)
MODES=("state","target","all")
QUERIES=("count","first","point")
MEMORY_CASES=("facts","twin","tail","rescue","ladder")
def plan():
    return {"code":{fn:sha256((BASE/fn).read_bytes()).hexdigest() for fn in
        ["factorcut_logic.py","factorcut_check.py","factorcut_main.py","temporal_logic.py",
         "temstress_cases.py","proofext_logic.py"]},
        "split":"already inspected ProofWriter OWA depth-5, synthetic and random only",
        "depth5":c.SHA,"seed":412731,"grid":{k:list(v) for k,v in c.SIZES.items()},
        "correctness":"Exhaust all canonical four-source antichain operations, 4096 small graphs, 700 random source-grouped graphs and 8 small stressors at every prefix under every removal of size <=2. Compare larger graphs and seen depth-5 against both existing engines including all events, intervals, first witness membership, exact counts and specific failure queries.",
        "semantics":"Maintenance via events(empty request). Target/all entire signed-atom temporal interval histories as Python dictionaries. Post-settlement query on proved atoms: count pure pair cuts, any valid first pair or none, loss of proof after specified two-source deletion including singleton causes. First is one arbitrary valid pair, no ordering promised.",
        "synth_time":"Single logical CPU, primary synthetic 5 randomized interleaved rounds, 3 if >=80000 pairs, no parsing, deterministic inner repetition for small cases. Layout precomputed for warm baseline. Precomputed state read queries in isolated loops, same masks for all solvers.",
        "depth5_time":"Streaming, graph building excluded. Per graph per method 3 randomized rounds, sum times within each round. All output and state. Queries on all final proved heads. No held-out inference.",
        "memory":"One process per selected largest synthetic family, algorithm and mode. OS peak working set including graph and warm table. Single worker, approximately 150 MiB cap. No model."}

def mem():
    x=P.memory_info()
    return {"rss":x.rss,"peak":getattr(x,"peak_wset",x.rss),"private":getattr(x,"private",0)}

def invoke(g,alg,mode,goal):
    if mode=="state":
        obj=f.METHODS[alg][0](g)
        tl.events(g,obj,request=set())
        return obj
    req={goal} if mode=="target" else None
    if alg=="factor":return f.solve(g,req)
    return tl.solve(g,alg,req)

def verify():
    assert plan()==json.loads(LOCK.read_text(encoding='utf8'))

def child(kind,k,alg,mode):
    verify()
    g,j=c.construct(kind,k)
    gc.collect()
    base=mem()
    start=now()
    if alg=="warm_packed":tl.world_layout(g.n)
    setup=now()-start
    warm=mem()
    result=invoke(g,alg,mode,j)
    end=mem()
    assert end["peak"]<150*2**20
    print(json.dumps(dict(base=base,warm=warm,end=end,setup_ns=setup)))

def fresh(kind,k,alg,mode):
    if psutil.virtual_memory().available<720*2**20:raise MemoryError("low available system memory")
    proc=subprocess.Popen([sys.executable,"-B",__file__,"child",kind,str(k),alg,mode],
        stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    side=psutil.Process(proc.pid)
    while proc.poll() is None:
        try:
            if side.memory_info().rss>150*2**20:
                proc.terminate()
                raise MemoryError("child working set cap")
        except psutil.NoSuchProcess:pass
        try:proc.wait(timeout=.025)
        except subprocess.TimeoutExpired:pass
    stdout,stderr=proc.communicate()
    if proc.returncode:raise RuntimeError((kind,k,alg,mode,stderr))
    return dict(kind=kind,k=k,alg=alg,mode=mode,**json.loads(stdout))

def settled(g):
    return {name:invoke(g,name,"state",0) for name in f.METHODS}

def lookup(g,goal,states):
    refs=states["sparse"].a
    j=goal
    pairs=refs[j][1]
    masks=(3,1|(1<<(g.n-1)),3<<(g.n-2),next(iter(pairs),3))
    samples=defaultdict(list)
    work=[(mode,alg) for mode in QUERIES for alg in f.METHODS]
    for rep in range(5):
        RNG.shuffle(work)
        for mode,alg in work:
            state=states[alg]
            _,count,first,point=f.METHODS[alg]
            t=now()
            if mode=="first":
                for _ in range(160):x=first(state,j)
            elif mode=="count":
                for _ in range(160):x=count(state,j)
            else:
                for _ in range(40):
                    for key in masks:x=point(state,j,key)
            samples[alg+"/"+mode].append((now()-t)/160)
    return {k:dict(ns_median=median(v),samples=v) for k,v in samples.items()}

def synthetic(kind,k):
    g,goal=c.construct(kind,k)
    gc.collect()
    tl.world_layout.cache_clear()
    t=now()
    tl.world_layout(g.n)
    layout=now()-t
    validation=c.verify_graph(g)
    states=settled(g)
    post=lookup(g,goal,states)
    ps=states["sparse"].a[goal]
    qlog=tl.events(g,f.Factor(g),request={goal})
    target=f.intervals(qlog[goal],g.n)
    desc=dict(target_single=ps[0].bit_count(),target_pure_pairs=len(ps[1]),
              target_history_pairs=len(target[2]),target_history_single=len(target[1]))
    if kind in ("match","ladder"):assert desc["target_pure_pairs"]==k
    del states,qlog,target,ps
    samples=defaultdict(list)
    inner=1 if validation["pair_intervals"]>=2000 else max(1,160//g.n)
    n=3 if validation["pair_intervals"]>=80000 else 5
    queue=[(alg,mode) for alg in f.METHODS for mode in MODES]
    for rep in range(n):
        RNG.shuffle(queue)
        for name,mode in queue:
            gc.collect(0)
            t=now()
            for _ in range(inner):
                z=invoke(g,name,mode,goal)
                del z
            samples[name+"/"+mode].append((now()-t)/inner/1000)
    tm={k:dict(us_median=median(v),samples=v) for k,v in samples.items()}
    tl.world_layout.cache_clear()
    return dict(kind=kind,k=k,counts=validation,**desc,queries=post,call=tm,layout_ns=layout,rounds=n,inner=inner)

def real():
    runs=[Counter() for _ in range(3)]
    costs=Counter()
    signs=Counter()
    reports=Counter()
    grouped=defaultdict(Counter)
    for ix,g in enumerate(c.depth5()):
        row=c.verify_graph(g)
        costs.update(row)
        states=settled(g)
        jlist=[j for j,h in enumerate(states["sparse"].a) if h is not None]
        masks=[1|(1<<(g.n-1)) for _ in jlist]
        assert g.n>1
        bucket="no_pair" if not row["pair_intervals"] else "any_pair"
        grouped[bucket]["theories"]+=1
        grouped[bucket]["largest_final_family"]=max(grouped[bucket]["largest_final_family"],
              max([len(states["sparse"].a[j][1]) for j in jlist] or [0]))
        for rep in range(3):
            methods=list(f.METHODS)
            RNG.shuffle(methods)
            for alg in methods:
                state=states[alg]
                _,count,first,point=f.METHODS[alg]
                t=now()
                obj=invoke(g,alg,"state",0)
                del obj
                duration=now()-t
                runs[rep][alg+"/state"]+=duration
                grouped[bucket][alg+"/state_ns"]+=duration
                t=now()
                obj=invoke(g,alg,"all",0)
                del obj
                duration=now()-t
                runs[rep][alg+"/all"]+=duration
                grouped[bucket][alg+"/all_ns"]+=duration
                t=now()
                for j in jlist:r=count(state,j)
                runs[rep][alg+"/count"]+=now()-t
                t=now()
                for j in jlist:r=first(state,j)
                runs[rep][alg+"/first"]+=now()-t
                t=now()
                for j,pair in zip(jlist,masks):r=point(state,j,pair)
                runs[rep][alg+"/point"]+=now()-t
        if ix%100==0:assert mem()["peak"]<150*2**20
    assert costs["theories"]==948
    return dict(totals=costs,times_ns=runs,by_history=grouped,median_ms={key:median(x[key] for x in runs)/1e6 for key in runs[0]})

def run():
    verify()
    t0=now()
    cpu=process_time()
    result=dict(hash=sha256(LOCK.read_bytes()).hexdigest(),python=sys.version,platform=platform.platform(),
                 cpu_affinity=P.cpu_affinity(),independent=c.independent(),synthetic=[],fresh=[])
    print("oracle",result["independent"],flush=True)
    result["real"]=real()
    print("depth-5",result["real"]["totals"],result["real"]["median_ms"],flush=True)
    for kind,grid in c.SIZES.items():
        for k in grid:
            result["synthetic"].append(synthetic(kind,k))
            assert mem()["peak"]<150*2**20
        print(kind,"done",mem(),flush=True)
    for kind in MEMORY_CASES:
        k=c.SIZES[kind][-1]
        for alg in f.METHODS:
            for mode in ("state","all"):
                result["fresh"].append(fresh(kind,k,alg,mode))
        print(kind,"independent memory done",flush=True)
    result.update(duration_s=(now()-t0)/1e9,parent_cpu_s=process_time()-cpu,parent_mem=mem())
    OUT.write_text(json.dumps(result,indent=1),encoding="utf8")
    print("finished",OUT,result["duration_s"],mem(),flush=True)

if __name__=="__main__":
    if sys.argv[1]=="freeze":
        with LOCK.open('x',encoding='utf8') as stream:json.dump(plan(),stream,indent=2)
        print(sha256(LOCK.read_bytes()).hexdigest())
    elif sys.argv[1]=="child":child(sys.argv[2],int(sys.argv[3]),sys.argv[4],sys.argv[5])
    elif sys.argv[1]=="run":run()
