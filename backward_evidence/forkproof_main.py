"""CPU-only fork evaluation, one active process plus a resource monitor."""
from __future__ import annotations
from collections import Counter,defaultdict
from pathlib import Path
from time import perf_counter_ns as now,process_time
from statistics import median
from hashlib import sha256
import sys,json,random,psutil,subprocess,gc,platform
import forkproof_logic as fp
import forkproof_cases as c
P=psutil.Process()
P.cpu_affinity([P.cpu_affinity()[-1]])
BASE=Path(__file__).resolve().parent
LOCK=BASE/"forkproof_lock.json"
OUT=BASE/"forkproof_results.json"
ALGS=("independent","copy","rollback")
SEED=899801
R=random.Random(SEED)
FRESH=((8192,5,"sparse"),(512,5,"dense"),(128,5,"dense"))
def config():
    names=["forkproof_cases.py","forkproof_logic.py","forkproof_main.py","temporal_logic.py","proofext_logic.py"]
    return {"code":{name:sha256((BASE/name).read_bytes()).hexdigest() for name in names},
       "depth5":c.DATA_SHA,"seed":SEED,
       "contract":"An immutable tree of already grounded Horn clause groups with a fixed atom universe. Every interior and terminal version queryable. Source identity is (version, local ordinal). Persistent per-node events with per-atom lookup and explicit history on request. Input pre-existing graph and individual atom names excluded.",
       "grid":[list(x) for x in c.GRID],"fresh":[list(x) for x in FRESH],
       "verify":"All 144 seeded random trees plus hand case, direct fixed point at every prefix under all 0/1/2 visible source omissions. Source loss vs minimal pair interval, source visibility. Every synthetic and selected already seen depth5 version compared with independent original solver. Traversal order reversal tested.",
       "negative_control":"Unsafe mutable state crosses siblings; compare local events and reconstructed current terminal status and cuts. Never interpreted as an alternative correct solver.",
       "depth5_use":"First 24 seen depth5 theories with n>=10 and m>=4, first half common, next thirds interleaved with one generated branch-specific fact or unchanged. Original left path asserted identical. No questions, no gold or other splits.",
       "time":"Median of 5 randomized interleaved runs on small and 3 on >=512 or 5-deep synthetic, 3 per depth5 theory. Build with persistent output (or empty event sink). Replay all versions independently with only the local event suffix retained. Copy immutable pointer arrays only for non-last children. Rollback records original values of slots modified in the active subtree only. Read one named single and pair per version and full explicit intervals in a stream after a common index exists.",
       "memory":"Current working set before index construction, OS peak in separate process per case/method with durable output only. Guard 150 MiB per worker. One CPU, sequential visits, no OS-level thread throughput."}
def verify():
    assert json.loads(LOCK.read_text(encoding="utf8"))==config()
def mem():
    v=P.memory_info()
    return dict(rss=v.rss,peak=getattr(v,"peak_wset",v.rss))
def details(tree):
    rows={}
    ref=None
    for name in ALGS:
        stats=Counter()
        out=fp.build(tree,name,stats)
        if ref is not None:assert ref==out
        else:ref=out
        rows[name]=stats
    assert rows["rollback"]["attempt"]==rows["copy"]["attempt"]
    assert rows["rollback"]["events"]==rows["copy"]["events"]
    return rows
def stream_all(tree,out):
    counts=Counter()
    for j,path in enumerate(tree.paths):
        keys=set().union(*(out[k] for k in path))
        for a in keys:
            first,s,p=fp.intervals(tree,out,j,a)
            counts["proved"]+=1
            counts["singles"]+=len(s)
            counts["pairs"]+=len(p)
    return counts
def stream_lookup(tree,out):
    records=[]
    for j,path in enumerate(tree.paths):
        node=tree.nodes[j]
        last=(j,len(node.groups)-1)
        goal=next(iter(out[j]),0)
        records.append(fp.lookup(tree,out,j,goal,((0,0),)))
        if last!=(0,0):records.append(fp.lookup(tree,out,j,goal,((0,0),last)))
    return records
def bench(tree,reps):
    q=[(a,b) for a in ALGS for b in ("index","state")]
    samples=defaultdict(list)
    for _ in range(reps):
        R.shuffle(q)
        for alg,mode in q:
            gc.collect(0)
            t=now()
            x=fp.build(tree,alg,record=mode=="index")
            del x
            samples[alg+"/"+mode].append((now()-t)/1000)
    ref=fp.build(tree,"rollback")
    counts=Counter()
    for _ in range(reps):
        t=now()
        calls=stream_lookup(tree,ref)
        samples["post/lookup"].append((now()-t)/1000)
        t=now()
        counts=stream_all(tree,ref)
        samples["post/stream_all"].append((now()-t)/1000)
    counts["queries"]=len(calls)
    return dict(times_us=samples,output=counts)
def measure(tree,reps):
    checked=c.audit(tree)
    work=details(tree)
    result=bench(tree,reps)
    return dict(checked=checked,work=work,**result,atoms=tree.m,versions=len(tree.nodes),
         max_depth=max(node.depth for node in tree.nodes),
         leaf_count=sum(not z for z in tree.children),
         groups=sum(len(node.groups) for node in tree.nodes))
def fresh(w,d,mode,alg):
    if psutil.virtual_memory().available<650*2**20:raise MemoryError("system RAM low")
    p=subprocess.Popen([sys.executable,"-B",__file__,"child",str(w),str(d),mode,alg],text=True,
         stdout=subprocess.PIPE,stderr=subprocess.PIPE,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    worker=psutil.Process(p.pid)
    while p.poll() is None:
        try:
            if worker.memory_info().rss>150*2**20:
                p.terminate()
                raise MemoryError("RSS limit")
        except psutil.NoSuchProcess:pass
        try:p.wait(timeout=.025)
        except subprocess.TimeoutExpired:pass
    text,err=p.communicate()
    if p.returncode:raise RuntimeError(err)
    return json.loads(text)
def child(w,d,mode,alg):
    verify()
    tree=c.make_case(w,d,mode)
    gc.collect()
    baseline=mem()
    value=fp.build(tree,alg)
    peak=mem()
    assert peak["peak"]<150*2**20
    print(json.dumps(dict(width=w,depth=d,mode=mode,alg=alg,base=baseline,end=peak,
           output_slots=sum(len(x) for x in value))))
def run():
    verify()
    t0=now()
    cpu=process_time()
    checks,details=c.golden()
    print("golden",checks,details,flush=True)
    result=dict(hash=sha256(LOCK.read_bytes()).hexdigest(),python=sys.version,
          affinity=P.cpu_affinity(),platform=platform.platform(),direct=checks,example=details,synthetic=[],real=[],fresh=[])
    for ix,tree in c.seen_depth():
        result["real"].append(dict(line=ix,**measure(tree,3)))
    print("seen",len(result["real"]),mem(),flush=True)
    for width,depth,mode in c.GRID:
        tree=c.make_case(width,depth,mode)
        row=measure(tree,3 if width>=512 or depth>=5 else 5)
        result["synthetic"].append(dict(width=width,depth=depth,mode=mode,**row))
        print(width,depth,mode,mem(),flush=True)
        del tree
        gc.collect()
        assert mem()["peak"]<150*2**20
    for w,d,mode in FRESH:
        for alg in ALGS:result["fresh"].append(fresh(w,d,mode,alg))
    result.update(duration_s=(now()-t0)/1e9,parent_cpu_s=process_time()-cpu,parent_mem=mem())
    OUT.write_text(json.dumps(result,indent=1),encoding="utf8")
    print(OUT,result["duration_s"],mem())

if __name__=="__main__":
    if sys.argv[1]=="freeze":
        with LOCK.open("x",encoding="utf8") as stream:json.dump(config(),stream,indent=2)
        print(sha256(LOCK.read_bytes()).hexdigest())
    elif sys.argv[1]=="child":child(int(sys.argv[2]),int(sys.argv[3]),sys.argv[4],sys.argv[5])
    else:run()
