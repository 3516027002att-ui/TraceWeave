"""After primary results: dense atom numbering, fan-out, and stronger replay.

No preallocated dead atom slots. A separate original tl.events baseline runs
straight through root-to-version source sequences, retaining local output only.
"""
from collections import Counter,defaultdict
from statistics import median
from pathlib import Path
from hashlib import sha256
from time import perf_counter_ns as ns,process_time
import sys,gc,json,random,psutil,subprocess
import forkproof_cases as c
import forkproof_logic as fp
import forkproof_main as main
import temporal_logic as tl

LOCK=main.BASE/"forkproof_extra_lock.json"
OUT=main.BASE/"forkproof_extra_results.json"
GRID=[("compact",k,5) for k in (512,2048,8192)]+[("fan",k,d) for k in (16,128,512) for d in (1,3,5)]
EXTRA=[("compact",8192,5),("fan",512,5)]
R=random.Random(786201)
def compact(width,d):
    tree=c.make_case(width,d,"sparse")
    keys={}
    def key(a):
        if a not in keys:keys[a]=len(keys)
        return keys[a]
    chunks=[]
    for node in tree.nodes:
        groups=[tuple((tuple(key(a) for a in b),key(h)) for _,b,h in z) for z in node.groups]
        chunks.append((node.parent,groups))
    nxt=fp.make(chunks,tuple(keys))
    assert nxt.m==width+d*2
    return nxt

def fan(width,d):
    # Preload all branch-independent propagation rules. Every layer has two
    # possible gate facts, each added only by one child. Each gate enables an
    # entire set of independent grounded heads, plus the common branch goal.
    base=[]
    target=2*d+d*width
    for level in range(d):
        for f in (0,1):
            gate=2*level+f
            edges=[((gate,),2*d+level*width+j) for j in range(width)]
            edges.append(((gate,),target))
            base.append(tuple(edges))
    chunks=[(-1,base)]
    parents=[0]
    for level in range(d):
        nxt=[]
        for parent in parents:
            for b in (0,1):
                nxt.append(len(chunks))
                chunks.append((parent,((((),2*level+b),),)))
        parents=nxt
    return fp.make(chunks,tuple(range(target+1)))

def factory(kind,w,d):
    return compact(w,d) if kind=="compact" else fan(w,d)

def config():
    return {"hashes":{p.name:sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),main.LOCK,main.OUT)},
      "design":"post-primary exploration. Only used atoms in compact graphs. Fan-out with a single gate fact triggering a whole layer through root rules. Compare full leaf-only replay that reconstructs interior outputs, and matching shared copy/rollback.",
      "grid":[list(x) for x in GRID],"fresh":[list(x) for x in EXTRA],"seed":786201,
      "baseline":"Recompute only root-to-leaf paths; preserve event blocks for each node on first visit. Every interior version remains queryable. Same sparse algebra, same graph, same output. Structural equality and traversal reversal checked.",
      "timing":"7 randomized interleaved rounds, 5 for largest width, collect Python GC before each cell and disable automatic collection in the timed loop to separate algorithm costs; include index allocation and release. Additional per-process peak at two extremes, no concurrent execution."}

def leaf_replay(tree,stats=None):
    result=[None]*len(tree.nodes)
    for leaf,children in enumerate(tree.children):
        if children:continue
        current=fp.State(tree)
        for j in tree.paths[leaf]:
            need=result[j] is None
            d=fp.apply_chunk(current,tree.nodes[j],stats,None,need)
            if need:result[j]=d
    return result

def invoke(tree,alg,stats=None):
    if alg=="leaf":return leaf_replay(tree,stats)
    return fp.build(tree,alg,stats)
def measure(tree,r):
    algs=["copy","rollback","leaf"]
    reference=fp.build(tree,"copy")
    assert fp.build(tree,"rollback",reverse=True)==reference
    work={}
    for alg in algs:
        stats=Counter()
        assert invoke(tree,alg,stats)==reference
        work[alg]=stats
    count=Counter(events=sum(len(log) for z in reference for log in z.values()))
    del reference
    samples=defaultdict(list)
    for _ in range(r):
        R.shuffle(algs)
        for alg in algs:
            gc.collect()
            gc.disable()
            try:
                t=ns()
                z=invoke(tree,alg)
                del z
                dt=ns()-t
            finally:gc.enable()
            samples[alg].append(dt/1000)
    return dict(m=tree.m,stats=work,versions=len(tree.nodes),output=count,samples=samples)

def child(kind,w,d,alg):
    tree=factory(kind,w,d)
    gc.collect()
    base=main.mem()
    z=invoke(tree,alg)
    end=main.mem()
    assert end["peak"]<150*2**20
    print(json.dumps(dict(base=base,end=end,kind=kind,w=w,d=d,alg=alg)))
def fresh(kind,w,d,alg):
    if psutil.virtual_memory().available<640*2**20:raise MemoryError("low RAM")
    p=subprocess.run([sys.executable,"-B",__file__,"child",kind,str(w),str(d),alg],capture_output=True,
                     text=True,check=True,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    return json.loads(p.stdout)
def run():
    main.verify()
    assert config()==json.loads(LOCK.read_text(encoding="utf8"))
    t=ns()
    cpu=process_time()
    out=dict(hash=sha256(LOCK.read_bytes()).hexdigest(),data=[],real=[],fresh=[])
    for kind,w,d in GRID:
        tree=factory(kind,w,d)
        row=measure(tree,5 if w>=512 else 7)
        if kind=="fan":
            assert row["stats"]["copy"]["attempt"]==(2*d+2**(d+1)-2)*(w+1)+(2**(d+1)-2)
        out["data"].append(dict(kind=kind,w=w,d=d,**row))
        print(kind,w,d,row["m"],{a:round(median(v),2) for a,v in row["samples"].items()},flush=True)
        del tree
        assert main.mem()["peak"]<150*2**20
    for ix,tree in c.seen_depth():
        out["real"].append(dict(line=ix,**measure(tree,5)))
    for kind,w,d in EXTRA:
        for alg in ("leaf","copy","rollback"):out["fresh"].append(fresh(kind,w,d,alg))
    out.update(duration_s=(ns()-t)/1e9,cpu_s=process_time()-cpu,mem=main.mem())
    OUT.write_text(json.dumps(out,indent=1),encoding="utf8")
    print(OUT,out["duration_s"],out["mem"])
if __name__=="__main__":
    if sys.argv[1]=="freeze":
        with LOCK.open("x",encoding="utf8") as stream:json.dump(config(),stream,indent=2)
        print(sha256(LOCK.read_bytes()).hexdigest())
    elif sys.argv[1]=="child":child(sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),sys.argv[5])
    else:run()
