"""Decision version of the certificate problem, exploratory after the main test."""
from __future__ import annotations
from pathlib import Path
from time import perf_counter_ns as now, process_time
from statistics import median
from collections import Counter,defaultdict
from hashlib import sha256
import json,sys,random,psutil
import retain_oracle as o
import retain_text as rt
import retain_gate as gate
import retain_gate_eval as ge
from retain_plan import BASE
LOCK=BASE/"retain_budget_lock.json"
OUT=BASE/"retain_budget_results.json"

def freeze():
    return dict(sha256={p.name:sha256(p.read_bytes()).hexdigest() for p in
       (ge.LOCK,BASE/"retain_gate_eval.py",BASE/"retain_gate.py",BASE/"retain_text.py",
       BASE/"retain_oracle.py",Path(__file__))},
       test="Exploratory replay, 120 pairs x 768 public strings x budgets 0..8. 2+4k transmitted bytes. No reading more text upon failure.",
       target="Produce one sound certificate inside the requested budget, or correctly reject infeasible. Exhaustive independent string match must confirm every call.",
       comparison="Actual path, structural bound and per-path witnesses, all-combination precomputed optimal code, budget-limited exhaustive witness search. Timings cover query-ready CPU on 32 schema-0 strings, 120 pair IDs, 5 interleaved rounds. Cost of precompute once per grammar shown separately.")

def under_budget(q,v,f,K,compiled):
    if f>K:return -1,"floor",0
    seen=0
    used=[]
    for x in q:
        y,dep=rt.evaluate(x,v)
        used.append((x,y,dep))
        seen |= dep
    if seen.bit_count()<=K:return seen,"fit",0
    required=0
    probes=0
    while seen:
        b=seen&-seen
        for x,y,dep in used:
            if not dep&b:continue
            probes+=1
            if rt.evaluate(x,v^b)[0]!=y:
                required|=b
                if required.bit_count()>K:return -1,"witness",probes
                break
        seen^=b
    # Required coordinates have singleton witnesses and must be kept.
    # Only remaining wrong-leaf constraints need to be examined.
    pending=set()
    for x,y,dep in used:
        if not dep&~required:continue
        for supp,val,z in compiled[x]:
            if z==y:continue
            d=(v^val)&supp
            if not d&required:pending.add(d)
    if not pending:return required,"residual",probes
    if required.bit_count()==K:return -1,"full",probes
    choices=rt.minimal(pending)
    def dfs(atoms,edges,k):
        if not edges:return atoms
        if k==0:return -1
        first=edges[0]
        while first:
            bit=first&-first
            cand=dfs(atoms|bit,[m for m in edges if not m&bit],k-1)
            if cand!=-1:return cand
            first^=bit
        return -1
    return dfs(required,choices,K-required.bit_count()),"search",probes

def run(code):
    worlds=list(o.universe(code))
    texts,ys=zip(*worlds)
    docs=[rt.parse(x) for x in texts]
    qlist=[(idx,q,f) for n,idx,q,f in ge.build(docs[0],code) if n=="pairs"]
    compiled={q:rt.leaves(q) for q in rt.all_questions(docs[0])}
    t0=now()
    table=[bytes(gate.cheapest(q,v,f,compiled)[0] for v in range(256)) for _,q,f in qlist]
    build_ns=now()-t0
    bitmaps=[]
    for vals in zip(*ys):
        classes=defaultdict(int)
        for i,x in enumerate(vals):classes[x]|=1<<i
        bitmaps.append([classes[x] for x in vals])
    slots=[p[0] for p in docs[0].positions]
    cols=[{sign:sum(1<<j for j,x in enumerate(texts) if x[i]==sign) for sign in "已未"} for i in slots]
    stats=defaultdict(Counter)
    example={}
    for w,doc in enumerate(docs):
        v=doc.observations
        fits=[(1<<256)-1]+[0]*255
        for mask in range(1,256):
            b=mask&-mask
            j=b.bit_length()-1
            fits[mask]=fits[mask^b]&cols[j][texts[w][slots[j]]]
        for ix,((a,b),q,f) in enumerate(qlist):
            bad=~(bitmaps[a][w]&bitmaps[b][w])
            best=next(m for m in rt.MASKS if not fits[m]&bad)
            pre=table[ix][v]
            assert not fits[pre]&bad and pre.bit_count()==best.bit_count()
            path=rt.path(q,v)
            assert not fits[path]&bad
            for K in range(9):
                got,method,probes=under_budget(q,v,f,K,compiled)
                feasible=best.bit_count()<=K
                assert (got!=-1)==feasible and (got==-1 or (got.bit_count()<=K and not fits[got]&bad))
                stat=stats[K]
                stat.update(dict(rows=1,feasible=int(feasible),path_fits=int(path.bit_count()<=K),
                    saved_by_search=int(feasible and path.bit_count()>K), probes=probes,
                    optimal_atoms=best.bit_count() if feasible else 0,returned_atoms=got.bit_count() if feasible else 0))
                stat[method]+=1
                if feasible and path.bit_count()>K and not example:
                    example.update(text=texts[w],ask=[o.questions(code)[a],o.questions(code)[b]],budget=K,
                        path=[s for i,s in enumerate(slots) if path&(1<<i)],
                        actual=[s for i,s in enumerate(slots) if got&(1<<i)],gold=[ys[w][a],ys[w][b]])
    obj=dict(stats=stats,build_ns=build_ns,table_raw_bytes=sum(map(len,table)),
              python_bytes=sys.getsizeof(table)+sum(sys.getsizeof(t) for t in table),example=example)
    if code==0:
        rng=random.Random(55173)
        values=[docs[(i*73+7)%256].observations for i in range(32)]
        routines={"budget":lambda i,q,f,v,K:under_budget(q,v,f,K,compiled)[0]>=0,
                  "always_min":lambda i,q,f,v,K:gate.cheapest(q,v,f,compiled)[0].bit_count()<=K,
                  "precomputed":lambda i,q,f,v,K:table[i][v].bit_count()<=K,
                  "path":lambda i,q,f,v,K:rt.path(q,v).bit_count()<=K}
        times={}
        for K in range(9):
            samples=defaultdict(list)
            for trial in range(5):
                modes=list(routines)
                rng.shuffle(modes)
                results={}
                for mode in modes:
                    worker=routines[mode]
                    t0=now()
                    ok=sum(worker(i,q,f,v,K) for i,(_,q,f) in enumerate(qlist) for v in values)
                    dt=now()-t0
                    results[mode]=ok
                    samples[mode].append(dt/1000/(len(qlist)*len(values)))
                assert results['path']<=results['budget']==results['always_min']==results['precomputed']
            times[K]={k:dict(us=median(v),samples=v) for k,v in samples.items()}
        obj["timings"]=times
    return obj

if __name__=="__main__":
    cfg=freeze()
    if sys.argv[1]=="freeze":
        with LOCK.open("x",encoding="utf8") as fp:json.dump(cfg,fp,indent=2)
        print(sha256(LOCK.read_bytes()).hexdigest())
        raise SystemExit
    assert json.loads(LOCK.read_text(encoding="utf8"))==cfg
    start=now()
    cpu=process_time()
    cases={}
    for code in range(3):
        cases[code]=run(code)
        print(code,cases[code]["stats"][4],flush=True)
    result={"schemas":cases,"duration_s":(now()-start)/1e9,"process_cpu_s":process_time()-cpu,
              "peak_wset_mib":getattr(psutil.Process().memory_info(),"peak_wset",0)/2**20,
              "lock":sha256(LOCK.read_bytes()).hexdigest()}
    OUT.write_text(json.dumps(result,ensure_ascii=False,indent=1),encoding="utf8")
    print(OUT,result["duration_s"],result["peak_wset_mib"])
