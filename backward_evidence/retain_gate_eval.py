"""Independent all-world check of an adaptive structural lower bound."""
from __future__ import annotations
from itertools import combinations
from collections import Counter,defaultdict
from pathlib import Path
from time import perf_counter_ns as now,process_time
from statistics import median
from hashlib import sha256
import json,sys,psutil,random,platform
import retain_oracle as o
import retain_text as rt
import retain_gate as gate
from retain_plan import BASE,FROZEN,plan
from retain_experiment import workload
LOCK=BASE/"retain_gate_lock.json"
RESULT=BASE/"retain_gate_results.json"

def config():
    return {"stage":"post-primary exploration; all primary numbers already available",
        "sha256":{p.name:sha256(p.read_bytes()).hexdigest() for p in
                (FROZEN,BASE/"retain_experiment.py",BASE/"retain_gate.py",Path(__file__))},
        "core":"Three supported grammars x 256 worlds. Require 0 false certifications or non-minimal cardinalities against exhaustive compatible worlds. No coverage claim for unseen grammar.",
        "replay":"All 16 singles, 4 repeated and 4 mixed workloads from initial experiment",
        "new":"All 120 unordered pairs of distinct question IDs in each of the 768 sources. Combinations held aside in initial design; no new vocabulary.",
        "objective":"Exact minimum #exposed native sign tokens including positions. Prefer actual path at equal size. Compare compile-time floor, local witnesses and fallback, tally inspections separately.",
        "timings":"5 interleaved warm rounds per replay batch using schema 0, same 32 dispersed texts and query compilation for each compared method. Also all pairs as one pooled timing. Parsing excluded."}

def all_batches():
    for i in range(16):yield f"q{i:02}",(i,)
    yield from workload()
    for pair in combinations(range(16),2):yield "pairs",pair

def build(doc,schema):
    local=tuple(doc.queries[q] for q in o.questions(schema))
    return [(name,idx,q,gate.prepare(q)) for name,idx in all_batches()
             for q in [rt.union_queries(tuple(local[j] for j in idx))]]

# Oracle tables here are entirely defined by independent rendered strings.
def audit(schema):
    texts,charts=zip(*o.universe(schema))
    docs=[rt.parse(t) for t in texts]
    labels=[]
    for col in zip(*charts):
        classes=defaultdict(int)
        for k,val in enumerate(col):classes[val]|=1<<k
        labels.append(tuple(classes[x] for x in col))
    slots=tuple(p[0] for p in docs[0].positions)
    pos_match=[]
    for j in slots:
        pos_match.append({c:sum(1<<i for i,t in enumerate(texts) if t[j]==c) for c in "已未"})
    sort_masks=sorted(range(256),key=int.bit_count)
    before=now()
    batches=build(docs[0],schema)
    compile_ns=now()-before
    compiled={q:rt.leaves(q) for q in rt.all_questions(docs[0])}
    by=defaultdict(Counter)
    for i,doc in enumerate(docs):
        v=doc.observations
        fits=[(1<<256)-1]+[0]*255
        for mask in range(1,256):
            b=mask&-mask
            loc=b.bit_length()-1
            fits[mask]=fits[mask^b]&pos_match[loc][texts[i][slots[loc]]]
        for name,ids,q,floor in batches:
            good=(1<<256)-1
            for j in ids:good&=labels[j][i]
            wrong=~good
            optimum=next(mask for mask in sort_masks if not fits[mask]&wrong)
            choice,how,checks,cubes=gate.cheapest(q,v,floor,compiled)
            if fits[choice]&wrong or choice.bit_count()!=optimum.bit_count() or optimum.bit_count()<floor:
                raise AssertionError((schema,i,ids,q,floor,choice,optimum))
            path=rt.path(q,v)
            stat=by[name]
            stat.update(dict(rows=1,atoms=choice.bit_count(),path_atoms=path.bit_count(),lower=floor,
                extra_path=int(path.bit_count()>choice.bit_count()),singleton_probes=checks,
                inspected_cubes=cubes,full_symbolic_cubes=sum(len(compiled[x]) for x in q),
                ambiguous_source=int(bool(fits[choice]&~labels[1][i])),
                ambiguous_trace=int(bool(fits[choice]&~labels[15][i]))))
            stat[how]+=1
    return {"by":by,"compile_all_batches_ns":compile_ns}

def timings():
    rng=random.Random(713188)
    worlds=list(o.universe(0))
    docs=[rt.parse(worlds[(73*i+7)%256][0]) for i in range(32)]
    compiled={x:rt.leaves(x) for x in rt.all_questions(docs[0])}
    table=rt.index(rt.all_questions(docs[0]))
    sets=defaultdict(list)
    for name,idx,q,floor in build(docs[0],0):
        if name.startswith("q"):continue
        sets[name].append((q,floor))
    values=tuple(d.observations for d in docs)
    routines={"path":lambda q,v,f:rt.path(q,v),"symbolic":lambda q,v,f:rt.symbolic(q,v,compiled)[0][0],
              "gate":lambda q,v,f:gate.cheapest(q,v,f,compiled)[0],
              "bitset":lambda q,v,f:rt.packed(q,v,table)[0]}
    result={}
    for name,batches in sets.items():
        samples=defaultdict(list)
        for trial in range(5):
            order=list(routines)
            rng.shuffle(order)
            totals={}
            for mode in order:
                run=routines[mode]
                start=now()
                totals[mode]=sum(run(q,v,f).bit_count() for q,f in batches for v in values)
                dt=(now()-start)/1000/(len(values)*len(batches))
                samples[mode].append(dt)
            assert totals["gate"]==totals["symbolic"]==totals["bitset"]<=totals["path"]
        result[name]={k:dict(us_median=median(s),samples=s) for k,s in samples.items()}
    return result

if __name__=="__main__":
    settings=config()
    if sys.argv[1]=="freeze":
        with LOCK.open('x',encoding='utf8') as f:json.dump(settings,f,indent=2)
        print(sha256(LOCK.read_bytes()).hexdigest())
        raise SystemExit
    start=now()
    locked=json.loads(FROZEN.read_text(encoding="utf8"))
    del locked["utc"]
    assert plan()==locked and json.loads(LOCK.read_text(encoding="utf8"))==settings
    before=process_time()
    rows={}
    for i in range(3):
        rows[i]=audit(i)
        print(i,rows[i]["by"]["pairs"],flush=True)
    perf=timings()
    obj=dict(schemas=rows,timings=perf,process_cpu_s=process_time()-before,
             duration_s=(now()-start)/1e9,platform=platform.platform(),python=sys.version,
             peak_wset_mib=getattr(psutil.Process().memory_info(),"peak_wset",0)/2**20,
             lock=sha256(LOCK.read_bytes()).hexdigest())
    RESULT.write_text(json.dumps(obj,ensure_ascii=False,indent=1),encoding="utf8")
    print(RESULT,obj['duration_s'],obj['peak_wset_mib'],flush=True)
