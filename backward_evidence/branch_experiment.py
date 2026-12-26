"""Run controlled logical branch replays using only a lightweight CPU.

python -B -u resource_run.py resource_branch.json branch_experiment.py
"""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict
import gc
import hashlib
import json
from pathlib import Path
import platform
import random
import statistics
import time
import tracemalloc

import psutil
import branch_logic as bl

OUT=Path(__file__).resolve().parent
def sha(data):return hashlib.sha256(data).hexdigest()
def dump(path,x):path.write_text(json.dumps(x,indent=1,ensure_ascii=False)+"\n",encoding="utf8")


def symbolic_scope():
    """Compile generator-provided slots. Text is used only for equivalence classes."""
    import scope
    rows=scope.generate()
    prefixes=defaultdict(list)
    suffixes=defaultdict(Counter)
    literal=defaultdict(Counter)
    for row in rows:
        idx=row.positions[1]+1
        prefixes[row.split,row.group,row.text[:idx]].append(row)
        suffixes[row.split,row.group,row.text[idx:]][row.y]+=1
        literal[row.text[idx:]][row.y]+=1
    assert all(t[1]==t[0] for t in literal.values())
    assert all(t[0]==t[1]==2 for t in suffixes.values())
    assert all(Counter(r.y for r in group)==Counter({0:2,1:2}) for group in prefixes.values())
    totals=Counter()
    for members in prefixes.values():
        # First source is defined by occurrence order. All four children share
        # these two vote events; each child supplies its own selector event.
        vote=members[0].axes[0]
        root=tuple((i,(v,i+1)) for i,v in enumerate((vote,1-vote,None,0,0)))
        edits=[]
        for j,r in enumerate(members):
            assert r.axes[0]==vote and r.keys[:2]==members[0].keys[:2]
            adopted=r.keys[2 if r.axes[1] else 3]
            route=r.keys[:2].index(adopted)
            edits.append((j,2,(route,6+j),(0,)))
        p=bl.Program("scope",1,4,1,root,tuple(edits))
        model=bl.ProofMemo(p)
        for event,r in zip(edits,members):
            result,=model.step(*event)
            expected=(r.y,6+event[0],r.keys[:2].index(r.source)+1,4,5)
            totals["rows"]+=1
            totals["value_correct"]+=result[0]==r.y
            totals["chain_correct"]+=result[1:]==expected[1:]
            assert result==expected
    sample=[r for r in rows if r.split=="train" and r.group==0 and r.axes in ((0,0,0,0),(1,0,0,0))]
    return dict(rows=len(rows),data_hash=scope.digest(rows),siblings_per_prefix=4,prefix_groups=len(prefixes),
        suffix_groups_within_world=len(suffixes),distinct_suffixes=len(literal),unique_prefixes=len({r[2] for r in prefixes}),
        raw_suffix_only_best_correct=sum(max(c.values()) for c in literal.values()),
        grouped_prefix_only_best_correct=sum(max(Counter(r.y for r in group).values()) for group in prefixes.values()),
        symbolic_compilation=dict(totals),examples=[dict(text=r.text,answer=r.y,source=r.source) for r in sample])


def micro():
    """Minimal pairs under one common prefix. IDs 1..5 are shared by 8 branches."""
    prefix=tuple((j,(v,j+1)) for j,v in enumerate((1,0,0,0,0)))
    edits=((2,0),(2,1),(3,1),(4,1),(0,None),(1,None),(0,1),(2,None))
    p=bl.Program("micro",1,len(edits),1,prefix,
        tuple((b,key,(v,b+6),(0,)) for b,(key,v) in enumerate(edits)))
    expected=bl.oracle(p)
    assert [a[0][0] for a in expected]==[1,0,0,0,None,1,1,None]
    for engine in bl.ENGINES.values():
        m=engine(p)
        assert [m.step(*e) for e in p.actions]==expected
    result=[dict(branch=b,field=s,replacement=v,evidence=expected[b][0][1:],answer=expected[b][0][0])
            for b,(s,v) in enumerate(edits)]
    # False stability: same polarity and same selector, but a new evidence ID.
    # Follow a changed unselected source later, then retract the current source.
    line=((0,1),(1,1),(2,1),(1,None),(1,0),(2,0),(4,None),(4,0),(3,1))
    q=bl.Program("micro_sequence",1,1,len(line),prefix,
               tuple((0,key,(v,i+6),(0,)) for i,(key,v) in enumerate(line)))
    ref=bl.oracle(q)
    assert [r[0][0] for r in ref]==[1,1,1,None,0,1,None,1,0]
    for engine in bl.ENGINES.values():
        m=engine(q)
        assert [m.step(*e) for e in q.actions]==ref
    return dict(prefix=p.prefix,children=result,sequence=line,sequence_gold=[r[0] for r in ref])


def fuzz():
    counts=Counter()
    for seed in range(16):
        p=bl.program("fuzz",8+seed%5,1+seed%8,64,seed)
        gold=bl.oracle(p)
        for name,engine in bl.ENGINES.items():
            m=engine(p)
            assert [m.step(*e) for e in p.actions]==gold,name
        counts['cases']+=1
        counts['edits']+=len(p.actions)
        counts['queries']+=sum(map(len,gold))
    return dict(**counts,methods=list(bl.ENGINES),joint_errors=0)


def count(m):
    c=dict(m.counts)
    c["node_evaluations"]=sum(c.get(k,0) for k in ("routes","locals","outputs"))
    c.update(m.slots())
    return c


def execute(p,constructor):
    start=time.perf_counter_ns()
    m=constructor(p)
    mid=time.perf_counter_ns()
    answers=[]
    for e in p.actions:
        answers.append(m.step(*e))
    end=time.perf_counter_ns()
    return m,answers,(end-start)/1e6,(mid-start)/1e6,(end-mid)/1e6


def memory(p,constructor):
    """Additional Python allocations, excluding immutable input and result history."""
    gc.collect()
    tracemalloc.start()
    m=constructor(p)
    start,_=tracemalloc.get_traced_memory()
    for e in p.actions:
        m.step(*e)
    current,peak=tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return dict(fork_bytes=start,retained_bytes=current,peak_bytes=peak)


def measure(p,reps,include_replay=True):
    gold=bl.oracle(p)
    _unsafe=bl.unsafe(p,gold)
    rng=random.Random(9820)
    methods=[name for name in bl.ENGINES if include_replay or name!="replay"]
    rows={}
    for name in methods:
        m,ans,*_=execute(p,bl.ENGINES[name])
        assert gold==ans,(p.key(),name)
        rows[name]=dict(counts=count(m),quality=bl.errors(p,ans,gold),ms=[])
        del m,ans
    for iteration in range(reps):
        rng.shuffle(methods)
        for name in methods:
            m,ans,total,init,tail=execute(p,bl.ENGINES[name])
            assert gold==ans and rows[name]["counts"]==count(m)
            rows[name]["ms"].append((round(total,6),round(init,6),round(tail,6)))
            del m,ans
    for name,stats in rows.items():
        stats["median_ms"]={label:round(statistics.median(v[j] for v in stats["ms"]),6)
                           for j,label in enumerate(("total","initialization","steps"))}
        # Tracing every replay allocation dominates runtime and obscures its
        # actual cost. Report exact slot counts for replay, heap for the rest.
        if name!="replay":
            stats["heap"]=memory(p,bl.ENGINES[name])
    base=rows["copy_memo"]["counts"]
    shared=rows["shared_memo"]["counts"]
    for field in ["event_reads","field_reads","node_evaluations","routes","locals","outputs"]:
        assert base.get(field,0)==shared.get(field,0),field
    assert rows["proof_memo"]["counts"]["node_evaluations"]<=shared["node_evaluations"]
    if p.kind=="fan_all":
        assert rows["proof_memo"]["counts"]["outputs"]==p.n*p.k*p.rounds
    meta=dict(name=p.key(),kind=p.kind,branches=p.k,issues=p.n,rounds=p.rounds,
              prefix_events=len(p.prefix),edits=len(p.actions),queries=sum(map(len,gold)),
              digest=p.digest(),unsafe=_unsafe,methods=rows)
    print(p.key(),{k:(row["counts"]["node_evaluations"],round(row["median_ms"]["total"],3))
                   for k,row in rows.items()},flush=True)
    return meta


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--smoke",action="store_true")
    cli.add_argument("--reps",type=int,default=7)
    cli.add_argument("--out",type=Path,default=OUT/"branch_results.json")
    args=cli.parse_args()
    start=time.perf_counter()
    process=psutil.Process()
    plan=[]
    if args.smoke:
        plan=[(mode,16,4,16,True) for mode in ("mixed","churn","fan_all","fan_one","cold","hot")]
        assert args.out.name!="branch_results.json"
    else:
        for k in (1,4,8,16):
            plan.append(("mixed",2048,k,96,True))
            plan.append(("fan_one",256,k,16,True))
            plan.append(("fan_all",256,k,16,True))
        plan.extend((kind,2048,8,96,True) for kind in ("hot","cold"))
        plan.append(("churn",64,8,257,True))
        plan.append(("mixed",32768,16,32,False))
        plan.append(("mixed",64,16,96,True))
    info=dict(script_hashes={f.name:sha(f.read_bytes()) for f in [Path(__file__),Path(bl.__file__)]},
        python=platform.python_version(),plan=plan,reps=args.reps,warmups=1,
        timing="single CPU process, deterministic round-robin interleaved branch replay, no tokenization or model. milliseconds: total, initialization, steps. Includes counters and returned tuples. Excludes workload construction, comparison and allocation tracing.",
        memory="tracemalloc, fresh run, new Python allocations only. Input events, pre-existing symbols and output history excluded. Source slots count references, not bytes.",
        contract="structured events, exact trivalent value plus ordered selector, active vote (0 if no selector), local inversion and global assumption record IDs",
        control="sibling_ids is number of outputs containing any other branch's record. wrong_chain counts stale or otherwise different evidence, even with correct answers.",
        micro=micro(),scope=symbolic_scope(),randomized=fuzz(),runs=[])
    print("verified",info["scope"],info["randomized"],flush=True)
    for kind,n,k,r,include in plan:
        info["runs"].append(measure(bl.program(kind,n,k,r),args.reps,include))
        peak=getattr(process.memory_info(),"peak_wset",0)
        assert peak<250*1048576
    info["peak_process_working_set_mib"]=getattr(process.memory_info(),"peak_wset",0)/1048576
    info["elapsed_s"]=time.perf_counter()-start
    dump(args.out,info)
    print("complete",args.out,info["elapsed_s"],info["peak_process_working_set_mib"],flush=True)


if __name__=="__main__":
    main()
