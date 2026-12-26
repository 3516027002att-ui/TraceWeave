"""Matched native-ID patches under logical forks. No processing of private chats."""
from __future__ import annotations
from collections import Counter
import json, itertools, time, statistics as st, random, platform, hashlib, sys
from pathlib import Path
import psutil
from seam_core import *
from evidence_units import load, nr, BASE, fingerprints
from stream_workload import make_inputs, DEFAULT_DOCS

def run(tk,ctrl,root,branches,block,method,counts=None,verify=None,observe=False):
    mode=method.split('_')[0]
    costs=[]
    def submit(live,x):
        if not observe: return live.append(x)
        start=time.perf_counter_ns()
        p=live.append(x)
        costs.append(time.perf_counter_ns()-start)
        return p
    independent=method.endswith('_private')
    if not independent:
        shared=Stream(tk,ctrl,mode,counts=counts)
        shared.append(root)
        snapshot=shared.snapshot()
    else:
        snapshot=Root()
    states=[Stream(tk,ctrl,mode,root=snapshot,counts=counts) for _ in branches]
    if independent:
        for st0 in states: st0.append(root)
    if verify is not None:
        goldroot=tuple(encode(tk,root))
        assert all(s.materialize()==goldroot for s in states)
        saved=[list(goldroot) for b in branches]
    outputs=0
    for i in range(0,len(branches[0]),block):
        for b,tail in enumerate(branches):
            live=states[b]
            pop,push=submit(live,tail[i:i+block])
            outputs+=len(push)
            if verify is not None:
                if pop: del saved[b][-pop:]
                saved[b].extend(push)
                assert saved[b]==verify[b,i]
                assert live.materialize()==tuple(saved[b])
    if counts is not None:
        counts['branch_updates']=len(branches)*((len(branches[0])+block-1)//block)
        counts['emitted_suffix_ids']=outputs
        counts['final_branch_ids']=sum(s.size() for s in states)
        counts['resident_id_slots']=len(snapshot.tokens)+sum(len(s.tail) for s in states)
        counts['root_slots']=len(snapshot.tokens)
        counts['reopened_root_ids_final']=sum(len(s.root.tokens)-s.limit for s in states)
    return (outputs,tuple((s.size(),s.item(s.size()-1)) for s in states)),costs

def make_jobs(laws,docs):
    for name,base in [('laws',laws),('markdown',docs)]:
        stream=''.join(base)
        start=len(stream)//7
        p=2048
        n=384
        root=stream[start:start+p]
        tails=[stream[start+p+i*1701:start+p+i*1701+n] for i in range(16)]
        assert all(len(t)==n for t in tails)
        for k in (1,4,8,16):
            for block in ((1,8,32,128) if k==8 else (8,)):
                yield (f'{name}_k{k}_b{block}',root,tails[:k],block,True)
    lengthy=''.join(c for c in ''.join(laws[:300]) if '\u4e00'<=c<='\u9fff')
    for label,txt in [('han',lengthy),('same_letter','a'*12000),('spaces',' '*12000),
                      ('symbols','+-*/()'*2000),('fallback','e\u0301'+'abc'*4000)]:
        for p in ([512,2048,8192] if label=='han' else [2048]):
            yield (f'{label}_{p}',txt[:p],[txt[p:p+384]],8,True)

def bench(tk,ctrl,job,reps):
    name,root,tails,block,full=job
    methods=['all','floor','join','join_private']
    if name.startswith(('same_letter','spaces','symbols','fallback')): methods=methods[:3]
    verify={(b,i):encode(tk,root+tail[:i+block]) for b,tail in enumerate(tails) for i in range(0,len(tail),block)}
    checks=len(verify)
    sig=hashlib.sha256(''.join([root,*tails]).encode()).hexdigest()
    result={}; seed=random.Random(9221)
    ref=None
    for method in methods:
        c=Counter()
        v,_=run(tk,ctrl,root,tails,block,method,c,verify)
        if ref is None: ref=v
        assert ref==v
        result[method]=dict(counts=dict(c),wall=[],cpu=[])
    del verify
    for iteration in range(reps):
        seed.shuffle(methods)
        for method in methods:
            t0=time.process_time_ns()
            t1=time.perf_counter_ns()
            value,_=run(tk,ctrl,root,tails,block,method)
            ms=(time.perf_counter_ns()-t1)/1e6
            cpu=(time.process_time_ns()-t0)/1e6
            assert value==ref
            result[method]['wall'].append(ms)
            result[method]['cpu'].append(cpu)
    for method in methods:
        obj=result[method]
        obj['median_ms']=st.median(obj['wall'])
        obj['median_cpu_ms']=st.median(obj['cpu'])
        _,obs=run(tk,ctrl,root,tails,block,method,observe=True)
        obs.sort()
        obj['sampled_updates_us']=dict(p50=st.median(obs)/1000,p95=obs[int((len(obs)-1)*.95)]/1000,
            p99=obs[int((len(obs)-1)*.99)]/1000,worst=max(obs)/1000)
    print(name,checks,[(m,o['counts']['encoded_ids'],round(o['median_ms'],3)) for m,o in result.items()],flush=True)
    return dict(input_sha=sig,root_chars=len(root),tail_chars=len(tails[0]),forks=len(tails),
                append_chars=block,checked_prefixes=checks,methods=result)
def main():
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--reps',type=int,default=5)
    args=p.parse_args()
    begin=time.perf_counter()
    tk=tokenizer()
    ctrl=controls(tk)
    laws=[s for _,_,d,_ in load() for s in d.values()]
    docs,files=make_inputs(DEFAULT_DOCS)
    tests={}
    for job in make_jobs(laws,docs):
        tests[job[0]]=bench(tk,ctrl,job,args.reps)
    nr.dump(BASE/'seam_bench.json',dict(plan='Token patches including exact native ID and code point span per update. All methods pay reading and initializing common text once except join_private which initializes it independently for every branch. Inputs are resident. All materialized branch prefixes compared to independent native full tokenization in a separate pass. No neural inference. Timed pass returns only replacement tail, not full prefix. Timings include empty stream creation and root snapshot. Pxx exclude initial root. Single-process round robin, no speed claim about concurrency. Process CPU coarse on Windows.',
        data='Fixed character excerpts and disjoint private continuations of Chinese laws or Markdown. Identical lengths, not a sample of natural agent arrival patterns. han removes non-CJK. Letters, spaces and symbols are stressors. fallback includes a decomposed mark.',
        methods='all fully reencodes current text. floor reopens the last unresolved pretoken region. join repairs inside a long letter run with checked boundary. join_private has independent per-branch root.',
        counts='encoded_* include all inputs to the native call including retry and root. full_output_ids includes root returns. emitted_suffix_ids excludes root and counts only IDs in the patch. resident_id_slots is final logical payload, excludes Python objects, characters and observable outputs. Payload counts are not BPE merge operations.',
        code=fingerprints('seam_core.py','seam_bench.py','stream_workload.py','natural_ref_sources.json'),
        tokenizer_sha=SHA,python=platform.python_version(),repeats=args.reps,markdown=files,tests=tests,
        elapsed_s=time.perf_counter()-begin,peak_mib=getattr(psutil.Process().memory_info(),'peak_wset',0)/2**20))
if __name__=='__main__':main()
