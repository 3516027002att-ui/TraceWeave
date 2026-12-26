"""One-worker real-document test with independent replay and matching optimization."""
import robust_cases as c
import robust_logic as r
import flipworld_audit as a
from pathlib import Path
from collections import Counter,defaultdict
from statistics import median
from random import Random
from time import perf_counter_ns as now, process_time
import json,sys,psutil,gc
BASE=a.BASE
LOCK=BASE/'robust_lock.json'
OUT=BASE/'robust_results.json'
TRACE=BASE/'robust_trace.jsonl'
SEED=186321
ARMS=('direct','cegis','interval','cube','low','separate','shared_union')
def config():
    a.check_lock()
    return dict(inputs=dict(audit=a.digest(a.LOCK),coordinates=a.digest(a.INDEX)),seed=SEED,
      code={n:a.digest(BASE/n) for n in ['robust_cases.py','robust_logic.py','robust_main.py','flipworld_lookup.py']},
      dataset='Previously seen OWA-depth-5 only. 421 theories with at least one actual native ID 524 deletion. Prior audited rows supply edit locations only. No labels, proof metadata, or prior world responses for online solve. First 1/4/8/all distinct goals in original order after coalescing dual signed queries.',
      pilot='Exploratory. Paired toy tests, spot check direct and cube, all eligible real interval vs direct pilot before freeze. No claim of unseen generalization.',
      methods=list(ARMS),criteria='Exact retention minimizing retained not IDs under any partial deletion at listed locations. Ties use smallest numeric retention mask. Compare all selected masks to independently re-grounded truth and subset closure. Union of independent per-target optima safe but need not be jointly minimum. Low-order approximate solver certified only after replay. Timings exclude common parsing and grounding and independent validation, include all Boolean propagation, decision diagram building, optimization, diagnostic counters. Three random interleaved runs per case, sum of per-doc medians, no warm solver caches, no GPU.',
      safeguards='Abort instead of producing a claimed answer at 60k nodes, 180k cached Boolean apply entries, 22k states per cover, 90k cumulatively, max n=20 full bitset. Main process one core, memory guard 185 MiB.')
def solve(p,g,method):
    if method=='cube':return r.cubeopt(p,g)
    if method=='interval':return r.interval(p,g)
    if method=='low':return r.approx(p,g)
    if method=='separate':return r.independent(p,g)
    return r.bdd(p,g,'union' if method=='shared_union' else method)
def bench(p,goals,rng,methods=ARMS,reps=3):
    output={}
    samples=defaultdict(list)
    order=list(methods)
    for _ in range(reps):
        rng.shuffle(order)
        for name in order:
            t=now()
            result=solve(p,goals,name)
            samples[name].append(now()-t)
            if name in output:assert output[name]==result
            else:output[name]=result
    return {k:(median(samples[k]),*output[k]) for k in methods}
def verify():
    assert json.loads(LOCK.read_text(encoding='utf8'))==config()
def guard():
    x=a.mem()
    if x['rss']>185*2**20 or x['available']<350*2**20:raise MemoryError(x)
    return x
def run():
    verify()
    rng=Random(SEED)
    cpu=process_time()
    start=now()
    stats=Counter()
    out=defaultdict(lambda:defaultdict(Counter))
    boundary=defaultdict(Counter)
    samples=[]
    with TRACE.open('w',encoding='utf8',newline='\n') as trace:
        for j,(doc,p,g,cs,cls,q) in enumerate(c.real()):
            if j%150==0:
                sample=guard()
                samples.append([j,sample])
                print(j,round((now()-start)/1e9,2),sample)
            if not p.n:continue
            stats.update(docs=1,queries=len(q),distinct=len(g),edits=p.n,worlds=1<<p.n,checks=len(g)*(1<<p.n))
            t=now()
            gold=c.check_all(p,g,cs,cls,q)
            stats['validation_replay_ns']+=now()-t
            t=now()
            b,root,items,steps=r.diagram(p,g)
            for x,y in zip(items,gold):
                assert all(b.value(x,i)==((y>>i)&1) for i in range(1<<p.n))
            stats['validation_bdd_ns']+=now()-t
            docrow=dict(id=doc,n=p.n,ids=[x.pos for x in cs],questions=len(q),distinct=len(g),rows={})
            for width,goals in [('1',g[:1]),('4',g[:4]),('8',g[:8]),('all',g)]:
                t=now()
                wrong=0
                for x in gold[:len(goals)]:wrong|=x
                optimum,flags=c.optimum(p.n,wrong)
                assert r.cube(p,goals)[0]==wrong
                stats['validation_opt_ns']+=now()-t
                results=bench(p,goals,rng)
                for method,(dt,keep,work) in results.items():
                    failed=flags[((1<<p.n)-1)^keep]
                    if method!='low':assert not failed
                    if method in ('direct','interval','cube','cegis'):assert optimum==keep
                    if method=='low':assert keep.bit_count()<=optimum.bit_count()
                    if method=='separate':assert keep==results['shared_union'][1]
                    dest=out[width][method]
                    dest.update(work)
                    dest.update(docs=1,queries=len(goals),ns=dt,kept=keep.bit_count(),failed=failed,
                        over=int(keep.bit_count()>optimum.bit_count()),wins_cube=int(dt<results['cube'][0]))
                    if width=='all':boundary[p.n].update({method:dt})
                if width=='all':boundary[p.n].update(docs=1)
                docrow['rows'][width]=dict(optimum=optimum,measured=results)
            trace.write(json.dumps(docrow,separators=(',',':'))+'\n')
    assert stats['docs']==421 and stats['edits']==1550 and out['all']['direct']['kept']==590
    report=dict(lock=a.digest(LOCK),trace=a.digest(TRACE),stats=stats,summary=out,by_n=boundary,
          elapsed=(now()-start)/1e9,cpu=process_time()-cpu,end=guard(),samples=samples)
    a.write(OUT,report)
    print(stats,out['all'])
if __name__=='__main__':
    if sys.argv[1]=='freeze':a.write(LOCK,config())
    elif sys.argv[1]=='run':run()
    else:raise ValueError()
