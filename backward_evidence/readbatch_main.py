"""Independent post hoc MultiRC measurement. Keep every timed round."""
import readbatch_send as s
import multiread_audit as old
import os,time,datetime,random,json,sys,psutil,hashlib
from pathlib import Path
from collections import Counter
from statistics import median
m=s.m
d=m.data
ROOT=d.ROOT
LOCK=ROOT/'readbatch_lock.json'
TRACE=ROOT/'readbatch_trace.jsonl'
OUT=ROOT/'readbatch_results.json'
def config():
    return dict(analysis='Exploratory follow-up to an already-read dev set. Prior overlap analysis and 2-document thread-pool checks preceded this measurement. No retuning and no new data. All 83 documents in original order. No inference about other hosts, semantic preservation or arbitrary request arrival times.',
        frozen={f:d.digest(ROOT/f) for f in ('multiread_lock.json','multiread_trace.jsonl','multiread_results.json',
          'multiread_overlap.json','readbatch_send.py','readbatch_main.py','multiread_wire.py','resource_run.py')},
        tokenizer=d.digest(m.TOKEN),dev=d.sha(d.payload('dev')),version=m.tokenizers.__version__,
        seed=s.SEED,repeats=s.REPS,widths=list(s.W),policies=list(s.POLICIES),modes=list(s.MODES),
        metrics=s.METRICS,counts=s.COUNTS,
        methods='Frozen BM25 top3. No query reranking, every timed trial splits original article and encodes source ID, complete questions/options and requested sentences with identical field boundaries. Snapshot workers see earlier groups only; union assigns first owner within group; eager encodes all source sentences once upfront, sends needed only. Ordered packets must match old frozen SHA and packet sizes; same original receiver and checked outputs.',
        measurement='Widths 1/2/4/8, each group arrives simultaneously, new group only after preceding delivery. Warm pool per width; external thread workers handle one question plus assigned sentences each. Inline runs identical jobs on caller. Batch joins fields for one native call per group. Disable nested Rayon/BLAS parallelism for all modes. All modes wait for group encodings before ordered serialization and receiver. Receiver local. No network, batching wait, ranking, loading, worker startup, offline audit or training. Retain 7 original rounds, randomize cells within document round. No performance-based exclusions.',
        analysis_plan='Primary width 8 thread union vs thread snapshot. Ratio of sums of article medians, 2000 paired article resamples seed 81238, two-sided 95 percent percentile interval. Also compare thread union to eager and to same width inline and batch, plus batch union to inline1. Separate per-query median latency across rounds then p50/p95 over requests, first response, per-article times, planning, worker call spans, dispatch residual and queue delays. Secondary comparisons exploratory. Peak active spans and unique thread IDs based on worker call scope, not CPU utilization.',
        cpu=psutil.cpu_count(),cores=psutil.cpu_count(logical=False),affinity=m.P.cpu_affinity(),
        python=sys.version)
def guard(first=False):
    for attempt in range(180):
        vm=m.memory()
        if vm['rss']>360*2**20:raise MemoryError(vm)
        cpu=psutil.cpu_percent(.25)
        if vm['available']>(535 if first else 325)*2**20 and cpu<60:
            return [cpu,vm,attempt]
        if attempt%10==0:print('busy',cpu,vm)
        time.sleep(1.5)
    raise RuntimeError('Host too busy')
def go():
    assert json.loads(LOCK.read_text(encoding='utf8'))['protocol']==config()
    assert not TRACE.exists() and not OUT.exists()
    initial=guard(True)
    # Leave host scheduling unchanged; only the current process uses below-normal class.
    m.P.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    start=s.clock()
    tk=m.tokenizers.Tokenizer.from_file(str(m.TOKEN))
    loaded=s.clock()-start
    rng=random.Random(s.SEED)
    stats=Counter()
    gates=[]
    print('initial',initial,'load',loaded,m.memory())
    with s.pools() as exes, m.TRACE.open(encoding='utf8') as src, TRACE.open('x',encoding='utf8',newline='\n') as dst:
        for j,(doc,line) in enumerate(zip(d.iter_docs('dev'),src,strict=True)):
            if j%5==0:
                state=guard()
                gates.append([j,*state])
                print(j,state,m.memory(),(s.clock()-start)/1e9,flush=True)
            frozen=json.loads(line)
            inp,want=s.prepare(doc,frozen)
            if j==0:
                warm=random.Random(12)
                s.evaluate(inp,want,tk,exes,warm,1)
            row=s.evaluate(inp,want,tk,exes,rng)
            n=len(inp[2])
            rec=dict(order=j,source=frozen['source'],queries=n,cells=row)
            dst.write(json.dumps(rec,separators=(',',':'))+'\n')
            dst.flush()
            stats.update(docs=1,questions=n,streams=len(row)*s.REPS,packets=n*len(row)*s.REPS,
                      bytes=want[-1]['bytes']*len(row)*s.REPS)
    assert stats['questions']==953 and stats['docs']==83 and len(row)==36
    summary=dict(trace=d.digest(TRACE),lock=d.digest(LOCK),memory=m.memory(),initial=initial,
                 gates=gates,load_ns=loaded,counts=stats,wall=(s.clock()-start)/1e9)
    m.dump(OUT,summary)
    print(stats,summary['memory'],summary['wall'])
if __name__=='__main__':
    if sys.argv[1]=='freeze':
        assert not LOCK.exists()
        old.run()
        m.dump(LOCK,{'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'protocol':config()})
        print(d.digest(LOCK))
    elif sys.argv[1]=='run':go()
    else:raise ValueError()
