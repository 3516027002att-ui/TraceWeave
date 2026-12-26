"""Matched arrival timing. Validation after each call. No precomputed proof passed."""
import robust_finish as done
import robust_cases as c
import robust_main as m
import robust_stream as stream
import flipworld_audit as a
import robust_logic as r
from collections import defaultdict,Counter
from itertools import chain
from statistics import median
from time import perf_counter_ns as now
import random,json,sys
LOCK=a.BASE/'robust_stream_lock.json'
OUT=a.BASE/'robust_stream_results.json'
SEED=416783
def config():
    assert done.config()==json.loads(done.LOCK.read_text(encoding='utf8'))
    prev=json.loads(done.OUT.read_text(encoding='utf8'))
    assert prev['trace']==a.digest(done.TRACE)
    return dict(previous=a.digest(done.LOCK),trace=prev['trace'],files={k:a.digest(a.BASE/k) for k in ('robust_stream.py','robust_stream_run.py')},
        seed=SEED,scope='One immutable program, same first 1/4/8/all distinct goal prefixes, including repeat final state if fewer than 9. Compare exact pair-bound+interval+residual rebuild, reuse packed low-order worlds, and reuse plus containment and interval cache. Preserve chronological arrivals, no future queries consulted. 5 randomized runs per method, per-document median. Compare to independently certified outputs of all prefixes. Already grounded inputs only. Separately compare one-shot final stage as non-equivalent lower workload reference.')
def run():
    assert config()==json.loads(LOCK.read_text(encoding='utf8'))
    rng=random.Random(SEED)
    reports={}
    with done.TRACE.open(encoding='utf8') as reference:
        for mode in ('delete','all'):
            totals=defaultdict(Counter)
            counts=Counter()
            for name,p,g,*_ in c.real(mode):
                if p.n==0:continue
                prev=json.loads(next(reference))
                assert prev['id']==name and prev['split']==mode
                ref={min(len(g),len(g) if k=='all' else int(k)):v['keep'] for k,v in prev['rows'].items()}
                counts.update(docs=1,total_arrivals=4,distinct_arrivals=len(ref))
                methods=['rebuild','packed','reuse']
                samples=defaultdict(list)
                work={}
                for _ in range(5):
                    rng.shuffle(methods)
                    for arm in methods:
                        t=now()
                        ans,stats=stream.joint(p,g,arm)
                        samples[arm].append(now()-t)
                        assert ans==ref,(mode,name,arm,ans,ref)
                        work[arm]=stats
                for arm in methods:
                    totals[arm].update(work[arm])
                    totals[arm]['ns']+=median(samples[arm])
                counts['reuse_faster']+=median(samples['reuse'])<median(samples['rebuild'])
                counts['packed_faster']+=median(samples['packed'])<median(samples['rebuild'])
                if counts['docs']%250==0:print(mode,counts,m.guard())
            reports[mode]=dict(counts=counts,times=totals)
        assert next(reference,None) is None
    a.write(OUT,dict(lock=a.digest(LOCK),reports=reports,end=m.guard()))
    print(reports)
if __name__=='__main__':
    if sys.argv[1]=='freeze':a.write(LOCK,config())
    elif sys.argv[1]=='run':run()
    else:raise ValueError()
