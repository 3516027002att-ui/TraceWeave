"""Matched, post-hoc exploration on D1 & D5. All arms return the same masks."""
import json,random,sys
from pathlib import Path
from collections import Counter,defaultdict
from statistics import median
import future_compact_test as test
import future_compact as z
import continuation_bench as b
import future_joint as j
import future_verify as v
D=test.D
OUT=D/'future_compact_bench.jsonl'
REPORT=D/'future_compact_bench.json'
METHODS=['reduced','dense','singles','sparse','auto256','auto1024','auto4096','auto16384']
REPS=5
SEED=5278071
def solve(pair,mode):
    return j.run(pair,mode) if mode in j.ARMS else z.run(pair,mode)
def measure():
    assert not OUT.exists()
    rng=random.Random(SEED)
    print('core',b.a.P.cpu_affinity())
    with OUT.open('x',encoding='utf8',newline='\n') as out:
        for s in ['D1','D5']:
            for i,(d,t) in enumerate(test.records(s)):
                if not i%400:
                    print(s,i,b.a.mem(),flush=True)
                pair,ref=test.unpack(d,t)
                best,row=b.timearms(pair,rng,REPS,METHODS,solve)
                assert best==ref,(s,d['id'],best,ref)
                out.write(json.dumps(dict(dataset=s,id=d['id'],split=t['split'],**row),separators=(',',':'))+'\n')
def analyze():
    data={}
    for dataset in ['D1','D5']:
        for split in ['all','delete']:
            rows=[t for t in v.records(OUT) if t['dataset']==dataset and t['split']==split]
            valid=[t for t in rows if not t['caps']]
            base=METHODS[0]
            costs={}
            bins=defaultdict(Counter)
            for t in valid:
                effort=t['work']['sparse'].get('full_product',0)
                band=0 if not effort else 1<<((effort-1).bit_length()//2*2)
                counts=bins[str(band)]
                counts.update(t['ns'])
                counts.update(n=1)
            for arm in METHODS:
                times=[t['ns'][arm] for t in rows if arm in t['ns']]
                matched=[(t['ns'][arm],t['ns'][base]) for t in valid]
                w=Counter()
                for t in valid:w.update(t['work'][arm])
                steps=sum(a for k,a in w.items() if k.endswith('_steps'))
                lanes=sum(a for k,a in w.items() if k.endswith('_lanes'))
                costs[arm]=dict(done=len(times),total_ms=sum(times)/1e6,max_ms=max(times)/1e6,
                       matched_ms=sum(a for a,b0 in matched)/1e6,matched_lanes=lanes,matched_steps=steps,
                       bdd_calls=w['bdds'],disputed=w['disputed'],tested=w['tested'],p99_us=b.quant([a for a,b0 in matched],.99)/1000,
                       p50_ratio=median(a/b0 for a,b0 in matched),by_total=b.paired(matched,samples=600))
            print(dataset,split,len(rows),len(valid))
            print([[k,round(w['matched_ms'],1),round(w['p99_us']),round(w['p50_ratio'],3),w['matched_lanes']] for k,w in costs.items()])
            print('band, n, ratios to dense for singles and sparse')
            print([(k,c['n'],round(c['singles']/c['dense'],2),round(c['sparse']/c['dense'],2)) for k,c in sorted(bins.items(),key=lambda x:int(x[0]))])
            data[dataset+'_'+split]=dict(n=len(rows),common=len(valid),arms=costs,by_product=bins)
    return dict(exploratory=True,code={q:v.digest(D/(q+'.py')) for q in ['future_compact','future_compact_test','future_compact_bench','future_joint','continuation_bench']},
                trace=v.digest(OUT),seed=SEED,reps=REPS,methods=METHODS,data=data)
if __name__=='__main__':
    assert __debug__
    if '--run' in sys.argv:measure()
    summary=analyze()
    if '--write' in sys.argv:
        assert not REPORT.exists()
        b.a.write(REPORT,summary)
    else:assert summary==json.loads(REPORT.read_text(encoding='utf8'))
