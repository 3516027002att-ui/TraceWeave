"""Development only. All switches use a single upper threshold on predicted cells."""
import json,random,sys
from pathlib import Path
from statistics import median
from collections import Counter,defaultdict
import future_compact_test as t
import compact_linear as l
import continuation_bench as b
import future_joint as j
import future_verify as v
import robust_logic as r
OUT=t.D/'compact_linear_pilot.jsonl'
LOG=t.D/'compact_linear_pilot.json'
SEED=637724
REPS=5
MODE=['reduced','linear','sparse','mix4096','mix8192','mix16384','mix32768']
def solve(pair,name):
    return j.run(pair,name) if name in j.ARMS else l.run(pair,name)
def run():
    rng=random.Random(SEED)
    with OUT.open('x',encoding='utf8',newline='\n') as sink:
        for data in ['D1','D5']:
            for i,(doc,row) in enumerate(t.records(data)):
                pair,answer=t.unpack(doc,row)
                result,tm=b.timearms(pair,rng,REPS,MODE,solve)
                assert answer==result
                stats=tm['work']['sparse']
                p=stats.get('full_product',0)
                if i%900==0:print(data,i,b.a.mem(),flush=True)
                sink.write(json.dumps(dict(dataset=data,id=doc['id'],split=row['split'],cells=p,caps=tm['caps'],samples=tm['samples']),separators=(',',':'))+'\n')
def summary():
    counts=defaultdict(Counter)
    bins=defaultdict(Counter)
    for t0 in v.records(OUT):
        arm={k:median(y) for k,y in t0['samples'].items()}
        k=t0['dataset']+'_'+t0['split']
        if t0['caps']:
            counts[k]['capped']+=1
            assert sorted(t0['caps'])==['linear','reduced']
            continue
        assert len(arm)==len(MODE)
        counts[k].update(arm)
        counts[k].update(n=1)
        if t0['split']=='all':
            c=t0['cells']
            key=str(1<<(c-1).bit_length()) if c else '0'
            bins[key].update(arm)
            bins[key].update(n=1)
    print(counts)
    print([(q,j0['n'],round(j0['sparse']/j0['linear'],3)) for q,j0 in sorted(bins.items(),key=lambda t1:int(t1[0]))])
    return dict(sums=counts,by_ceiling=bins,trace=v.digest(OUT),reps=REPS,seed=SEED,code={x:v.digest(t.D/(x+'.py')) for x in ['compact_linear_pilot','compact_linear','future_compact']})
def tiny():
    old=t.z
    class Proxy:
        def run(self,pair,mode='mix8192',cert=False):return old.run(pair,cert=True) if cert else l.run(pair,'linear' if mode=='dense' else 'mix8192')
    t.z=Proxy()
    try:
        check=t.jt.check
        t.jt.check=t.old_case
        try:print(t.jt.generate())
        finally:t.jt.check=check
        print(t.shared())
    finally:t.z=old
if __name__=='__main__':
    assert __debug__
    if '--run' in sys.argv:run()
    if '--tiny' in sys.argv:tiny()
    data=summary()
    if '--write' in sys.argv:
        assert not LOG.exists()
        b.a.write(LOG,data)
    else:assert data==json.loads(LOG.read_text(encoding='utf8'))
