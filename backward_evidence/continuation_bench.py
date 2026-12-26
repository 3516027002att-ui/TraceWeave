"""Matched timings for the three exact objectives on precompiled programs.
Adaptive decisions may use the input, never a measured runtime or a known answer.
"""
import json,random,statistics,sys,time,math
from collections import Counter,defaultdict
from time import perf_counter_ns as clock
import flipworld_audit as a
import robust_cases as rc
import robust_logic as r
import continuation_logic as c
import continuation_fast as fast
import continuation_main as old
import future_verify as cv

ARMS=['bit','local','symbolic']
REPS=9
SEED=378381
def solve(p,name):
    if name=='symbolic':
        z,s=c.solve(p)
        return {q:w[0] for q,w in z.items()},s
    return fast.future(p,name=='local')
def timearms(p,rng,reps=REPS,methods=ARMS,fn=solve):
    methods=list(methods)
    outputs={}
    samples=defaultdict(list)
    failed={}
    for _ in range(reps):
        rng.shuffle(methods)
        for arm in methods:
            if arm in failed:continue
            t=clock()
            try:res=fn(p,arm)
            except (r.Limit,RecursionError) as ex:
                failed[arm]=str(ex)
                continue
            dt=clock()-t
            if arm in outputs:assert res==outputs[arm]
            outputs[arm]=res
            samples[arm].append(dt)
    ref=None
    for name,(m,work) in outputs.items():
        if ref is None:ref=m
        assert m==ref,(name,ref,m)
    return (ref,dict(ns={k:statistics.median(x) for k,x in samples.items()},samples=dict(samples),
            caps=failed,work={k:w for k,(_,w) in outputs.items()}))
def quant(a,q):
    arr=sorted(a)
    j=(len(arr)-1)*q
    return round(arr[math.floor(j)]+(j%1)*(arr[math.ceil(j)]-arr[math.floor(j)]),6)
def paired(pairs,seed=SEED,samples=2000):
    if not pairs:return {}
    aa,bb=zip(*pairs)
    rng=random.Random(seed)
    n=len(aa)
    dist=[]
    for _ in range(samples):
        ix=rng.choices(range(n),k=n)
        dist.append(sum(aa[i] for i in ix)/sum(bb[i] for i in ix))
    return dict(n=n,a_ns=sum(aa),b_ns=sum(bb),ratio=sum(aa)/sum(bb),wins=sum(u<v for u,v in pairs),
                p95_a=quant(aa,.95),p95_b=quant(bb,.95),ratio_ci=[quant(dist,x) for x in (.025,.975)])
def aggregate(rows,methods=ARMS,base='bit'):
    caps=Counter()
    ns=defaultdict(list)
    work=defaultdict(Counter)
    groups=defaultdict(Counter)
    for z in rows:
        caps.update(z['caps'].keys())
        n=z['work']['symbolic']['single_lanes']-1-z['work']['symbolic']['single_forced']
        for k,t in z['ns'].items():
            ns[k].append(t)
            w=z['work'][k]
            work[k].update(w)
            work[k]['all_lanes']+=sum(v for u,v in w.items() if u.endswith('_lanes') or u=='inputs')
            work[k]['all_steps']+=sum(v for u,v in w.items() if u.endswith('_steps'))
        if all(k in z['ns'] for k in methods):
            groups[str(n)].update(z['ns'])
            groups[str(n)]['documents']+=1
    compare={k:paired([(z['ns'][k],z['ns'][base]) for z in rows if k in z['ns'] and base in z['ns']])
              for k in methods if k!=base}
    totals={k:dict(n=len(v),ns=sum(v),p50=quant(v,.5),p95=quant(v,.95),p99=quant(v,.99)) for k,v in ns.items()}
    return dict(caps=caps,totals=totals,work=work,comparison=compare,free_groups=groups)
def main():
    assert __debug__ and a.digest(old.PREFIX)==json.loads(old.RUN.read_text(encoding='utf8'))['trace']
    t=time.perf_counter()
    rng=random.Random(SEED)
    prev=iter(cv.records(old.PREFIX))
    summary={}
    trace=a.BASE/'continuation_bench_trace.jsonl'
    with trace.open('w',encoding='utf8',newline='\n') as fh:
        for split in ['delete','all']:
            for i,(name,p,g,cs,cls,q) in enumerate(rc.real(split)):
                if i%250==0:print(split,i,old.guards())
                if not p.n:continue
                rec=next(prev)
                assert (rec['id'],rec['split'])==(name,split)
                ref,z=timearms(p,rng)
                assert ref=={k:rec['rows'][k]['keep'] for k in c.MODES}
                fh.write(json.dumps(dict(id=name,split=split,**z),separators=(',',':'))+'\n')
    assert next(prev,None) is None
    for split in ['delete','all']:
        data=aggregate([x for x in cv.records(trace) if x['split']==split])
        summary[split]=data
        print(split,data['totals'],data['comparison'],data['free_groups'])
    a.write(a.BASE/'continuation_bench_results.json',dict(exploratory=True,reps=REPS,seed=SEED,
        methods=ARMS,trace=a.digest(trace),original=a.digest(old.PREFIX),splits=summary,
        timed='only precompiled program to optima on atoms, compatible, any. symbolic also returns witnesses.',
        code={k:a.digest(a.BASE/(k+'.py')) for k in ('continuation_logic','continuation_fast','continuation_bench')},
        seconds=time.perf_counter()-t,mem=old.guards()))
if __name__=='__main__':main()
