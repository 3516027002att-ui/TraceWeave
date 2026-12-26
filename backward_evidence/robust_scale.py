"""Analytic stress families and a larger, separately labeled perturbation domain."""
import robust_main as base
import robust_cert as cert
import robust_logic as r
import robust_cases as c
import flipworld_audit as a
from collections import Counter,defaultdict
import sys,json,random,gc
from statistics import median
from time import perf_counter_ns as now,process_time
LOCK=a.BASE/'robust_scale_lock.json'
OUT=a.BASE/'robust_scale_results.json'
CERT=a.BASE/'robust_scale_certificates.jsonl'
GRID={'high':[8,12,16,20,32,64,128,256],'cycle':[8,16,32,128],'cancel':[8,16,32,128],
      'star':[8,16,32,64,128],'interleaved':[8,16,20,24,32,64,128],
      'blocked':[8,16,20,24,28,32,64,128]}
SEED=872419
METHODS=('direct','ordered','interval','cegis','low')
def config():
    base.verify()
    return dict(base=a.digest(base.LOCK),sha={name:a.digest(a.BASE/name) for name in ('robust_scale.py','robust_cert.py')},
      plans='Supplement after pilot of stress families and 26 larger real cases. No claim of unseen results. Deletion and larger boolean-guard studies disjoint in reporting.',
      stress=GRID,methods=list(METHODS),seed=SEED,
      timing='3 shuffled measurements per case, median. Strong cube only n<=20, huge blocked natural BDD may hit 60k node/180k apply budget. Shared solver and union of separate per-goal optimal solutions. Stress all targets; star also 1/4/8. Select dense per-doc real cube comparisons n<=16 and fixed first 12 per n=17..20. Per-document and aggregate stats at 1/4/8/all distinct dual-collapsed questions.',
      larger='All 948 seen theories, n=3..37 previous native insert/delete coordinates. Boolean sign domain identified by original ID coordinate or insertion boundary. Higher combinations evaluated symbolically only; no text compression or tokenization claim beyond previously audited single/pair. Compare exact solutions, low-order lower bounds, and certify returned direct optimum using fresh signed-rule replay of lower witnesses and three-valued interval proof plus cone splits. Replay and certification outside timings.',
      safety='One CPU. Measured process RSS budget 185 MiB. Main BDD guard inherited. Exhaustive analytic cross-checks n=8. Unsafe low-order candidate never counts as an exact solution.')
def dispatch(p,goals,method):
    if method=='ordered':return cert.ordered(p,goals)
    return base.solve(p,goals,method)
def benchmark(p,g,rng,methods,reps=3):
    samples=defaultdict(list)
    result={}
    order=list(methods)
    for rep in range(reps):
        rng.shuffle(order)
        for method in order:
            if method in result and result[method][0] is None:continue
            t=now()
            try:
                k,work=dispatch(p,g,method)
                samples[method].append(now()-t)
            except r.Limit as problem:
                result[method]=(None,dict(limit=str(problem),ns_to_stop=now()-t))
                gc.collect()
                base.guard()
                continue
            if method in result:assert result[method]==(k,work)
            else:result[method]=(k,work)
    return {name:(median(samples[name]) if samples[name] else None,*result[name]) for name in methods}
def stress(rng):
    data=[]
    for kind,grid in GRID.items():
        for n in grid:
            p,g,cs,cls,qs=c.stress(kind,n)
            if n==8:
                truth=c.check_all(p,g,cs,cls,qs)
                b,root,items,steps=r.diagram(p,g)
                assert all(all(b.value(x,j)==(y>>j)&1 for j in range(1<<n)) for x,y in zip(items,truth))
            widths=[1,4,8,len(g)] if kind=='star' and n>=16 else [len(g)]
            for width in widths:
                chosen=g[:width]
                methods=list(METHODS)+['shared_union']
                if n<=20:methods.append('cube')
                if kind=='star' and n<=32:methods.append('separate')
                z=benchmark(p,chosen,rng,methods)
                expected=c.closed_form(kind,n,len(chosen))
                for name,(ns,k,work) in z.items():
                    if k is None:continue
                    safe=c.stress_check(kind,n,len(chosen),k)
                    if name=='low':
                        work['unsafe']=int(not safe)
                        continue
                    assert safe,(name,kind,n,width,k)
                    if name not in ('shared_union','separate'):assert k.bit_count()==expected
                sample=base.guard()
                data.append(dict(kind=kind,n=n,queries=len(chosen),minimum=expected,results=z,rss=sample['rss']))
            print(kind,n,round(sample['rss']/2**20,1),flush=True)
    return data
def larger(rng):
    sizes=Counter()
    sums=defaultdict(lambda:defaultdict(Counter))
    strata=defaultdict(lambda:defaultdict(Counter))
    cases=[]
    checks=Counter()
    with CERT.open('w',encoding='utf8',newline='\n') as log:
        for j,(name,p,g,cs,cls,qs) in enumerate(c.real('all')):
            if j%100==0:
                sample=base.guard()
                print(j,sample)
            sizes[p.n]+=1
            reverse={v:k for k,v in p.names.items()}
            rec=dict(id=name,n=p.n,positions=[v.pos for v in cs],rows={})
            for width,goals in [('1',g[:1]),('4',g[:4]),('8',g[:8]),('all',g)]:
                methods=list(METHODS)+['shared_union']
                if p.n<=16 or (17<=p.n<=20 and sizes[p.n]<=12):methods.append('cube')
                z=benchmark(p,goals,rng,methods)
                k=z['direct'][1]
                assert k is not None
                start=now()
                b,root,*_=r.diagram(p,goals)
                ref,cuts=b.cuts(root)
                assert ref==k
                original=cert.offline_replay(cls,cs,[reverse[a] for a in goals],k,cuts)
                branches=cert.min_cardinality(cuts,k.bit_count())
                visits,steps=cert.independent_upper(p,goals,k,original)
                checks['offline_validation_ns']+=now()-start
                checks.update(cases=1,lower_witnesses=len(cuts),lower_branches=branches,upper_nodes=visits,upper_steps=steps,upper_needing_split=int(visits>1))
                if width=='all':checks['all_needing_split']+=visits>1
                for method,(ns,candidate,work) in z.items():
                    dest=sums[width][method]
                    if candidate is None:
                        dest['capped']+=1
                        continue
                    if method in ('cegis','cube','interval'):assert candidate==k
                    if method=='ordered':
                        assert candidate.bit_count()==k.bit_count()
                        if candidate!=k:
                            cert.independent_upper(p,goals,candidate,original)
                    if method=='shared_union':
                        assert candidate.bit_count()>=k.bit_count()
                        assert b.counterexample(root,candidate)==b.bad
                    fail=False
                    if method=='low':
                        assert candidate.bit_count()<=k.bit_count()
                        viol=b.counterexample(root,candidate)
                        if viol!=b.bad:
                            fail=True
                            cert.offline_replay(cls,cs,[reverse[a] for a in goals],k,[viol])
                            if len(cases)<24:cases.append([name,width,candidate,viol,k])
                    dest.update(work)
                    dest.update(docs=1,ns=ns,queries=len(goals),kept=candidate.bit_count(),failed=fail,
                          over=int(candidate.bit_count()>k.bit_count()),wins_direct=int(ns<z['direct'][0]))
                    if width=='all':
                        group=str(p.n)
                        strata[group][method].update(docs=1,ns=ns,failed=fail)
                rec['rows'][width]=dict(keep=k,cuts=cuts,lower_visits=branches,upper_visits=visits,
                        timings={m:dt for m,(dt,_,_) in z.items()},low=z['low'][1])
            log.write(json.dumps(rec,separators=(',',':'))+'\n')
    assert checks['cases']==3792
    return dict(totals=sums,sizes=sizes,checks=checks,counterexamples=cases,by_n=strata,trace=a.digest(CERT))
def run():
    assert json.loads(LOCK.read_text(encoding='utf8'))==config()
    t=now()
    cpu=process_time()
    rng=random.Random(SEED)
    stress_rows=stress(rng)
    more=larger(rng)
    result=dict(lock=a.digest(LOCK),end=base.guard(),stress=stress_rows,larger=more,cpu=process_time()-cpu,elapsed=(now()-t)/1e9)
    a.write(OUT,result)
    print(result['end'],more['checks'])
if __name__=='__main__':
    if sys.argv[1]=='freeze':a.write(LOCK,config())
    elif sys.argv[1]=='run':run()
    else:raise ValueError()
