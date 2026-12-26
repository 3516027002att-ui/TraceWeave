"""Revised supplement after complete-diagram budget overflow on real case 565."""
import robust_scale as s
import robust_prune as prune
import robust_main as m
import robust_logic as r
import robust_cert as cert
import robust_cases as c
import flipworld_audit as a
from collections import defaultdict,Counter
from time import perf_counter_ns as now,process_time
from statistics import median
import json,sys,random,gc
LOCK=a.BASE/'robust_finish_lock.json'
OUT=a.BASE/'robust_finish_results.json'
TRACE=a.BASE/'robust_finish_trace.jsonl'
STRESS=a.BASE/'robust_stress_results.json'
METHODS=('one_cert','two_cert','low')
SEED=634212
def config():
    assert json.loads(s.LOCK.read_text(encoding='utf8'))==s.config()
    return dict(base=a.digest(s.LOCK),scripts={n:a.digest(a.BASE/n) for n in ('robust_finish.py','robust_prune.py')},
      prior_failure='First extension stopped on doc 565 after hitting complete-BDD budget for AttNoneg-OWA-D5-283. No change to frozen first run. Follow-up after pilot on n>=25 larger cases. Store stress immediately, cap failures counted separately.',
      run='All 1/4/8/all distinct goal rows. Plain deletion 421 eligible docs and 948 larger sign domains with insertions separated. Singletons+interval+residual BDD, pairs+interval+residual BDD, uncertified order 2, same exact cube baseline when n<=16 plus first 12 per n=17..20. Plain and ordered full BDD and joint union comparator at all goals only, including cap. All timings randomized 3 per doc, median. Independent replay of sufficient witness cuts plus exact hitting lower bound and three-valued upper proof on every optimized case. Initial online solve must not receive proof, label or prior answer. CPU only. Compare separate prefix invocations vs reuse on 421 existing-token docs.',
      stress='As frozen in robust_scale_lock, plus one- and two-order certified residual on same synthetic. Timings independent of first stress run.',seed=SEED)
def dispatch(p,g,k):
    if k in METHODS[:2]:return prune.solve(p,g,'single' if k=='one_cert' else 'pair')
    return s.dispatch(p,g,k)
def measured(p,g,methods,rng):
    records={}
    samples=defaultdict(list)
    order=list(methods)
    for rep in range(3):
        rng.shuffle(order)
        for k in order:
            if k in records and records[k][0] is None:continue
            t=now()
            try:res=dispatch(p,g,k)
            except r.Limit as ex:
                records[k]=(None,dict(reason=str(ex),stop_ns=now()-t))
                gc.collect()
                m.guard()
                continue
            samples[k].append(now()-t)
            if k in records:assert records[k]==res
            records[k]=res
    return {k:(median(samples[k]) if samples[k] else None,*records[k]) for k in methods}
def stress(rng):
    rows=s.stress(rng)
    for row in rows:
        p,g,*_=c.stress(row['kind'],row['n'])
        extra=measured(p,g[:row['queries']],METHODS[:2],rng)
        for key,(dt,keep,work) in extra.items():
            if keep is not None:
                assert keep.bit_count()==row['minimum']
                assert c.stress_check(row['kind'],row['n'],row['queries'],keep)
        row['results'].update(extra)
    a.write(STRESS,dict(lock=a.digest(LOCK),rows=rows,end=m.guard()))
def witness(p,g):
    keep,_=prune.forced(p,g)
    todo,_=prune.uncertain(p,g,keep)
    if not todo:return keep,list(r.lowbits(keep)),None,None
    b=r.BDD(p.n)
    for bit in r.lowbits(keep):b.flips[bit.bit_length()-1]=0
    b,root,*_=r.diagram(p,todo,b)
    extra,cuts=b.cuts(root)
    return keep|extra,list(r.lowbits(keep))+cuts,b,root
def prefix_bench(p,g,rng,ref):
    records=defaultdict(list)
    order=['separate','reused']
    for rep in range(3):
        rng.shuffle(order)
        for method in order:
            t=now()
            if method=='separate':
                ans={k:r.bdd(p,g[:k])[0] for k in (1,4,8,len(g))}
            else:ans=prune.prefix(p,g)[0]
            records[method].append(now()-t)
            assert ans==ref
    return {k:median(v) for k,v in records.items()}
def run(split,stream,rng):
    sizes=Counter()
    totals=defaultdict(lambda:defaultdict(Counter))
    valid=Counter()
    byn=defaultdict(lambda:defaultdict(Counter))
    failures=[]
    counter=[]
    prefix=Counter()
    for j,(name,p,g,cs,cls,questions) in enumerate(c.real(split)):
        if j%150==0:print(split,j,m.guard(),flush=True)
        if p.n==0:continue
        sizes[p.n]+=1
        rev={v:k for k,v in p.names.items()}
        rec=dict(split=split,id=name,n=p.n,positions=[t.pos for t in cs],rows={})
        ref={}
        for width,goals in [('1',g[:1]),('4',g[:4]),('8',g[:8]),('all',g)]:
            methods=list(METHODS)
            if width=='all':methods+=['direct','ordered','shared_union']
            if p.n<=16 or (p.n<=20 and sizes[p.n]<=12):methods+=['cube']
            z=measured(p,goals,methods,rng)
            k=z['one_cert'][1]
            assert k is not None,(split,j,name,width)
            ref[len(goals)]=k
            t=now()
            verify,cuts,b,root=witness(p,goals)
            assert k==verify
            targets=[rev[x] for x in goals]
            old=cert.offline_replay(cls,cs,targets,k,cuts)
            lower=cert.min_cardinality(cuts,k.bit_count())
            upper,steps=cert.independent_upper(p,goals,k,old)
            valid.update(cases=1,witnesses=len(cuts),lower=lower,upper=upper,steps=steps,split=int(upper>1),ns=now()-t)
            low=z['low'][1]
            assert low is not None
            violation=None
            if b:
                viol=b.counterexample(root,low)
                if viol!=b.bad:
                    violation=viol
                    cert.offline_replay(cls,cs,targets,k,[viol])
                    if len(counter)<30:counter.append([name,width,low,violation,k])
            for method,(dt,answer,work) in z.items():
                dest=totals[width][method]
                if answer is None:
                    dest.update(capped=1,stop_ns=work['stop_ns'])
                    failures.append([name,width,method,work])
                    continue
                if method in ('cube','direct','two_cert'):assert answer==k
                if method=='ordered':assert answer.bit_count()==k.bit_count()
                if method in ('ordered','shared_union') and answer!=k:
                    assert answer.bit_count()>=k.bit_count()
                    cert.independent_upper(p,goals,answer,old)
                if method=='low':
                    assert answer.bit_count()<=k.bit_count()
                    if violation is None:assert answer.bit_count()==k.bit_count()
                fail=method=='low' and violation is not None
                dest.update(work)
                dest.update(docs=1,ns=dt,queries=len(goals),kept=answer.bit_count(),failed=fail,
                      over=int(answer.bit_count()>k.bit_count()),wins_one=int(dt<z['one_cert'][0]))
                if width=='all':byn[p.n][method].update(docs=1,ns=dt,failed=fail)
            rec['rows'][width]=dict(keep=k,cuts=cuts,lower_visits=lower,upper_visits=upper,low=low,violation=violation,
                     timings={m:dt for m,(dt,_,_) in z.items()})
        if split=='delete':prefix.update(prefix_bench(p,g,rng,ref))
        stream.write(json.dumps(rec,separators=(',',':'))+'\n')
    assert valid['cases']==(421 if split=='delete' else 948)*4
    return dict(sizes=sizes,totals=totals,validation=valid,failures=failures,counter=counter,by_n=byn,prefix=prefix)
def main():
    assert json.loads(LOCK.read_text(encoding='utf8'))==config()
    t0=now()
    start=process_time()
    rng=random.Random(SEED)
    stress(rng)
    with TRACE.open('w',encoding='utf8',newline='\n') as stream:
        results={split:run(split,stream,rng) for split in ('delete','all')}
    out=dict(lock=a.digest(LOCK),trace=a.digest(TRACE),stress=a.digest(STRESS),data=results,end=m.guard(),elapsed=(now()-t0)/1e9,cpu=process_time()-start)
    a.write(OUT,out)
    for key,record in results.items():print(key,record['validation'],record['failures'])
if __name__=='__main__':
    if sys.argv[1]=='freeze':a.write(LOCK,config())
    elif sys.argv[1]=='run':main()
    else:raise ValueError()
