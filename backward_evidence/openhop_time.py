"""Warm single-worker end-to-end timing, no audit work in measured methods."""
from openhop_check import *
from openhop_light import index,features
from time import perf_counter_ns
from itertools import chain
import platform,gc

CAP=(256,1024)

def receive(tk,wire):
    k,ids,text=wire
    # Simulate a UTF-8 transport with no reader-side ID cache.
    if not text:return None
    buf=text.encode().decode()
    q,s=read(buf)
    assert native(tk,buf)==ids and len(s)==len(k)
    return len(q),len(s),len(ids)

def prepare(tk,models,lm,d,th):
    q,c=d['question'],d['context']
    M=models['skim']
    def s():
        return order(score(M,light(c,q)))
    def d_rank():
        v=science(q,c)
        return order(score(models['directed'],matrix(v,network(v),'directed')))
    def l_rank():
        return order(linear.apply(lm['lin29'],light(c,q)))
    def b_rank():return order(simple(q,c))
    def t_rank():return order(score(models['tiny'],light(c,q,False)))
    def packet(md='floor'):
        return lazy(tk,q,c,s(),CAP,md)
    def cal(md):
        p=score(M,light(c,q))
        z=th['skim'][md]['10']['threshold']
        k=order(p)
        if md=='rank':a=k[:int(z)]
        elif md=='prob':a=[i for i in k if 1-p[i]<=z]
        else:a=selected(k,nonconform(q,c,p)[md],z)
        return direct(tk,q,c,a)
    def compact():
        y=fulltext(q,c)
        return len(y.encode()),len(native(tk,y))
    rank=s()
    wire=packet()
    for md in ['eager','lazy']:
        assert wire==packet(md)
    assert wire==direct(tk,q,c,wire[0]) if wire[2] else True
    ix=index(c)
    assert order(score(M,features(ix,q)))==rank
    f={'compact':compact,'rank_bm25':b_rank,'rank_lin29':l_rank,'rank_tiny':t_rank,
       'rank_skim':s,'rank_directed':d_rank,'index_skim':lambda:index(c),
       'query_given_index':lambda:order(score(M,features(ix,q))),
       'receive_fixed':lambda:receive(tk,wire),
       'full_skim_receive':lambda:receive(tk,packet()),
       'full_directed':lambda:lazy(tk,q,c,d_rank(),CAP,'floor'),
       'full_tiny':lambda:lazy(tk,q,c,t_rank(),CAP,'floor'),
       'full_lin29':lambda:lazy(tk,q,c,l_rank(),CAP,'floor'),
       'full_bm25':lambda:lazy(tk,q,c,b_rank(),CAP,'floor')}
    for md in ['eager','lazy','floor']:
        f['pack_'+md]=lambda md=md:lazy(tk,q,c,rank,CAP,md)
        f['full_skim_'+md]=lambda md=md:packet(md)
    for md in ['rank','prob','bytes']:
        f['full_cal_'+md]=lambda md=md:cal(md)
        z=cal(md)
        assert receive(tk,z) is not None
        p=score(M,light(c,q))
        assert z[0]==selected(rank,nonconform(q,c,p)[md],th['skim'][md]['10']['threshold'])
    return f
def run_time(smoke):
    assert __debug__
    lock,cal,th=loader(smoke)
    tk=tokenizer();models=predictors();lm=linear.load()
    cases=list(islice(examples('design' if smoke else 'audit'),5 if smoke else 128))
    fn=[prepare(tk,models,lm,d,th) for d in cases]
    tasks=list(fn[0])
    for row in fn[:4]:
        for method in tasks:row[method]()
    rng=random.Random(SEED)
    n=2 if smoke else 7
    a={m:[] for m in tasks}
    by_q={m:[[] for r in fn] for m in tasks}
    gc.collect()
    for b in range(n):
        rng.shuffle(tasks)
        idx=list(range(len(fn)));rng.shuffle(idx)
        for m in tasks:
            t0=perf_counter_ns()
            for i in idx:
                f=fn[i][m]
                t=perf_counter_ns()
                f()
                by_q[m][i].append((perf_counter_ns()-t)/1e6)
            a[m].append((perf_counter_ns()-t0)/1e6)
        print(b+1,'of',n,flush=True)
    def stat(m):
        per=[statistics.median(r) for r in by_q[m]]
        return dict(sum_ms=a[m],median_batch_ms=statistics.median(a[m]),
                    avg_ms=statistics.median(a[m])/len(fn),p50_ms=statistics.median(per),
                    p95_ms=float(np.quantile(per,.95)),per_question_ms=per)
    report={m:stat(m) for m in sorted(a)}
    out=dict(lock=lock,cal=cal,n=len(fn),rounds=n,seed=SEED,environment=platform.platform(),
             questions=[d['id'] for d in cases],methods=report)
    if not smoke:save('openhop_timing.json',out)
    print({k:round(r['avg_ms'],4) for k,r in report.items()})
    return out
if __name__=='__main__':
    assert sys.argv[1] in ('smoke','audit')
    run_time(sys.argv[1]=='smoke')
