"""Sender wall and process time. Precomputed ranks. No audit inside the clocks."""
from fieldreuse_audit import stream, checks, tokenizer, prepare, send, KINDS, CAP, lazy
from fieldreuse_logic import floor_spans
from pathlib import Path
from time import perf_counter_ns as wall,process_time_ns as cpu
from statistics import median
import random,psutil,gc,sys,json
N=512
ROUNDS=9
SEED=103387

def summary(samples,baseline,n=N):
    times=[x/n for x in samples]
    rr=[x/y for x,y in zip(samples,baseline)]
    return dict(sample_ms=samples,median_ms_per_question=median(times),
                median_paired_ratio=median(rr),min_ratio=min(rr),max_ratio=max(rr),
                wins=sum(x<1 for x in rr))

def run(folder):
    tk=tokenizer()
    setup=[]
    for _ in range(11):
        t=wall()
        ready=prepare(tk)
        setup.append((wall()-t)/1e6)
    rng=random.Random(SEED)
    selected=set(rng.sample(range(3692),N))
    cases=[x for i,x in enumerate(stream(folder)) if i in selected]
    assert len(cases)==N
    for uid,q,c,r in cases[:24]:
        base=lazy(tk,q,c,r,CAP,'floor')
        ext=floor_spans(tk,q,c,r,CAP)
        assert ext[:3]==base
        for m in KINDS[1:]:
            assert send(tk,ready,q,c,r,CAP,m,False)==base
            assert send(tk,ready,q,c,r,CAP,m,True)==ext
    jobs=['ids','spans']
    values={name:{m:{k:[] for k in ['wall','cpu']} for m in KINDS} for name in jobs}
    order=[]
    gc.collect()
    for b in range(ROUNDS):
        idx=list(range(N))
        rng.shuffle(idx)
        batch=[cases[i][1:] for i in idx]
        rng.shuffle(jobs)
        row={}
        for name in jobs:
            methods=list(KINDS)
            rng.shuffle(methods)
            row[name]=methods
            offsets=name=='spans'
            for m in methods:
                ct=cpu()
                t=wall()
                if m=='floor':
                    if offsets:
                        for q,c,r in batch:floor_spans(tk,q,c,r,CAP)
                    else:
                        for q,c,r in batch:lazy(tk,q,c,r,CAP,'floor')
                else:
                    for q,c,r in batch:send(tk,ready,q,c,r,CAP,m,offsets)
                dt=(wall()-t)/1e6
                dc=(cpu()-ct)/1e6
                values[name][m]['wall'].append(dt)
                values[name][m]['cpu'].append(dc)
        order.append(row)
        print('round',b+1,'peak MiB',checks(),'available',round(psutil.virtual_memory().available/2**20),
              'wall us per question',[(k,[round(values[k][m]['wall'][-1]*1000/N) for m in KINDS]) for k in jobs],flush=True)
    reports={contract:{m:{k:summary(v,tab['floor'][k]) for k,v in ms.items()} for m,ms in tab.items()}
             for contract,tab in values.items()}
    return dict(n=N,rounds=ROUNDS,seed=SEED,warmup=24,methods=reports,
                init_ms=setup,median_init_ms=median(setup),question_ids=[x[0] for x in cases],
                order=order,peak_mib=checks(),
                affinity=psutil.Process().cpu_affinity() if hasattr(psutil.Process(),'cpu_affinity') else [])

if __name__=='__main__':
    assert __debug__
    folder=Path(sys.argv[1])
    p=psutil.Process()
    if hasattr(p,'cpu_affinity'):
        try:p.cpu_affinity([p.cpu_affinity()[-2 if len(p.cpu_affinity())>1 else 0]])
        except psutil.Error:pass
    result=run(folder)
    (folder/'fieldreuse_clock.json').write_text(json.dumps(result,indent=1),encoding='utf8')
    print('PASS',result['peak_mib'],flush=True)
