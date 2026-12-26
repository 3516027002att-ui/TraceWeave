"""Post-hoc MultiRC replay. No ranking changes. Clock in ns."""
import multiread_main as m
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter_ns as clock
from threading import get_native_id,Barrier
from contextlib import contextmanager
from collections import Counter
from statistics import median
from itertools import product
import time,json
W=(1,2,4,8)
MODES=('inline','batch','thread')
POLICIES=('snapshot','union','eager')
CELLS=list(product(W,MODES,POLICIES))
REPS=7
SEED=839251
def identity(w,mode,policy):return f'{w}_{mode}_{policy}'
def wake(barrier):
    i=get_native_id()
    barrier.wait(timeout=30.)
    return i
@contextmanager
def pools():
    """One warm pool per width. Pools never run work simultaneously."""
    exe={}
    try:
        for w in W:
            e=exe[w]=ThreadPoolExecutor(max_workers=w,thread_name_prefix='rb'+str(w))
            barrier=Barrier(w)
            jobs=[e.submit(wake,barrier) for _ in range(w)]
            assert len({f.result() for f in jobs})==w
        yield exe
    finally:
        for e in exe.values():e.shutdown(wait=True)

def prepare(original,frozen):
    raw=original['paragraph']['text']
    title=original['id']
    assert m.data.sha(raw.encode())==frozen['source'] and title==frozen['id']
    rows=m.rank.split(raw)
    r=frozen['methods']['bm25']
    rec=r['records']
    inputs=[]
    target=[]
    for z,x in zip(original['paragraph']['questions'],rec,strict=True):
        number,q,opts=m.rank.raw_query(z)
        assert number==x['key']
        picked=tuple(sorted(x['rank'][:3]))
        inputs.append((number,(q,*opts),picked))
        target.append((title,number,q,opts,tuple((i,*rows[i]) for i in picked)))
    assert len(inputs)==frozen['queries']
    assert r['arms']['lazy']['sha']==r['arms']['eager']['sha']
    want=r['arms']['lazy']
    return (title,raw,tuple(inputs)),(target,want['sha'],want['packet_sizes'],want['work'])

def worker(tk,fields,stamp):
    start=clock()
    ids=m.wire.frame(tk,fields)
    stop=clock()
    return ids,(start,stop,get_native_id(),start-stamp)
def dispatch(tk,mode,exe,fields):
    """All modes await all jobs for ordered delivery. No synthetic worker barriers."""
    a=clock()
    if mode=='thread':
        handles=[exe.submit(worker,tk,z,clock()) for z in fields]
        b=clock()
        output=[handle.result() for handle in handles]
        vals=[v for v,t in output]
        spans=[t for v,t in output]
    elif mode=='batch':
        joined=[s for z in fields for s in z]
        b=clock()
        allids,one=worker(tk,joined,b)
        vals=[]
        cursor=0
        for z in fields:
            end=cursor+len(z)
            vals.append(allids[cursor:end])
            cursor=end
        spans=[one]
    else:
        b=a
        output=[worker(tk,z,clock()) for z in fields]
        vals=[v for v,t in output]
        spans=[t for v,t in output]
    return vals,(clock()-a,b-a,spans)

def trial(inp,tk,exe,w,mode,policy):
    """Inputs arrive in groups, group k+1 arrives once k has finished."""
    title,raw,q=inp
    wire=m.wire
    bounds=[]
    results=[]
    packets=[]
    sizes=[]
    delivered=[]
    planned=[]
    service=[]
    t0=clock()
    rx=wire.Receiver(tk)
    rows=m.rank.split(raw)
    title_ids=tk.encode(title,add_special_tokens=False).ids
    static=(len(rows),title_ids)
    ready=clock()
    if policy=='eager':
        full=wire.frame(tk,[s for _,_,s in rows])
    after=clock()
    sent=set()
    for h in range(0,len(q),w):
        arrival=clock() if h else t0
        batch=q[h:h+w]
        t=clock()
        # A worker's selected positions are decided independently in snapshot.
        # Union assigns each new position to its first owner within the batch.
        jobs=[]
        work=[]
        if policy=='union':reserved=set()
        for number,fields,picked in batch:
            if policy=='eager':
                cols=()
                tasks=fields
            elif policy=='snapshot':
                cols=tuple(i for i in picked if i not in sent)
                tasks=fields+tuple(rows[i][2] for i in cols)
            else:
                cols=tuple(i for i in picked if i not in sent and i not in reserved)
                reserved.update(cols)
                tasks=fields+tuple(rows[i][2] for i in cols)
            jobs.append(tasks)
            work.append(cols)
        plan=clock()-t
        vals,spans=dispatch(tk,mode,exe,jobs)
        a=clock()
        for (number,fields,picked),positions,values in zip(batch,work,vals,strict=True):
            qids=values[:len(fields)]
            if policy=='eager':
                new=[(i,*rows[i][:2],full[i]) for i in picked if i not in sent]
            else:
                new=[(i,*rows[i][:2],ids) for i,ids in zip(positions,values[len(fields):],strict=True)
                     if i not in sent]
            sent.update(picked)
            buf=bytearray()
            wire.encode_frame(buf,static,new,(number,qids),picked)
            static=None
            msg=bytes(buf)
            packets.append(msg)
            results.append(rx.accept(msg))
            delivered.append(clock()-arrival)
        done=clock()
        # Retain references only. Sum token counts outside the timed pipeline.
        sizes.append((vals,work,batch))
        planned.append(plan)
        service.append(spans)
        bounds.append((done-arrival,done-a))
    end=clock()
    total=end-t0
    phases=[total,ready-t0,after-ready,sum(planned),sum(u[0] for u in service),
            sum(u[1] for u in service),sum(z[1] for z in bounds)]
    qcount=article_count=narticle=0
    if policy=='eager':
        article_count=sum(map(len,full))
        narticle=len(rows)
    for vals,work,batch in sizes:
        for values,cols,(_,fields,_) in zip(vals,work,batch,strict=True):
            assert len(values)==len(fields)+len(cols)
            qcount+=sum(len(z) for z in values[:len(fields)])
            article_count+=sum(len(z) for z in values[len(fields):])
            narticle+=len(cols)
    counts=(article_count,narticle,qcount,len(title_ids),len(packets),sum(map(len,packets)))
    return results,packets,counts,phases,delivered,service,bounds

def audit(trial_result,want):
    results,packets,counts,phases,delivered,service,bounds=trial_result
    target,sha,packet_sizes,work=want
    assert results==target
    assert [len(p) for p in packets]==packet_sizes
    assert m.data.sha(b''.join(packets))==sha
    assert counts[2]==work['query_ids'] and counts[3]==work['title_ids'] and counts[-1]==work['bytes']
    assert all(x>=0 for x in phases) and sum(phases[1:5])+phases[6]<=phases[0]
    worker_sum=union=queues=jobs=multi=overlap=workers=peak=0
    for dt,submit,spans in service:
        last=-1
        n=len({ident for x,y,ident,delay in spans})
        workers+=n
        multi+=int(n>1)
        events=[]
        area=0
        for a,b,ident,delay in sorted(spans):
            jobs+=1
            assert b>=a and delay>=0
            worker_sum+=b-a
            queues+=delay
            area+=max(0,b-max(a,last))
            last=max(b,last)
            events.extend([(a,1),(b,-1)])
        assert area<=dt
        union+=area
        depth=hi=0
        for t,delta in sorted(events):
            depth+=delta
            hi=max(hi,depth)
        peak=max(peak,hi)
        overlap+=int(hi>1)
    metrics=phases+[worker_sum,union,phases[4]-union,queues,jobs,len(bounds),multi,overlap,workers,peak]
    return counts,metrics,delivered,[z[0] for z in bounds]
METRICS=['total','start','upfront','planning','dispatch','submit_or_flatten','wire',
         'worker_sum','worker_union','outside_workers','queue_sum','jobs','groups',
         'multi_worker_groups','overlap_groups','worker_ids_per_group_sum','peak']
COUNTS=['article_ids','article_fields','query_ids','title_ids','packets','bytes']
def evaluate(inp,want,tk,exes,rng,reps=REPS):
    output={}
    order=CELLS.copy()
    for _ in range(reps):
        rng.shuffle(order)
        for cell in order:
            w,mode,policy=cell
            z=trial(inp,tk,exes[w],*cell)
            counts,metrics,latencies,groups=audit(z,want)
            name=identity(*cell)
            row=output.setdefault(name,{'work':counts,'runs':[]})
            assert row['work']==counts
            row['runs'].append([metrics,latencies,groups])
    for w,mode,policy in CELLS:
        a=output[identity(w,mode,policy)]['work']
        b=output[identity(w,'inline',policy)]['work']
        assert a==b
        if policy=='union' or w==1 and policy=='snapshot':
            assert a[0]==want[-1]['article_ids'] and a[1]==want[-1]['article_fields']
    return output
