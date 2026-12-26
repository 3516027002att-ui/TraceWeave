"""Post-audit stress experiment. Fixed 8-context pools even for 1/2/4 lanes.
Frozen ranker, full retrieval and end-to-end validation, no new labels or tuning.
"""
from commonpool_core import *
from openhop_protocol import frozen,model_path,gb,examples,tokenizer,save,BASE,sha,DIGEST
from openhop_wire import Full, greedy, lazy, direct
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from time import perf_counter_ns as ns,process_time_ns as cpu
import itertools,json,random,sys,platform,statistics,hashlib,psutil
from pathlib import Path
SEED=937447
def pick(n):
    src=list(examples('audit'))
    src.sort(key=lambda d:hashlib.sha256(b'OpenO1 common 4 '+d['id'].encode()).digest())
    return src[:n]
def suites(data,width):
    for i in range(0,len(data),8):
        chunk=data[i:i+8]
        assert len(chunk)==8
        contexts=tuple(d['context'] for d in chunk)
        for j in range(0,8,width):
            yield contexts,chunk[j:j+width]
def qs(chunk):return tuple(v['question'] for v in chunk)
def hf(name):return sha((BASE/name).read_bytes())
def sig(seq,msg):
    return sha(json.dumps((seq,msg[0],msg[1],msg[2]),ensure_ascii=False,separators=(',',':')).encode())
def reference(tk,mdl,contexts,chunk,labels,rows):
    c=merge(contexts)
    assert len(set(c['title']))==len(c['title'])
    ix=index(c);loc=locations(c)
    w=Full(tk,chunk[0]['question'],c)
    assert loc==w.loc
    for d in chunk:
        q=d['question']
        X=features(ix,q)
        p=mdl.predict(X,num_threads=1).tolist()
        rank=order(p)
        # Full common pool pretokenization reference; mutate question only.
        w.q=q;w.head=question(q);w.base=native(tk,w.head)
        kept=greedy(w,rank,(256,1024))
        pkt=kept,*w.verify(kept)
        assert pkt==lazy(tk,q,c,rank,(256,1024),'floor')==direct(tk,q,c,kept)
        gold=set(zip(d['supporting_facts']['title'],d['supporting_facts']['sent_id'],strict=True))
        ok=gold<={(c['title'][loc[k][0]],loc[k][1]) for k in kept}
        old_c=d['context']
        r0=order(mdl.predict(features(index(old_c),q),num_threads=1).tolist())
        msg0=lazy(tk,q,old_c,r0,(256,1024),'floor')
        old=labels[d['id']]
        assert [len(msg0[1]),len(msg0[2].encode()),list(msg0[0])]==old[1:]
        rows[d['id']]=(sig(rank,pkt),old[0],int(ok),len(rank),len(gold),len(pkt[1]),len(pkt[2].encode()))
        yield X,p,rank,pkt,receive(tk,pkt)
def validate(tk,mods,data,smoke):
    rows={};stats=defaultdict(Counter)
    labels={v[0]:v[-1]['skim'] for v in map(json.loads,(BASE/'openhop_cases.jsonl').read_bytes().splitlines())}
    count=Counter()
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i,(contexts,chunk) in enumerate(suites(data,8)):
            exp=list(reference(tk,mods[0],contexts,chunk,labels,rows))
            for k in (1,2,4,8):
                for offset in range(0,8,k):
                    part=chunk[offset:offset+k]
                    for arm in ARMS:
                        actual,op=run(tk,mods[:k],contexts,qs(part),arm,pool,True)
                        for v,(X,p,b,pkt,received) in zip(actual,exp[offset:offset+k],strict=True):
                            assert np.array_equal(v[-1][1],X) and v[-1][2]==p
                            assert v[0]==b and v[1]==pkt and v[2]==received
                            count.update(ranks=1,features=X.size,scores=len(p),ids=len(pkt[1]),bytes=len(pkt[2].encode()))
                        stats[str(k)+'/'+arm].update(op)
            if (i+1)%4==0:print("checked",i+1,"octets",flush=True)
    print(count,flush=True)
    assert len(rows)==len(data)
    return dict(rows=rows,costs=stats,comparisons=count,own=sum(z[1] for z in rows.values()),common=sum(z[2] for z in rows.values()))
def timing(tk,mods,data,checks,smoke):
    # Timer includes the merge and cold per-group caches, never disk or model load.
    # Only timer-independent verification/aggregation is outside the measured region.
    rounds=1 if smoke else 5
    rng=random.Random(SEED)
    tasks=[(k,par,m) for k in (1,2,4,8) for par in ([False] if k==1 else [True,False]) for m in ARMS]
    runs={};cpuruns={};groups={}
    # No pool creation per request. A distinct model wrapper is available per lane.
    with ThreadPoolExecutor(max_workers=8) as pool:
        for k,par,m in tasks:
            inp,chunk=next(suites(data,k))
            run(tk,mods[:k],inp,qs(chunk),m,pool if par else None)
        for r in range(rounds):
            rng.shuffle(tasks)
            group_order=list(range(len(data)//8));rng.shuffle(group_order)
            for k,par,m in tasks:
                key=str(k)+('/threads/' if par else '/batch/')+m
                vals=[0.]*(len(data)//8)
                syscpu=0
                for idx in group_order:
                    block=data[8*idx:8*idx+8]
                    for contexts,slice_ in suites(block,k):
                        questions=qs(slice_)
                        t0=cpu();t1=ns()
                        out,_=run(tk,mods[:k],contexts,questions,m,pool if par else None)
                        vals[idx]+=(ns()-t1)/1e6
                        syscpu+=(cpu()-t0)/1e6
                        for d,y in zip(slice_,out,strict=True):
                            assert sig(y[0],y[1])==checks['rows'][d['id']][0]
                        del out
                runs.setdefault(key,[]).append(sum(vals))
                cpuruns.setdefault(key,[]).append(syscpu)
                groups.setdefault(key,[]).append(vals)
            print('round',r+1,'of',rounds,'free MiB',psutil.virtual_memory().available>>20,flush=True)
    info={}
    for key,v in sorted(runs.items()):
        vals=np.median(np.array(groups[key]),axis=0)
        t=statistics.median(v)
        info[key]=dict(median_ms=t,ms_per_question=t/len(data),throughput_qps=len(data)*1000/t,
            elapsed_ms=v,process_ms=cpuruns[key],by_octet_ms=groups[key],p50_octet_ms=float(np.median(vals)),
            p95_octet_ms=float(np.quantile(vals,.95)))
        print(key,round(t/len(data),3),flush=True)
    return dict(n=len(data),rounds=rounds,methods=info)
def env():
    return dict(lock=frozen(),dataset=DIGEST,model=hf('openhop_skim.txt'),audit=hf('openhop_cases.jsonl'),
        files={n:hf(n) for n in ['commonpool_core.py','commonpool_bench.py']},
        seed=SEED,python=sys.version,host=platform.platform(),cpus=psutil.cpu_count(),
        scope='Post-audit exploratory stress. First 256 audit IDs sorted by SHA256 of OpenO1 common 4 + single space + ID. Every 8 consecutive source pools merged in first-occurrence order, dedup on title and exact body. Same common pool for all lane widths, group formation charged on every group, cold caches. Eager independent packet and 29-feature checks with thread barrier for every method. Wall timings on first 128 hashed questions, shuffled 5 trials per method, warm 8-worker thread pool, distinct one-thread CPU Booster wrappers, no disk, model load, metrics, or signature hash. Times include full ranking, scans, retrieval, UTF8 receipt and retokenization. Original distractor pools and published labels only as descriptive controls. No training.')
def main():
    assert __debug__
    stage=sys.argv[1];assert stage in ['smoke','check','timing']
    smoke=stage=='smoke'
    opts=env()
    tk=tokenizer();mods=[gb.Booster(model_file=str(model_path('skim'))) for _ in range(8)]
    src=pick(8 if smoke else 256)
    if stage!='timing':
        checks=validate(tk,mods,src,smoke)
        if not smoke:save('commonpool_check.json',dict(meta=opts,**checks))
        print('original/common',checks['own'],checks['common'],flush=True)
    else:
        checks=json.loads((BASE/'commonpool_check.json').read_bytes())
        assert checks['meta']==opts and list(checks['rows'])==[d['id'] for d in src]
    if stage!='check':
        a=timing(tk,mods,src[:128],checks,smoke)
        if not smoke:save('commonpool_time.json',dict(check=hf('commonpool_check.json'),meta=opts,**a))
if __name__=='__main__':main()
