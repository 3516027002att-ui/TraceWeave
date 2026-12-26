"""Exploratory symmetric follow-up. Reuse the same pool for *all* article work.
The first group may include fewer questions than the number of available workers.
Both policies receive the same number of worker slots and identical LPT rule.
"""
import readbatch_main as rb
import readbatch_send as s
import multiread_summary as ms
from time import perf_counter_ns as now
from collections import Counter,defaultdict
from statistics import median
from pathlib import Path
import json,random,datetime,sys,psutil
m=rb.m
d=m.data
ROOT=d.ROOT
LOCK=ROOT/'readbatch_fused_lock.json'
OUT=ROOT/'readbatch_fused_results.json'
TRACE=ROOT/'readbatch_fused_trace.jsonl'
W=(1,2,4,8)
POLICIES=('snapshot','union','eager')
SEED=15523
REPS=7
METRICS=('total','plan','dispatch','wire','first','first_group','startup')
def protocol():
    return dict(after='Post hoc after the primary timing. Same frozen MultiRC ranks and requests. All source work assigned to a warm width-w pool, greedy longest-character fields first onto least-loaded job. Requests are indivisible question-plus-options. Assign source fields independently from question ownership, also when fewer questions than workers. No future queries available. Eager places all sentences into the first group along with questions. Snapshot includes every source position independently requested against the previous cache, union includes each once. All policies wait for the full batch before serialization. No nested parallelism. Same wire receiver and packet sequence. No tuning or filtering.',
        analysis='All 83 documents in original order. Time from source to receiver without reranking. Randomized cell order, 7 repetitions. Main comparison width 8 union vs eager, also report snapshot, widths 1/2/4. Article medians and paired 2000-document bootstrap, seed 81238.',
        primary_hash=d.digest(rb.LOCK),frozen=d.digest(m.LOCK),script=d.digest(__file__),seed=SEED,repeats=REPS,
        widths=list(W),policies=list(POLICIES),metrics=list(METRICS))
def run_one(inp,tk,exe,w,policy):
    title,raw,qs=inp
    t0=now()
    rows=m.rank.split(raw)
    static=(len(rows),tk.encode(title,add_special_tokens=False).ids)
    rx=m.wire.Receiver(tk)
    msgs=[]
    outputs=[]
    sent=set()
    cache={}
    timings=[]
    qtimes=[]
    produced=[]
    startup=now()-t0
    for h in range(0,len(qs),w):
        arr=now() if h else t0
        start=now()
        batch=qs[h:h+w]
        # Shard source sentences independently; this allows early encoding
        # to use all cores even if the first group contains few questions.
        if policy=='eager':
            positions=list(range(len(rows))) if not h else []
        else:
            positions=[i for _,_,p in batch for i in p if i not in sent]
            if policy=='union':positions=list(dict.fromkeys(positions))
        costs=[sum(map(len,fields)) for _,fields,_ in batch]
        jobs=[list(fields) for _,fields,_ in batch]
        jobs.extend([] for _ in range(w-len(jobs)))
        costs.extend(0 for _ in range(w-len(costs)))
        slots=[]
        for i in sorted(positions,key=lambda i:-len(rows[i][2])):
            lane=costs.index(min(costs))
            slots.append((i,lane,len(jobs[lane])))
            jobs[lane].append(rows[i][2])
            costs[lane]+=len(rows[i][2])
        while not jobs[-1]:jobs.pop()
        planned=now()
        result,span=s.dispatch(tk,'thread',exe,jobs)
        encoded=now()
        for i,lane,k in slots:
            cache[i]=result[lane][k]
        for j,(number,fields,picked) in enumerate(batch):
            qids=result[j][:len(fields)]
            new=[(i,*rows[i][:2],cache[i]) for i in picked if i not in sent]
            sent.update(picked)
            buf=bytearray()
            m.wire.encode_frame(buf,static,new,(number,qids),picked)
            static=None
            msg=bytes(buf)
            msgs.append(msg)
            outputs.append(rx.accept(msg))
            qtimes.append(now()-arr)
        done=now()
        timings.append((planned-start,encoded-planned,done-encoded,done-arr))
        produced.append((slots,result))
    elapsed=now()-t0
    met=[elapsed,*[sum(v[i] for v in timings) for i in range(3)],qtimes[0],timings[0][3],startup]
    count=sum(len(values[lane][k]) for slots,values in produced for i,lane,k in slots)
    return met,qtimes,count,msgs,outputs

def measure():
    assert json.loads(LOCK.read_text(encoding='utf8'))['protocol']==protocol()
    assert not TRACE.exists() and not OUT.exists()
    assert json.loads(rb.LOCK.read_text(encoding='utf8'))['protocol']==rb.config()
    m.P.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    print('guard',rb.guard(True))
    tk=m.tokenizers.Tokenizer.from_file(str(m.TOKEN))
    rng=random.Random(SEED)
    order=[(w,p) for w in W for p in POLICIES]
    counts=Counter()
    controls=json.loads((ROOT/'readbatch_summary.json').read_text(encoding='utf8'))['cells']
    loads=[]
    with s.pools() as pools, TRACE.open('x',encoding='utf8',newline='\n') as sink, m.TRACE.open(encoding='utf8') as old, rb.TRACE.open(encoding='utf8') as previous:
        for j,(doc,line,orig) in enumerate(zip(d.iter_docs('dev'),old,previous,strict=True)):
            if j%10==0:
                loads.append([j,*rb.guard()])
                print(j,loads[-1],flush=True)
            z=json.loads(line)
            prior=json.loads(orig)
            assert z['source']==prior['source']
            inp,(target,sha,sizes,work)=s.prepare(doc,z)
            n=len(target)
            rec=defaultdict(list)
            if not j:
                for w,p in order:run_one(inp,tk,pools[w],w,p)
            for _ in range(REPS):
                rng.shuffle(order)
                for w,p in order:
                    met,qtimes,article,msgs,decoded=run_one(inp,tk,pools[w],w,p)
                    name=s.identity(w,'thread',p)
                    assert decoded==target and [len(msg) for msg in msgs]==sizes
                    assert sha==d.sha(b''.join(msgs))
                    assert article==prior['cells'][name]['work'][0]
                    rec[name].append([met,qtimes,article])
                    counts.update(streams=1,packets=n,bytes=work['bytes'])
            counts.update(docs=1,questions=n)
            sink.write(json.dumps(dict(source=z['source'],cells=rec),separators=(',',':'))+'\n')
    mem=m.memory()
    del tk
    rows=defaultdict(lambda:defaultdict(list))
    q=defaultdict(list)
    totals=Counter()
    with TRACE.open(encoding='utf8') as src:
        for line in src:
            for name,record in json.loads(line)['cells'].items():
                assert len(record)==REPS
                for k,v in zip(METRICS,zip(*(r[0] for r in record),strict=True),strict=True):
                    rows[name][k].append(median(v))
                q[name].extend(median(v) for v in zip(*(r[1] for r in record),strict=True))
                totals[name]+=record[0][2]
    cells={}
    for name,t in rows.items():
        assert totals[name]==controls[name]['work']['article_ids']
        cells[name]=dict(sum_med={k:sum(v) for k,v in t.items()},article_ids=totals[name],
             request_p50=median(q[name]),request_p95=ms.qtile(q[name],.95))
    comp={}
    for w in W:
        a=s.identity(w,'thread','union')
        for policy in ('snapshot','eager'):
            b=s.identity(w,'thread',policy)
            key=f'{w}_vs_{policy}'
            comp[key]=ms.bootstrap(rows[a]['total'],rows[b]['total'])
            print(key,cells[a]['sum_med']['total']/1e6,cells[b]['sum_med']['total']/1e6,comp[key]['ratio'],comp[key]['ratio_interval'])
    m.dump(OUT,dict(lock=d.digest(LOCK),trace=d.digest(TRACE),counts=counts,cells=cells,compared=comp,
                    loads=loads,memory=mem))
    print(counts,mem)
if __name__=='__main__':
    if sys.argv[1]=='freeze':
        assert not LOCK.exists()
        m.dump(LOCK,dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),protocol=protocol()))
        print(d.digest(LOCK))
    elif sys.argv[1]=='run':measure()
    else:raise ValueError()
