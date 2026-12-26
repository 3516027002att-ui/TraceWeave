"""Low-memory article-level aggregation of the complete post-hoc replay."""
import readbatch_main as rb
import multiread_summary as ms
import json,sys,time,math
from collections import Counter,defaultdict
from statistics import median
s=rb.s
d=rb.d
m=rb.m
OUT=d.ROOT/'readbatch_summary.json'
def summary(values):
    return dict(n=len(values),mean=sum(values)/len(values),p50=median(values),p95=ms.qtile(values,.95),p99=ms.qtile(values,.99))
def comparison(a,b):
    fixed=ms.bootstrap(a,b)
    fixed['savings']=(1-fixed['ratio'])*100
    fixed['savings_ci']=[(1-z)*100 for z in reversed(fixed['ratio_interval'])]
    return fixed
def run():
    m.P.nice(m.psutil.BELOW_NORMAL_PRIORITY_CLASS)
    source=json.loads(rb.OUT.read_text(encoding='utf8'))
    lock=json.loads(rb.LOCK.read_text(encoding='utf8'))
    assert source['trace']==d.digest(rb.TRACE) and source['lock']==d.digest(rb.LOCK)
    assert rb.config()==lock['protocol']
    m.gate(light=True)
    rows=defaultdict(lambda:defaultdict(list))
    times=defaultdict(Counter)
    raw=defaultdict(Counter)
    work=defaultdict(Counter)
    latency=defaultdict(list)
    group_latency=defaultdict(list)
    after=defaultdict(list)
    rounds=defaultdict(Counter)
    stats=Counter()
    overlap=json.loads((d.ROOT/'multiread_overlap.json').read_text(encoding='utf8'))['bm25']['stream']
    with rb.TRACE.open(encoding='utf8') as trace, m.TRACE.open(encoding='utf8') as frozen:
        for i,(line,old) in enumerate(zip(trace,frozen,strict=True)):
            item=json.loads(line)
            z=json.loads(old)
            assert i==item['order'] and item['source']==z['source']
            n=item['queries']
            assert n==z['queries']
            t=z['methods']['bm25']['arms']['lazy']['work']
            stats.update(docs=1,questions=n)
            for w,mode,policy in s.CELLS:
                key=s.identity(w,mode,policy)
                cell=item['cells'][key]
                count=dict(zip(s.COUNTS,cell['work'],strict=True))
                assert all(count[k]==t[k] for k in ('title_ids','query_ids','bytes'))
                assert count['packets']==n
                assert cell['work']==item['cells'][s.identity(w,'inline',policy)]['work']
                if policy=='union' or w==1 and policy=='snapshot':
                    assert count['article_ids']==t['article_ids']
                if policy=='eager':assert count['article_fields']==z['sentences']
                work[key].update(count)
                runs=cell['runs']
                assert len(runs)==s.REPS
                stats.update(packets=n*s.REPS,bytes=t['bytes']*s.REPS,streams=s.REPS)
                for j,(met,requests,groups) in enumerate(runs):
                    assert len(requests)==n and len(groups)==math.ceil(n/w)
                    assert len(met)==len(s.METRICS)
                    assert all(x>=0 for x in met)
                    assert met[0]>=sum(groups)
                    assert met[4]==met[8]+met[9]
                    assert met[7]>=met[8]
                    assert met[12]==len(groups)
                    assert met[11]==(len(groups) if mode=='batch' else n)
                    assert 1<=met[16]<=w and met[13]<=len(groups) and met[14]<=met[13]
                    if mode!='thread':assert met[13]==met[14]==0 and met[16]==1
                    for g,group in enumerate(groups):
                        sl=requests[g*w:g*w+w]
                        assert sl==sorted(sl) and group>=sl[-1]
                    raw[key].update(dict(zip(s.METRICS,met,strict=True)))
                    rounds[key][j]+=met[0]
                vals=[median(v) for v in zip(*(r[0] for r in runs),strict=True)]
                for k,val in zip(s.METRICS,vals,strict=True):
                    times[key][k]+=val
                    rows[key][k].append(val)
                req=[median(v) for v in zip(*(r[1] for r in runs),strict=True)]
                groups=[median(v) for v in zip(*(r[2] for r in runs),strict=True)]
                latency[key].extend(req)
                after[key].extend(req[w:])
                group_latency[key].extend(groups)
                rows[key]['first'].append(req[0])
                rows[key]['first_group'].append(groups[0])
    assert dict(stats)==source['counts']
    result=dict(results=d.digest(rb.OUT),trace=source['trace'],lock=source['lock'],script=d.digest(__file__),
           counts=stats,units='ns. med: sum of within-article medians. Pooled latencies use median for each question across 7 rounds. Raw concurrency counters from all rounds. Intervals use paired article resampling, seed 81238.',
           cells={},paired={})
    assert len(rows)==len(s.CELLS)
    for w,mode,policy in s.CELLS:
        key=s.identity(w,mode,policy)
        v=raw[key]
        e=overlap[str(w)]
        assert work[key]['article_ids']==e[dict(snapshot='observed_snapshot',union='coalesced',eager='full')[policy]]
        met=times[key]
        stats=dict(average_workers=v['worker_ids_per_group_sum']/v['groups'],
            multi_worker_fraction=v['multi_worker_groups']/v['groups'],
            overlap_fraction=v['overlap_groups']/v['groups'],
            concurrency_on_span=v['worker_sum']/v['worker_union'],
            outside_fraction=v['outside_workers']/v['dispatch'],avg_queue_ns=v['queue_sum']/v['jobs'],
            mean_batch_size=work[key]['packets']*s.REPS/v['groups'])
        result['cells'][key]=dict(work=work[key],med=met,raw=v,round_total=rounds[key],
            article=summary(rows[key]['total']),first=summary(rows[key]['first']),first_group=summary(rows[key]['first_group']),
            request=summary(latency[key]),followup=summary(after[key]),group=summary(group_latency[key]),concurrency=stats,
            requests_per_s=work[key]['packets']*1e9/met['total'])
    def pair(a,b,method):
        key=a+'_vs_'+b+'_'+method
        result['paired'][key]=comparison(rows[a][method],rows[b][method])
    for w in s.W:
        for mode in s.MODES:
            a=s.identity(w,mode,'union')
            for policy in ('snapshot','eager'):
                b=s.identity(w,mode,policy)
                for key in ['total','first','first_group','dispatch','planning']:pair(a,b,key)
            if a!='1_inline_union':pair(a,'1_inline_union','total')
        for other in ['inline','batch']:
            pair(s.identity(w,'thread','union'),s.identity(w,other,'union'),'total')
    result['memory']=m.memory()
    m.dump(OUT,result)
    for w in s.W:
        for mode in s.MODES:
            a=s.identity(w,mode,'union')
            z=result['cells'][a]
            group=[result['cells'][s.identity(w,mode,p)]['med']['total']/1e6 for p in s.POLICIES]
            info=result['paired'][a+'_vs_'+s.identity(w,mode,'snapshot')+'_total']
            print(a,'ms',*[round(g,3) for g in group],'saved',round(info['savings'],2),
                [round(t,2) for t in info['savings_ci']],'p95 us',round(z['request']['p95']/1000),
                'overlap',round(z['concurrency']['concurrency_on_span'],3))
    print(result['memory'])
if __name__=='__main__':run()
