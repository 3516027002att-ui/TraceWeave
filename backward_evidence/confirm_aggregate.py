"""Descriptive post-run aggregation. Preserves precommitted outcomes and all failures."""
import confirm_main as m
import json,math,random
from collections import Counter,defaultdict
from statistics import median
from pathlib import Path
a=m.a
DIR=a.BASE
OUT=DIR/'confirm_summary.json'
def percentile(vals,q):
    s=sorted(vals)
    return s[max(0,math.ceil(len(s)*q)-1)]
def compare(pairs,seed=580133,bootstrap=False):
    if not pairs:return {}
    x,y=zip(*pairs)
    out=dict(docs=len(pairs),a=sum(x),b=sum(y),ratio=sum(x)/sum(y),wins=sum(i<j for i,j in pairs),
             p50_a=median(x),p50_b=median(y),p95_a=percentile(x,.95),p95_b=percentile(y,.95),
             p99_a=percentile(x,.99),p99_b=percentile(y,.99),max_a=max(x),max_b=max(y))
    if bootstrap:
        rng=random.Random(seed)
        ratios=[]
        for _ in range(1000):
            xi=yi=0
            for u,v in rng.choices(pairs,k=len(pairs)):
                xi+=u
                yi+=v
            ratios.append(xi/yi)
        out.update(bootstrap_95=[percentile(ratios,.025),percentile(ratios,.975)])
    return out
def summarize(records):
    totals=Counter()
    size=Counter()
    work=defaultdict(lambda:defaultdict(Counter))
    times=defaultdict(lambda:defaultdict(Counter))
    pairs=defaultdict(list)
    events=Counter()
    violations=[]
    per_width=defaultdict(Counter)
    bad=[]
    top=[]
    for name,z in records:
        n=z['n']
        size[n]+=1
        total=z['goals']
        final=z['rows'][str(total)]
        stream=z['work']['stream']['proof']
        lanes=z['work']['stream']['pair']
        cube='cube' in z['times']['stream']
        band='0-10' if n<=10 else '11-16' if n<=16 else '17-20' if n<=20 else '21+'
        totals.update(documents=1,goals=total,n=n,stages=len(z['stages']),questions=z['queries'],
                      flat=not stream.get('fallback'),cycles=bool(stream.get('cycle_fallback')),
                      final_unsafe=bool(final['violation']),singletons=sum(v.bit_count()==1 for v in final['cuts']),
                      final_extra=len(final['cuts'])-sum(v.bit_count()==1 for v in final['cuts']),
                      final_kept=final['keep'].bit_count(),protected_deletions=sum(op=='-' and bool(final['keep']&(1<<i)) for i,(_,op) in enumerate(z['edits'])),
                      final_separate=final.get('separate',0).bit_count(),separate_loses=final.get('separate',0).bit_count()>final['keep'].bit_count(),
                      final_high=any(v.bit_count()>2 for v in final['cuts']),final_cuts=len(final['cuts']),
                      unsafe_any=any(row['violation'] for row in z['rows'].values()),
                      all_1_4_8_plus=len(z['stages'])==4,cube=cube,each=len(z['each_kept']))
        for k,vals in z['times'].items():
            for arm,t in vals.items():
                times[k][arm].update(docs=1,ns=t)
                if k in z['work']:work[k][arm].update(z['work'][k][arm])
                if arm=='proof' or 'proof' not in vals:continue
                xy=(vals['proof'],t)
                pairs[k+'_'+arm].append(xy)
                if k=='stream':
                    pairs[k+'_'+arm+'_'+band].append(xy)
                    if cube:pairs['matched_'+arm].append(xy)
                    if stream.get('fallback'):pairs['conflict_'+arm].append(xy)
                    else:pairs['direct_'+arm].append(xy)
        dt=z['times']['stream']
        top.append([dt.get('proof',0)-dt.get('pair',0),name,n,dt.get('proof'),dt.get('pair'),
                    stream.get('operations',0),stream.get('cycle_fallback',0)])
        for w,row in z['rows'].items():
            k=row['keep']
            chart=per_width[w]
            chart.update(docs=1,kept=k.bit_count(),pairs_unsafe=int(bool(row['violation'])))
            if row['violation']:
                mask=row['violation']
                events['violation_order_'+str(mask.bit_count())]+=1
                violations.append([name,int(w),z['goals'],n,row['pair'],mask,k,
                                    [op for j,op in enumerate(z['edits']) if mask&(1<<j)]])
        for left,right in zip(z['each_kept'],z['each_kept'][1:]):
            events.update(adjacent=1,equal=left==right,grows=left!=right and not(left&~right),
                          exchanges=bool(left&~right))
        for sched,errors in z['caps'].items():
            if errors:bad.append([name,sched,errors])
    summary={key:compare(rows,bootstrap=key in ('stream_pair','each_pair','raw_pair','final_pair'))
             for key,rows in pairs.items()}
    return dict(totals=totals,sizes=size,work=work,times=times,events=events,matched=summary,examples=violations,
                per_width=per_width,caps=bad,largest_slowdowns=sorted(top,reverse=True)[:12])
def main():
    m.guard()
    info=json.loads(m.OUT.read_text(encoding='utf8'))
    assert info['trace']==a.digest(m.TRACE)
    assert info['lock']==a.digest(m.LOCK)
    assert m.config()==json.loads(m.LOCK.read_text(encoding='utf8'))['protocol']
    report=dict(input=a.digest(m.OUT),trace=info['trace'],lock=info['lock'],summary_script=a.digest(Path(__file__)),
        note='After-run descriptive strata and paired bootstrap. Percentile interval from 1000 draws with replacement of documents. Ratio numerator proof. Each resampling preserves all stages of one original theory. This describes sensitivity to document mix, not new machine timing trials or control for task templates.')
    for key,split in info['datasets'].items():
        if 'scope' not in split:continue
        for scope,y in split['scope'].items():
            with m.TRACE.open(encoding='utf8') as file:
                out=summarize((row['id'],row['scopes'][scope]) for line in file
                    if (row:=json.loads(line))['dataset']==key and scope in row['scopes'])
            assert out['totals']['documents']==y['finished']
            assert out['totals']['final_kept']==y['kept']
            report[key+'_'+scope]=out
            print(key,scope,out['totals'],out['events'])
            for k,t in out['times'].items():
                print(k,{a:round(v['ns']/1e6,2) for a,v in t.items()})
            print('boot',{k:v['bootstrap_95'] for k,v in out['matched'].items() if 'bootstrap_95' in v})
    a.write(OUT,report)
if __name__=='__main__':main()
