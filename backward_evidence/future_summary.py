"""Recompute aggregate statistics from locked successful records and raw samples."""
from collections import Counter,defaultdict
import json,sys,statistics
import future_confirm as fc
import future_verify as v
import future_joint as j
import continuation_bench as b
a=fc.a
OUT=a.BASE/'future_confirm_summary.json'
def timing(rows,field,methods):
    work=defaultdict(Counter)
    totals={}
    per_arm={}
    errors=Counter()
    for k in methods:
        dt=[]
        for row in rows:
            run=row[field]
            if k in run['caps']:
                errors[k]+=1
                continue
            assert len(run['samples'][k])==fc.REPS
            x=statistics.median(run['samples'][k])
            assert x==run['ns'][k]
            dt.append(x)
            w=run['work'][k]
            work[k].update(w)
            work[k]['all_lanes']+=sum(value for key,value in w.items() if key.endswith('_lanes'))
            work[k]['all_steps']+=sum(value for key,value in w.items() if key.endswith('_steps'))
        if dt:
            per_arm[k]=dict(n=len(dt),sum_ns=sum(dt),p50=b.quant(dt,.5),p95=b.quant(dt,.95),p99=b.quant(dt,.99))
    for x,y in [('reduced','union'),('cone','union'),('cone','reduced'),('reduced','separate')]:
        if x not in methods or y not in methods:continue
        totals[x+'_vs_'+y]=b.paired([(r[field]['ns'][x],r[field]['ns'][y]) for r in rows
                      if x in r[field]['ns'] and y in r[field]['ns']],seed=fc.SEED,samples=2000)
    return dict(arms=per_arm,paired=totals,work=work,errors=errors)
def study(rows):
    counts=Counter()
    modes=defaultdict(Counter)
    transitions=defaultdict(Counter)
    orders=defaultdict(Counter)
    check=Counter()
    for z in rows:
        n=len(z['edits'])
        counts.update(docs=1,edits=n,deletions=sum(x[-1]=='-' for x in z['edits']),
                      distinct=z['distinct'],extra_texts=z['extra_texts'])
        slices=z['rows']
        chk=z['checker']
        check.update(chk['one'])
        assert z['id']==chk['id'] and chk['consistent']
        for q in j.NAMES:
            item=slices[q]
            keep=item['keep']
            assert 0<=keep<1<<n and all(keep&x and x<(1<<n) for x in item['cuts'])
            assert v.minimum_hitting(item['cuts'])==keep
            if q in v.MODES:
                assert chk[q]['keep']==keep and chk[q]['cuts']==len(item['cuts'])
                check['replayed']+=chk[q]['replay'].get('replayed',0)
                check['scalar_variants_'+q]+=chk[q]['completions']
            w=modes[q]
            w.update(kept=keep.bit_count(),all=keep.bit_count()==n,none=not keep,
                     witnesses=len(item['cuts']),nonempty_inputs=len(item.get('inputs',{})),
                     compound=sum(x.bit_count()>1 for x in item['cuts']),
                     multi_docs=any(x.bit_count()>1 for x in item['cuts']))
            for x in item['cuts']:orders[q][str(x.bit_count())]+=1
            for i,t in enumerate(z['edits']):
                if keep>>i&1:w[t[2]]+=1;w['delete' if t[-1]=='-' else 'insert']+=1
        for lo,hi in zip(j.NAMES,j.NAMES[1:]):
            x,y=slices[lo]['keep'],slices[hi]['keep']
            assert x.bit_count()<=y.bit_count()
            transitions[lo+'_to_'+hi].update(increased=x.bit_count()<y.bit_count(),
                identical=x==y,swapped=bool(x&~y),same_size_swapped=x!=y and x.bit_count()==y.bit_count(),
                retired=(x&~y).bit_count(),additional=(y&~x).bit_count(),
                witness_against_old=any(not x&cut for cut in slices[hi]['cuts']))
    return dict(counts=counts,modes=modes,transitions=transitions,orders=orders,checks=check,
                precompiled=timing(rows,'timing',j.ARMS),raw=timing(rows,'raw',fc.RAW))
def recompute():
    meta=json.loads(fc.OUT.read_text(encoding='utf8'))
    lock=json.loads(fc.LOCK.read_text(encoding='utf8'))['protocol']
    assert meta['lock']==a.digest(fc.LOCK) and meta['trace']==a.digest(fc.TRACE)
    for k,sha in lock['code'].items():assert sha==a.digest(a.BASE/(k+'.py')),k
    out=dict(lock=meta['lock'],trace=meta['trace'],result=a.digest(fc.OUT),by_scope={})
    for split in ['delete','all']:
        rows=[]
        seen=set()
        failed=0
        for doc in v.records(fc.TRACE):
            assert doc['hash'] not in seen
            seen.add(doc['hash'])
            z=doc.get('scopes',{}).get(split)
            if not z:continue
            if 'error' in z:
                failed+=1
                continue
            assert doc['id']==z['id'] and z['split']==split
            rows.append(z)
        assert len(seen)==meta['counts']['unique']
        counts=meta['jobs'][split]
        assert len(rows)==counts['finished'] and failed==counts.get('failed',0)
        assert len(rows)+failed+counts.get('no_edits',0)==meta['counts']['ready']
        out['by_scope'][split]=study(rows)
        rows.clear()
    return out
def main():
    assert __debug__
    data=recompute()
    for split,val in data['by_scope'].items():
        print(split,val['counts'],[val['modes'][q]['kept'] for q in j.NAMES])
        for field in ['precompiled','raw']:print(field,val[field]['paired']['reduced_vs_union'])
    if '--write' in sys.argv:a.write(OUT,data)
    else:assert json.loads(OUT.read_text(encoding='utf8'))==data
if __name__=='__main__':main()
