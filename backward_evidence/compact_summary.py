"""Locked read-only statistical reduction and replay of all independent proofs."""
import sys,random,json,hashlib
from collections import Counter,defaultdict
from statistics import median
from pathlib import Path
import compact_confirm as c
from compact_confirm import v,j,a,base,va
b=base.bench
OUT=c.D/'compact_confirm_summary.json'
def check_record(doc,t,domain):
    assert t['id']==doc['id'] and t['split']==domain
    assert t['validation']==va.verify(doc,t)
    rng=random.Random(c.seed(check_record.ds,check_record.i,domain))
    for k,arms in [('solver',c.ARMS),('raw',c.RAW)]:
        data=t[k]
        methods=arms.copy()
        for i in range(c.REPS):
            rng.shuffle(methods)
            if not i:assert [q for q in methods if q not in data['caps']]==list(data['samples'])
        assert {q:median(vals) for q,vals in data['samples'].items()}==data['ns']
        assert all(len(vals)==c.REPS and min(vals)>=0 for vals in data['samples'].values())
        assert set(data['caps']).isdisjoint(data['samples'])
        assert set(arms)==set(data['caps'])|set(data['ns'])
    return True
def brief(t):
    w=t['solver']['work']
    v0=w.get('mix8192',w.get('complete',{}))
    group='small' if not v0.get('sparse') else ('both_sparse' if w.get('complete',{}).get('sparse') else 'switch')
    desc={}
    for q,r in w.items():
        desc[q]=[sum(x for name,x in r.items() if name.endswith(k)) for k in ['_lanes','_steps']]
        desc[q]+=[r.get(k,0) for k in ['tested','disputed','bdds','residual_nodes','cubes','sparse','contexts','full_product']]
    return (t['solver']['ns'],t['raw']['ns'],desc,group)
def ratios(rows,idx=0,top='mix8192',bottom='complete',interval=False,trim=False):
    pairs=[(x[idx][top],x[idx][bottom]) for x in rows if top in x[idx] and bottom in x[idx]]
    if trim:pairs=sorted(pairs,key=lambda p:p[1])[:int(len(pairs)*.95)]
    if not pairs:return dict(n=0)
    new,old=zip(*pairs)
    result=dict(n=len(pairs),a_ns=sum(new),b_ns=sum(old),ratio=sum(new)/sum(old),
      p50_ratio=median(i/k for i,k in pairs),wins=sum(i<k for i,k in pairs),ties=sum(i==k for i,k in pairs),
      p95_a=b.quant(new,.95),p95_b=b.quant(old,.95),p99_a=b.quant(new,.99),p99_b=b.quant(old,.99),
      p50_a=b.quant(new,.5),p50_b=b.quant(old,.5))
    if interval:result.update(b.paired(pairs))
    return result
def report(rows):
    ret={}
    for i,field in enumerate(['solver','raw']):
        primary=ratios(rows,i,interval=True)
        subset={k:ratios([t for t in rows if t[3]==k],i) for k in ['small','switch','both_sparse']}
        part=dict(primary=primary,regions=subset,trimmed=ratios(rows,i,trim=True))
        if field=='solver':
            part['secondary']={q:ratios(rows,i,bottom=q) for q in ['singles','sparse','separate']}
            part['filter']=ratios(rows,i,top='sparse',bottom='singles')
        ret[field]=part
    keys=['lanes','steps','tested','disputed','bdds','residual_nodes','cubes','sparse','contexts','product']
    ret['effort']={k:dict(zip(keys,map(sum,zip(*(w[k] for u,h,w,g in rows if k in w and 'mix8192' in w and 'complete' in w)))))
                   for k in ['mix8192','complete','sparse','singles']}
    return ret
def analyze():
    assert __debug__
    run=json.loads(c.RUN.read_text(encoding='utf8'))
    assert run['lock']==a.digest(c.LOCK) and run['trace']==a.digest(c.TRACE) and run['log']==a.digest(c.HISTORY)
    assert json.loads(c.LOCK.read_text(encoding='utf8'))['protocol']==c.protocol()
    old=c.excluded()
    assert len(old)==run['past']
    pool=defaultdict(list)
    stats=defaultdict(Counter)
    tests=defaultdict(Counter)
    kept=defaultdict(Counter)
    failure=[]
    start=iter(v.records(c.TRACE))
    unique=set()
    for ds,member in c.MEMBERS.items():
        p=c.rawpath(member)
        assert v.digest(p)==run['input'][ds]['sha256']
        check_record.ds=ds
        s=stats[ds]
        for i,doc in enumerate(v.records(p)):
            check_record.i=i
            row=next(start)
            h=base.prior.key(doc) if doc.get('theory') else None
            assert row['dataset']==ds and row['hash']==h and row['line']==i and row['id']==doc['id']
            assert len(doc.get('questions',{}))==row['questions']
            s.update(rows=1,raw_queries=row['questions'])
            skip='missing' if not h else 'past' if h in old else 'duplicate' if h in unique else ''
            assert skip==row.get('skip','')
            if skip:s[skip]+=1;continue
            unique.add(h)
            if 'error' in row:
                s['failed']+=1
                failure.append([ds,i,'parent',row['error'][:2]])
                continue
            s.update(unique=1,tokens=row['tokens'],edits=row['edits'],deletions=row['deletions'],queries=row['questions'])
            for domain,edits in [('delete',row['deletions']),('all',row['edits'])]:
                group=ds+'_'+domain
                t=tests[group]
                if not edits:
                    assert domain not in row['scopes']
                    t['no_edits']+=1
                    continue
                data=row['scopes'][domain]
                t.update(eligible=1)
                if 'error' in data:
                    failure.append([ds,i,domain,data['error'][:2]])
                    t['error']+=1
                    continue
                assert len(data['edits'])==edits
                assert check_record(doc,data,domain)
                t.update(success=1,edits=edits,compound=data['compound'],questions=row['questions'],distinct=data['distinct'])
                for k0 in ['solver','raw']:
                    for key in data[k0]['caps']:t[f'{k0}_caps_{key}']+=1
                for q in j.NAMES:
                    kept[group][q]+=data['rows'][q]['keep'].bit_count()
                    t.update({f'check_{x}':y for x,y in data['validation'][q].items() if x in ['documents','branched','cuts','nodes']})
                item=brief(data)
                pool[group].append(item)
                pool['both_'+domain].append(item)
        print(ds,s,flush=True)
    assert next(start,None) is None and len(unique)==run['unique'] and sum(t['rows'] for t in stats.values())==run['rows']
    assert len(set((ds,i) for ds,i,_,_ in failure))==run['errors']
    comp={}
    for k,items in pool.items():
        comp[k]=report(items)
        print(k,kept.get(k,{}),[comp[k][m]['primary'] for m in ['solver','raw']],flush=True)
    return dict(run=a.digest(c.RUN),trace=a.digest(c.TRACE),lock=a.digest(c.LOCK),data=stats,scopes=tests,kept=kept,failed=failure,timing=comp)
if __name__=='__main__':
    result=analyze()
    if '--write' in sys.argv:
        assert not OUT.exists()
        a.write(OUT,result)
    else:assert result==json.loads(OUT.read_text(encoding='utf8'))
