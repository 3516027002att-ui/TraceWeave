"""Exploratory measurement on previously opened D5. No preregistration."""
from collections import Counter,defaultdict
from statistics import median
import json,random,sys,time
from time import perf_counter_ns as now
import flipworld_audit as a
import flipworld_logic as f
import robust_cases as rc
import robust_prune as rp
import robust_logic as r
import continuation_logic as c

SEED=990693
REPS=5
ALL=('given',)+c.MODES
PREFIX=a.BASE/'continuation_trace.jsonl'
RUN=a.BASE/'continuation_results.json'
OLD=a.BASE/'robust_finish_trace.jsonl'
def guards():
    x=a.mem()
    if x['rss']>300*2**20 or x['available']<250*2**20:raise MemoryError(x)
    return x

def make_row(name,p,g,cs,split,rng,original=None,reps=REPS):
    order=['local','dense']
    samples=defaultdict(list)
    result=None
    ref=None
    exception=None
    for rep in range(reps):
        rng.shuffle(order)
        for arm in order:
            if arm=='dense' and exception:continue
            t=now()
            if arm=='local':
                z,work=c.solve(p)
            else:
                try:z,dwork=c.direct(p)
                except r.Limit as ex:
                    exception=str(ex)
                    continue
            samples[arm].append(now()-t)
            if arm=='local':
                if result is not None:assert result==z
                result=z
            else:
                if ref is not None:assert ref==z
                ref=z
    if ref is not None:
        assert ref=={mode:pair[0] for mode,pair in result.items()},(name,split,ref,result)
    given,gw=rp.solve(p,g)
    if original is not None:
        assert given==original['keep']
        given_cuts=original['cuts']
    else:
        forced,_=rp.forced(p,g)
        pending,_=rp.uncertain(p,g,forced)
        given_cuts=list(r.lowbits(forced))
        if pending:
            b=r.BDD(p.n)
            for bit in given_cuts:b.flips[bit.bit_length()-1]=0
            b,root,*_=r.diagram(p,pending,b)
            extra,cuts=b.cuts(root)
            assert given==forced|extra
            given_cuts.extend(cuts)
    rows={'given':dict(keep=given,cuts=given_cuts)}
    inverse={i:atom for atom,i in p.names.items()}
    for mode,(keep,why) in result.items():
        cuts=list(why)
        rows[mode]=dict(keep=keep,cuts=cuts,inputs={str(x):[inverse[i] for i in body]
                            for x,body in why.items() if body})
        assert all(keep&x for x in cuts)
        assert r.cover(tuple(sorted(cuts,key=lambda x:(x.bit_count(),x))))[0]==keep
    checks=[rows[k]['keep'].bit_count() for k in ALL]
    assert work['original_conflict'] or sorted(checks)==checks
    return dict(id=name,split=split,edits=[x.export() for x in cs],questions=len(p.goals),goals=len(g),
                atoms=len(p.names),ground_clauses=len(p.rules)+len(p.facts),
                rows=rows,work=work,dense=dwork if ref is not None else None,
                dense_exception=exception,times_ns={k:median(v) for k,v in samples.items()})

def account(row,totals,permode,transitions,by_size):
    rows=row['rows']
    n=len(row['edits'])
    n_del=sum(t[-1]=='-' for t in row['edits'])
    totals.update(documents=1,n=n,delete=n_del,insert=n-n_del,
                  questions=row['questions'],goals=row['goals'],atoms=row['atoms'],
                  ground=row['ground_clauses'],local_ns=row['times_ns']['local'])
    totals.update(row['work'])
    work=row['work']
    totals['local_lanes']+=sum(work.get(k,0) for k in ['single_lanes','inputs','core_lanes','loss_lanes'])
    totals['local_steps']+=sum(v for k,v in work.items() if k.endswith('_steps'))
    if row['dense'] is not None:
        totals.update({'dense_'+k:v for k,v in row['dense'].items()})
        totals.update(paired=1,local_matched_ns=row['times_ns']['local'],dense_ns=row['times_ns']['dense'],
                      local_wins=int(row['times_ns']['local']<row['times_ns']['dense']))
        key=str(n-work['single_forced'])
        by_size[key].update(documents=1,local_ns=row['times_ns']['local'],dense_ns=row['times_ns']['dense'],
                            lanes=row['dense']['lanes'])
    else:totals['dense_overflow']+=1
    for mode in ALL:
        v=rows[mode]
        k=v['keep'];count=k.bit_count()
        d=permode[mode]
        d.update(keep=count,all_kept=int(count==n),none_kept=int(not count),
                 cuts=len(v['cuts']),singleton=sum(x.bit_count()==1 for x in v['cuts']),
                 compound=sum(x.bit_count()>1 for x in v['cuts']),
                 compound_docs=int(any(x.bit_count()>1 for x in v['cuts'])),
                 future_evidence=len(v.get('inputs',{})))
        for i,t in enumerate(row['edits']):
            if k>>i&1:
                d[t[2]]+=1
                d['delete' if t[-1]=='-' else 'insert']+=1
    for l,t in zip(ALL,ALL[1:]):
        p,q=rows[l]['keep'],rows[t]['keep']
        transitions[l+'_to_'+t].update(grew=int(q.bit_count()>p.bit_count()),equal=int(q.bit_count()==p.bit_count()),
                       shrank=int(q.bit_count()<p.bit_count()),new=(q&~p).bit_count(),
                       retired=(p&~q).bit_count(),swap=int(bool(p&~q)),same=int(p==q),
                       lower_failure_proven=int(any(not x&p for x in rows[t]['cuts'])))
def aggregate(path):
    seen=set()
    results={}
    with path.open(encoding='utf8') as fh:
        for line in fh:
            row=json.loads(line)
            key=row['split'],row['id']
            assert key not in seen
            seen.add(key)
            data=results.setdefault(row['split'],dict(totals=Counter(),modes=defaultdict(Counter),
                        transitions=defaultdict(Counter),time_by_free=defaultdict(Counter)))
            account(row,*data.values())
    return results
def main():
    old={}
    with OLD.open(encoding='utf8') as fh:
        for line in fh:
            z=json.loads(line)
            old[z['split'],z['id']]=z['rows']['all']
    rng=random.Random(SEED)
    begin=time.perf_counter()
    t=time.process_time()
    with PREFIX.open('w',encoding='utf8',newline='\n') as fh:
        for split in ('delete','all'):
            for j,(name,p,g,cs,cls,q) in enumerate(rc.real(split)):
                if j%200==0:print(split,j,guards())
                if not p.n:continue
                row=make_row(name,p,g,cs,split,rng,old.pop((split,name)))
                fh.write(json.dumps(row,separators=(',',':'))+'\n')
    assert not old
    data=aggregate(PREFIX)
    assert data['delete']['totals']['documents']==421 and data['all']['totals']['documents']==948
    stats=dict(exploratory=True,version=sys.version,source=a.digest(a.DATA),coordinates=a.digest(a.INDEX),
               old_given=a.digest(OLD),code={x:a.digest(a.BASE/(x+'.py')) for x in ('continuation_main',
               'continuation_logic','robust_prune','robust_logic','robust_cases','proofext_logic','flipworld_logic')},
               seed=SEED,repetitions=REPS,clock='median of shuffled per document, excluding given query solve and audits',
               trace=a.digest(PREFIX),splits=data,seconds=time.perf_counter()-begin,cpu=time.process_time()-t,mem=guards())
    a.write(RUN,stats)
    for k,v in data.items():print(k,v['totals'],v['modes'],v['transitions'])
if __name__=='__main__':main()
