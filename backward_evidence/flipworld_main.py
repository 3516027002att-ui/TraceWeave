"""Low-memory matched comparisons using audited native token indices."""
import flipworld_audit as audit
import flipworld_logic as f
import flipworld_measure as metric
from collections import Counter,defaultdict
from statistics import median
from time import perf_counter_ns as now,process_time
from random import Random
import sys,json,psutil,platform
BASE=audit.BASE
LOCK=BASE/'flipworld_lock.json'
OUT=BASE/'flipworld_results.json'
EXAMPLES=BASE/'flipworld_examples.json'
DETAILS=BASE/'flipworld_timings.jsonl'
SEED=3867214

def config():
    audit.check_lock()
    return dict(audit=audit.digest(audit.LOCK),seed=SEED,code={s:audit.digest(BASE/s) for s in
        ('flipworld_main.py','flipworld_measure.py')},
        unit='Document. 1 or 4 or all questions in original order. First available edit (2 worlds) or all singles incl original or all singles+pairs incl original. All questions x worlds compared. No manual annotation.',
        measures='One original CPU worker. Common native preparation and compile cost measured by audit pass, independent and shared scalar variants pre-receive tuple lists of worlds free. Mask method includes row/column construction. Shared/packed medians of 3 randomized interleaved runs for all, independent all questions in full condition once. Packed query and explicit bytes both timed. Include original world in timings, exclude it from change statistics. No tokenizer in benchmark worker. Micro aggregations, break-even by theory and raw rows.',
        reference='Audit file SHA checked. Independent full closure scan for all rewritten texts in audit. Scalar and bitset outputs byte compared and checked against audit masks. Where both edits touch one rule, both slots flipped. Source removal baseline drops whole sources touched by one or both changes. Also report all single-neutral pairs, including same-source. Collapse neither paired queries nor correlated worlds.')
def verify():
    assert json.loads(LOCK.read_text(encoding='utf8'))==config()
    previous=json.loads(audit.OUT.read_text(encoding='utf8'))
    assert previous['lock']==audit.digest(audit.LOCK) and previous['index']==audit.digest(audit.INDEX)
    return previous

def benchmark(p,ws,full,goalset,rng,indep):
    samples=defaultdict(list)
    reference=None
    for i in range(3):
        arms=['world','mask']
        if indep and i==0:arms.append('independent')
        rng.shuffle(arms)
        for item in arms:
            t=now()
            if item=='mask':
                result=f.solve(p,full)
                t1=now()
                compact=f.query(result,goalset)
                t2=now()
                new=f.unpack(result,goalset)
                t3=now()
                samples['compact'].append(t2-t)
                samples['closure'].append(t1-t)
                samples['read'].append(t2-t1)
                samples['expand'].append(t3-t2)
                samples['mask'].append((t1-t)+(t3-t2))
                assert len(compact)==len(goalset)
                del compact,result
            else:
                new=f.conventional(p,ws,goalset,item=='independent')
                samples[item].append(now()-t)
            if reference is None:reference=new
            else:assert new==reference
            del new
    return {key:median(z) for key,z in samples.items()},reference

def run():
    prev=verify()
    begin=now()
    cpu=process_time()
    output=defaultdict(Counter)
    examples={}
    rng=Random(SEED)
    stats=defaultdict(Counter)
    with audit.INDEX.open(encoding='utf8') as idx, DETAILS.open('w',encoding='utf8',newline='\n') as log:
        for j,(d,row) in enumerate(zip(audit.read(),idx,strict=True)):
            if j%100==0:
                sample=audit.mem()
                print(j,round((now()-begin)/1e9,2),sample,flush=True)
                if sample['rss']>140*2**20 or sample['available']<360*2**20: raise MemoryError()
            src=json.loads(row)
            cls,sp,q=f.prepare(d)
            assert src['id']==d['id'] and list(q)==list(src['q'])
            cs=[f.Change(*x[:5],x[5]=='-') for x in src['edits']]
            p=f.Program(cls,cs,q)
            mask=f.solve(p)
            assert f.query(mask,p.goals)==[(int(x,16),int(y,16)) for x,y in src['q'].values()]
            first=f.Program(cls,cs[:1],q)
            conditions=[('one',first,False),('single',p,False),('full',p,True)]
            rng.shuffle(conditions)
            detail=dict(id=d['id'],edits=len(cs),questions=len(q),rules=len(p.rules),
                         atoms=len(p.names),steps=mask[2],times={})
            for group,pr,full in conditions:
                ws=list(f.worlds(pr.n,full))
                order=[('q1',pr.goals[:1]),('q4',pr.goals[:4]),('all',pr.goals)]
                rng.shuffle(order)
                for width,goals in order:
                    key=group+'_'+width
                    times,rows=benchmark(pr,ws,full,goals,rng,key=='full_all')
                    detail['times'][key]=times
                    dest=output[key]
                    dest.update(times)
                    dest.update(documents=1,questions=len(goals),worlds=len(ws),cells=len(ws)*len(goals),
                                mask_wins=int(times['mask']<times['world']),compact_wins=int(times['compact']<times['world']))
                    if key=='full_all':
                        assert rows==f.unpack(mask,p.goals)
                        dropped=f.unpack(f.solve(p,True,True),p.goals)
                        metric.summarize(stats,examples,d,cls,sp,q,cs,ws,rows,dropped)
            log.write(json.dumps(detail,separators=(',',':'))+'\n')
    assert stats['single']['tested']+stats['pair']['tested']+stats['docs']['queries']==prev['counts']['query_checks']==output['full_all']['cells']
    for k in ('single','pair'):
        v=stats[k]
        assert v['tested']==v['changed']+v['unchanged']
        assert v['tested']==v['control_exact_state']+v['control_false_change']+v['control_missed_change']+v['both_changed_wrong_state']
    audit.write(EXAMPLES,examples)
    assert audit.mem()['peak']<140*2**20
    out=dict(benchmark_lock=audit.digest(LOCK),audit_lock=audit.digest(audit.LOCK),index=prev['index'],examples=audit.digest(EXAMPLES),
             details=audit.digest(DETAILS),python=sys.version,platform=platform.platform(),affinity=audit.P.cpu_affinity(),
             stats=stats,timings_ns=output,end=audit.mem(),seconds=(now()-begin)/1e9,cpu=process_time()-cpu)
    audit.write(OUT,out)
    print(stats['single'],stats['pair'],output['full_all'])
if __name__=='__main__':
    if sys.argv[1]=='freeze':audit.write(LOCK,config())
    elif sys.argv[1]=='run':run()
    else:raise ValueError(sys.argv)
