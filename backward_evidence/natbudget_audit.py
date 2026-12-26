"""Independent enumeration, wire-only execution and controlled target workloads."""
from natbudget_main import (BASE,DEFAULT,SEED,LEVELS,rows,data,Tokenizer,Cost,split,query,Graph,
                            references,align,extract,replay,random,Counter,defaultdict,json,sys,
                            now,median,process_time,sha256,make,indices,exact,individual,canonical,greedy)
from natbudget_select import candidates
from natbudget_pool import (pool_exact,encode,verify,receive,emit_pool,prefix,measure,
                            pool_lexical,bm25,unpack)
from itertools import product

MODES=('independent','refill','greedy','mapped','pool_bm25','pool','prefix','full')
LOADS=('distinct12','signed16')
B=3000


def exhaustive(options,cost,cap):
    """Enumerate assignments and re-count costs directly with elementary sums."""
    a=b=None
    tests=0
    for plan in product(*((0,*opts) for opts in options)):
        tests+=1
        union=links=count=0
        for m in plan:
            union|=m
            links+=m.bit_count()
            count+=int(bool(m))
        x=sum(cost.tok[i] for i in indices(union))
        y=sum(cost.nbytes[i] for i in indices(union))
        if x<=cap[0] and y<=cap[1]:
            val=(-count,x,y,union)
            if b is None or val<b:
                b=val
        if x+links<=cap[0] and y+2*links<=cap[1]:
            val=(-count,x+links,y+2*links,plan)
            if a is None or val<a:
                a=val
    assert a[-1]==exact(options,cost,cap)[0] and b[-1]==pool_exact(options,cost,cap)
    return tests


def paired(rows0,seed):
    rng=random.Random(seed)
    vals=sorted(sum(z[0] for z in v)/sum(z[1] for z in v)
                for v in (rng.choices(rows0,k=len(rows0)) for _ in range(B)))
    return dict(delta_pp=100*sum(z[0] for z in rows0)/sum(z[1] for z in rows0),
                interval_pp=[100*vals[int(B*p)] for p in (.025,.975)],
                wins=sum(d>0 for d,_ in rows0),ties=sum(d==0 for d,_ in rows0),losses=sum(d<0 for d,_ in rows0))


def prep(row):
    r=list(row['questions'].values())
    random.Random(SEED+row['id']).shuffle(r)
    separate={}
    for q in r:
        separate.setdefault(query(q['question'])[:2],q)
    assert len(separate)>=12
    return dict(distinct12=tuple(separate.values())[:12],signed16=tuple(r[:16]))


def score(answers,qs,qrows,official,refs,cache):
    rep=Counter()
    for (pred,used),q,row,opts in zip(answers,qs,qrows,refs):
        label=row['answer']
        rep['proved']+=label!='Unknown'
        rep['unknown']+=label=='Unknown'
        rep['wrong_on_unknown']+=label=='Unknown' and pred!='Unknown'
        rep['answered']+=bool(used)
        rep['traversals']+=len(used)
        if not used:
            continue
        s,w,_=query(q)
        if (used,s) not in cache:
            cache[used,s]=replay(official,frozenset(used),s)
        complete=any(opt<=frozenset(used) for opt in opts)
        valid=w in cache[used,s]
        rep['reference']+=complete
        rep['formal']+=valid
        rep['confirmed']+=pred==label and label!='Unknown' and complete and valid
    return rep


def latency(text,qs,tk,model,cap,control,bench):
    modes=('independent','mapped','pool','prefix','full')
    trials=defaultdict(list)
    for k in range(5):
        for mode in modes[k:]+modes[:k]:
            t0=now()
            wire,size=encode(text,qs,tk,model,mode,cap)
            t1=now()
            ans=receive(wire,model)
            t2=now()
            assert (wire,size,ans)==control[mode]
            trials[mode+'_tx'].append(t1-t0)
            trials[mode+'_rx'].append(t2-t1)
            trials[mode+'_both'].append(t2-t0)
            if mode in ('mapped','pool'):
                t3=now()
                repeated=receive(wire,model,False)
                t4=now()
                assert repeated==ans
                trials[mode+'_rx_rebuild'].append(t4-t3)
    for k,v in trials.items():
        bench[k]+=int(median(v))
    bench['batches']+=1


def main(splitname):
    t0=process_time()
    model=json.loads((BASE/'natrewrite_model.json').read_text(encoding='utf8'))['model']
    tokenizer=DEFAULT/'tokenizer.json'
    tk=Tokenizer.from_file(str(tokenizer))
    path,meta=data(splitname)
    results={l:{n:{m:Counter() for m in MODES} for n in LOADS} for l in LEVELS}
    diffs=defaultdict(list)
    bench=defaultdict(Counter)
    audits=Counter()
    examples={}
    for z,row in enumerate(rows(path)):
        text=row['theory']
        parts=split(text)
        graph=Graph(parts,model)
        units,_,_=align(row,parts)
        official=extract(row,units)
        cache={}
        for workload,qrows in prep(row).items():
            qs=tuple(q['question'] for q in qrows)
            items=tuple(map(query,qs))
            cost=Cost(text,parts,qs,tk)
            opts=candidates(graph,items)
            ranks=[bm25(parts,q) for q in items]
            single=canonical(opts,cost)
            refs=[references(q,official) for q in qrows]
            oracle=tuple(tuple(sorted(sum(1<<j for j in group) for group in opt)) for opt in refs)
            fixed=cost.fixed
            if workload=='distinct12':
                assert len(set(x[:2] for x in items))==12
            full=prefix(text,parts,qs,tk,None,False)
            fullsize=measure(full,tk)
            for level,cap in LEVELS.items():
                if workload=='signed16':
                    for fam in (opts,oracle):
                        audits['assignments']+=exhaustive(fam[:8],cost,cap)
                        audits['comparisons']+=2
                controls={}
                counts={}
                budget=tuple(a+b for a,b in zip(cap,fixed))
                plans={'independent':individual(single,cost,cap),
                       'refill':individual(single,cost,cap,True),
                       'greedy':greedy(opts,cost,cap),
                       'mapped':exact(opts,cost,cap)[0]}
                packets={k:make(text,parts,qs,v,k=='independent') for k,v in plans.items()}
                pmask=pool_exact(opts,cost,cap)
                packets.update(pool=emit_pool(text,parts,qs,pmask),
                               pool_bm25=emit_pool(text,parts,qs,pool_lexical(ranks,cost,cap)),
                               prefix=prefix(text,parts,qs,tk,cap),full=full)
                upper=pool_exact(oracle,cost,cap)
                bound=sum(any(m&upper==m for m in choices) for choices in oracle)
                for m,packet in packets.items():
                    wire=packet.encode('utf8')
                    ids,bs=measure(packet,tk)
                    mask=verify(wire,ids,tk,text,qs,parts)
                    assert m=='full' or (ids<=budget[0] and bs<=budget[1])
                    if m in ('pool','pool_bm25'):
                        assert (ids-fixed[0],bs-fixed[1])==cost.evidence(mask)
                    if m in plans:
                        assert (ids,bs)==cost.estimate(plans[m],m=='independent')
                    answers=receive(wire,model)
                    report=score(answers,qs,qrows,official,refs,cache)
                    report.update(batches=1,requests=len(qs),ids=ids,wire_bytes=bs,
                                  fixed_ids=fixed[0],fixed_bytes=fixed[1],parts=mask.bit_count(),
                                  over_limit=int(ids>budget[0] or bs>budget[1]),
                                  below_full_ids=int(ids<fullsize[0]),below_full_bytes=int(bs<fullsize[1]))
                    if m=='pool':
                        estimate=sum(any(k&mask==k for k in choices) for choices in opts)
                        report.update(oracle_supported=bound,planned=estimate)
                        assert report['confirmed']<=bound
                    if m in ('pool','mapped'):
                        assert receive(wire,model,False)==answers
                        audits['receiver_equal']+=1
                    results[level][workload][m].update(report)
                    controls[m]=wire,ids,answers
                    counts[m]=report['confirmed']
                    audits['packets']+=1
                if level=='middle':
                    if z%8==0:
                        latency(text,qs,tk,model,cap,controls,bench[workload])
                    for m,n in (('mapped','independent'),('mapped','refill'),('mapped','greedy'),
                                ('pool','mapped'),('pool','pool_bm25'),('pool','prefix')):
                        diffs[workload+'_'+m+'_vs_'+n].append((counts[m]-counts[n],report['proved']))
                    for tag,test in [('pool_replay_below_prediction',counts['pool']<estimate),
                                     ('pool_outperformed_by_prefix',counts['pool']<counts['prefix']),
                                     ('pool_better_than_mapped',counts['pool']>counts['mapped']),
                                     ('joint_gain',counts['mapped']>counts['greedy'])]:
                        if workload=='distinct12' and test and tag not in examples:
                            examples[tag]=dict(id=row['id'],confirmed=counts,planned_pool=estimate,
                                               raw_text=text,pool_wire=packets['pool'],
                                               mapped_wire=packets['mapped'],pooled_output=controls['pool'][-1],
                                               targets=[q['answer'] for q in qrows])
    totals={k:paired(v,k+SEED) for k,v in diffs.items()}
    hashes={p.name:sha256(p.read_bytes()).hexdigest() for p in
            [BASE/n for n in ['natbudget_main.py','natbudget_select.py','natbudget_wire.py','natbudget_pool.py',
                             'natbudget_audit.py','natrewrite_logic.py','natrewrite_eval.py',
                             'natrewrite_model.json','proofext_logic.py']]+[tokenizer]}
    output=dict(scope='Exploratory OWA/NatLang. Verified answers require an actual reconstructed raw proof, matching official source, successful independent formal replay and correct label. Without source support Unknown never earns credit. Distinct12 uses 12 unique subject-property pairs after seeded permutation. Signed16 is prior experimental permutation. Full is unconstrained, prefix is longest full punctuation-prefix under budget, EV3 omits source offsets because start=0. EV2 pools all EV1 source records and sends no per-question links, receiver rebuilds graph from transmitted text only.',
                budget=LEVELS,source=meta,cells=results,experiments=audits,examples=examples,
                means_ns={k:{a:round(n/v['batches']) for a,n in v.items() if a!='batches'} for k,v in bench.items()},
                timing='Mean across every eighth document of median over five rotated end-to-end or isolated stage measurements. Nanoseconds. TX includes raw processing necessary for method, UTF8 serialization and final tokenization. RX includes wire decoding, question parsing and fresh evidence graph construction. Unserved EV1 requests have no graph to parse. RX rebuild recreates the graph per query even on identical selected text. No label or formal checks in timing. Zero network, files, model loading and neural inference excluded.',
                bootstrap=totals,resamples=B,timed_docs=bench['distinct12']['batches'],seed=SEED,hashes=hashes,
                cpu_s=round(process_time()-t0,3))
    (BASE/f'natbudget_audit_{splitname}.json').write_text(json.dumps(output,indent=2)+'\n',encoding='utf8')
    print(audits,output['cpu_s'])
    print(*MODES)
    for level,workloads in results.items():
        for load,cell in workloads.items():
            print(level,load,cell['pool']['proved'],*(cell[m]['confirmed'] for m in MODES))
    print(output['means_ns'])


if __name__=='__main__':
    assert sys.argv[1] in ('dev','test')
    main(sys.argv[1])

