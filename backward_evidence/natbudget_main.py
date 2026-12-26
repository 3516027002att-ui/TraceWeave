"""Exploratory multi-query evidence budget experiment on OWA/NatLang only."""
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
import os,json,random,sys,platform
from time import perf_counter_ns as now,process_time
from statistics import median
os.environ['TOKENIZERS_PARALLELISM']='false'
from tokenizers import Tokenizer
from probe import DEFAULT
from natrewrite_main import rows,BASE,data
from natrewrite_logic import Graph,split,query,bm25,outcome
from natrewrite_eval import align,extract,references,replay
from natbudget_wire import Cost,check,indices,make,decode
from natbudget_select import candidates,canonical,individual,greedy,exact,roundrobin

N=(1,4,8,16)
LEVELS={'tight':(72,216),'middle':(144,432),'large':(240,720)}
M=('bm25','independent','dedup','refill','greedy','joint_fixed','joint_all','reference_bound')
SEED='natbudget-20261218-v1'


def cap(gross,fixed):
    return gross[0]-fixed[0],gross[1]-fixed[1]


def makeplan(method,options,single,ranks,cost,avail,oracle):
    if method=='bm25':
        return roundrobin(ranks,cost,avail),0,0
    if method in ('independent','dedup','refill'):
        return individual(single,cost,avail,method=='refill'),0,0
    if method=='greedy':
        return greedy(options,cost,avail),0,0
    return exact({'joint_fixed':single,'joint_all':options,'reference_bound':oracle}[method],cost,avail)


def infer(text,qs,model,tk,methods):
    parts=split(text)
    items=tuple(query(q) for q in qs)
    options=()
    ranks=()
    if any(m!='bm25' for m in methods):
        graph=Graph(parts,model)
        options=candidates(graph,items)
    if 'bm25' in methods:
        ranks=tuple(bm25(parts,item) for item in items)
    c=Cost(text,parts,qs,tk)
    return parts,items,options,canonical(options,c),ranks,c


def benchmark(text,qs,model,tk,method,avail):
    parts,items,options,single,ranks,cost=infer(text,qs,model,tk,[method])
    selection,_,_=makeplan(method,options,single,ranks,cost,avail,())
    duplicate=method=='independent'
    packet=make(text,parts,qs,selection,duplicate)
    ids=tk.encode(packet,add_special_tokens=False).ids
    bs=packet.encode('utf8')
    return selection,len(ids),len(bs)


def decode_scored(text,parts,qs,selection,dupe,cost,tk,labels,person_targets,official,ref,
                  model,receiver_cache,gold_cache):
    size=check(text,parts,qs,selection,dupe,cost,tk)
    totals=Counter(batches=1,requests=len(qs),native_ids=size[0],wire_bytes=size[1],
                   charged_ids=size[0]-cost.fixed[0],charged_bytes=size[1]-cost.fixed[1],
                   question_header_ids=cost.fixed[0],question_header_bytes=cost.fixed[1])
    union=0
    for i,m in enumerate(selection):
        known=labels[i]!='Unknown'
        totals['proved']+=known
        totals['unknown']+=not known
        union|=m
        totals['links']+=m.bit_count()
        if not m:
            continue
        totals['nonempty']+=1
        totals['unknown_nonempty']+=not known
        keep=frozenset(indices(m))
        official_cover=any(s<=keep for s in ref[i])
        totals['reference_complete']+=official_cover
        item=person_targets[i]
        if item is None:
            continue
        person,target,sign=item
        if (m,person) not in gold_cache:
            gold_cache[m,person]=replay(official,keep,person)
        gold=target in gold_cache[m,person]
        totals['official_replay']+=known and gold
        if m not in receiver_cache:
            snippet=' '.join(parts[j].text for j in indices(m))
            receiver_cache[m]=Graph(split(snippet),model)
        fresh=receiver_cache[m]
        answer=outcome(item,fresh.prove(item,'routed'))
        totals['reparse_correct_proved']+=known and answer==labels[i]
        totals['wrong_on_unknown']+=not known and answer!='Unknown'
        totals['confirmed']+=known and official_cover and gold and answer==labels[i]
    totals['distinct_parts']=union.bit_count()
    totals['billed_parts']=totals['links'] if dupe else union.bit_count()
    return size,totals


def evaluate(splitname):
    path,meta=data(splitname)
    t0=process_time()
    model=json.loads((BASE/'natrewrite_model.json').read_text(encoding='utf8'))['model']
    tokenizer=DEFAULT/'tokenizer.json'
    tk=Tokenizer.from_file(str(tokenizer))
    stats=Counter()
    results={level:{str(n):{m:Counter() for m in M} for n in N} for level in LEVELS}
    gains={level:{str(n):Counter() for n in N} for level in LEVELS}
    examples={}
    bench=defaultdict(Counter)
    for idx,row in enumerate(rows(path)):
        text=row['theory']
        records=list(row['questions'].values())
        random.Random(SEED+row['id']).shuffle(records)
        # Unique exact question strings; positive and negative wording may share proofs.
        assert len(records)>=16 and len({q['question'] for q in records})==len(records)
        allparts=split(text)
        units,_,_=align(row,allparts)
        official=extract(row,units)
        receiver_cache,gold_cache={},{}
        stats['theories']+=1
        stats['text_native_ids']+=len(tk.encode(text,add_special_tokens=False).ids)
        for n in N:
            qrows=records[:n]
            qs=tuple(q['question'] for q in qrows)
            labels=tuple(q['answer'] for q in qrows)
            parts,items,options,single,ranks,cost=infer(text,qs,model,tk,M)
            assert parts==allparts
            refs=[references(q,official) for q in qrows]
            oracle=tuple(tuple(sorted(sum(1<<j for j in group) for group in reference)) for reference in refs)
            distinct=len({x[:2] for x in items if x})
            stats['requests']+=n
            stats['nonempty_candidates']+=sum(bool(v) for v in options)
            stats['alternative_questions']+=sum(len(v)>1 for v in options)
            stats['raw_id_words_billed_for_budgeting']+=sum(cost.tok)+cost.fixed[0]
            for level,avail in LEVELS.items():
                gross=(avail[0]+cost.fixed[0],avail[1]+cost.fixed[1])
                plans={}
                reports={}
                for method in M:
                    plan,peak,steps=makeplan(method,options,single,ranks,cost,avail,oracle)
                    size,score=decode_scored(text,parts,qs,plan,method=='independent',cost,tk,
                                              labels,items,official,refs,model,receiver_cache,gold_cache)
                    assert size[0]<=gross[0] and size[1]<=gross[1]
                    assert score['reference_complete']==score['official_replay']
                    score.update(dp_transitions=steps,distinct_pairs=distinct,
                                 budget_ids=gross[0],budget_bytes=gross[1])
                    block=results[level][str(n)][method]
                    block.update(score)
                    block['peak_dp_states']=max(block['peak_dp_states'],peak)
                    plans[method]=plan
                    reports[method]=score
                    if level=='middle' and idx%8==0 and method in ('bm25','independent','refill','greedy','joint_all'):
                        timings=[]
                        for rep in range(3):
                            t=now()
                            selected,a,b=benchmark(text,qs,model,tk,method,avail)
                            timings.append(now()-t)
                            assert selected==plan and (a,b)==size
                        bench[f'{n}_{method}'].update(ns=int(median(timings)),batches=1,
                              input_costing_native_ids=sum(cost.tok)+cost.fixed[0],
                              output_encoded_ids=size[0],output_utf8_bytes=size[1])
                assert plans['independent']==plans['dedup']
                assert reports['dedup']['native_ids']<=reports['independent']['native_ids']
                assert reports['dedup']['wire_bytes']<=reports['independent']['wire_bytes']
                upper=reports['reference_bound']['reference_complete']
                for m in M:
                    assert reports[m]['reference_complete']<=upper
                record=gains[level][str(n)]
                joint=reports['joint_all']['confirmed']
                for m in ('independent','dedup','refill','greedy','joint_fixed','bm25'):
                    value=reports[m]['confirmed']
                    record[m+'_win']+=joint>value
                    record[m+'_tie']+=joint==value
                    record[m+'_loss']+=joint<value
                for tag,condition in [('sharing',joint>reports['refill']['confirmed']),
                                      ('alternative',joint>reports['joint_fixed']['confirmed']),
                                      ('heuristic_loss',joint<reports['greedy']['confirmed']),
                                      ('unrecoverable',joint<upper)]:
                    if condition and tag not in examples:
                        examples[tag]=dict(theory=row['id'],level=level,n=n,
                            query_order=[k for q in qrows for k,v in row['questions'].items() if v==q],
                            cap=gross,plans={m:plans[m] for m in ('refill','greedy','joint_fixed','joint_all','reference_bound')},
                            confirmed={m:reports[m]['confirmed'] for m in M})
                stats['verified_packets']+=len(M)
    hashes={p.name:sha256(p.read_bytes()).hexdigest() for p in
        [BASE/f for f in ('natbudget_main.py','natbudget_select.py','natbudget_wire.py','natrewrite_model.json',
                         'natrewrite_logic.py','natrewrite_eval.py')]+[tokenizer]}
    report=dict(scope='Exploratory reuse of OWA/NatLang. One distinct signed question per lane, no duplicate strings. Positive and negative queries for one underlying property can coexist. Correctness requires credited complete support, independent restricted official derivation and fresh surface replay, on proved queries only. Unknown never earns success.',
                levels=LEVELS,seed=SEED,source=meta,hashes=hashes,python=platform.python_version(),
                cost='UTF8 EV1 text with document SHA256, exact question text, source codepoint offsets, segment text and query-to-segment links. Gross caps equal mandatory header plus query lines and specified discretionary budget including all source records and links. Each actual whole packet measured and decoded. No uncounted oracle mapping transmitted.',
                timing='Every 8th theory, middle budget, median of 3 unbatched runs per method. Includes full raw parse, budget tokenizer (each source proposal plus header with questions), candidate construction, selection, serialization, final full output tokenization and UTF-8 serialization. Input question/theory assembly, I/O, loading, receiver and checks excluded.',
                stats=stats,cells=results,gains=gains,examples=examples,benchmark=bench,cpu_s=round(process_time()-t0,4))
    (BASE/f'natbudget_{splitname}.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print(stats,report['cpu_s'])
    print(*M)
    for level,group in results.items():
        for n,cell in group.items():
            print(level,n,cell['joint_all']['proved'],*(cell[m]['confirmed'] for m in M))


if __name__=='__main__':
    assert sys.argv[1] in ('dev','test')
    evaluate(sys.argv[1])

