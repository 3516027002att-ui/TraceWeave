"""OWA NatLang train/dev-only segmentation and held-out support retrieval."""
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns as now, process_time
from statistics import median
import json,sys,platform,re
from proofext_fetch import fetch
from proofext_logic import oracle_atoms
from natrewrite_eval import align, extract, references, replay, parse_quality
from natrewrite_logic import (words, split, query, outcome, Graph, bm25, order,
                              legacy, features, CUE, STRONG_CUE, ATTRS, NAMES)
BASE=Path(__file__).resolve().parent
METHODS=('bm25','onehop','undirected','reverse','unmerged','directed')
BUDGETS=(1,2,3,4,6)
SPEED=('independent','scan','indexed','routed')
PLAN=dict(
    split='Only ProofWriter OWA/NatLang meta-train, dev, test. Fit boundary classifier on train, inspect dev, freeze before test. No depth-3 files. No model weights or GPU.',
    limits='The crowd rewrites have a finite 8-name and 10-property vocabulary in train/dev and positive unary rules. Controlled questions. Official labels are a reference, not a semantic oracle for natural wording.',
    input='Theory string and query string only. No ID, question order, mappings, proof, clause metadata or train template lookup in inference. Name and property lexicons plus word order derived from train/dev. Estimate new surface forms against train using word sequences with names and attributes normalized.',
    learn='One online averaged perceptron, four passes in corpus order. Adjacent raw fragments sharing a unique aligned official unit are positive training pairs. Ignore ambiguous or unaligned training boundaries only. Do not feed target labels at inference.',
    positive='Assume every named group assigns all property words to that subject. Unnamed group with at least two distinct properties uses last distinct property as head, earlier properties are conjuncts. No learned truth model.',
    budget='Count query-independent punctuation segments split on whitespace after . ! ?. Whole officials must be covered including all split segments. Report top 1,2,3,4,6 for each method. Unalignable or missing support labels are misses in all proved denominators. Unknown separately, never free coverage.',
    methods=METHODS, budgets=BUDGETS,
    words='Additional fixed 48-word budget, greedy whole punctuation fragments in rank order, skip oversize fragments. ASCII alphabetic sequences count as words. Report actual words. No bit or native token cost claim.',
    checks='Any unsupported parsing, failed mapping, reference mismatch or Unknown counts in its denominator. For every segment budget, separate minimum official requirement, complete coverage and label-only replay. K=4 decision gates are proof-only and exclude all unknown predictions.',
    contrast='BM25 k1=1.2 b=.75 query name and property. Onehop uses named facts and ranks target-headed clauses by unsatisfied antecedents. Undirected greedily expands term overlap, no head. Reverse treats first property as conclusion. Unmerged omits boundary learner. All share BM25 fallback.',
    verification='Official support coverage, metadata-only restricted replay, and separate surface reparse from exact selected raw text are distinct. Include all queries for full answer accuracy. Unknown is not positive evidence.',
    routing='At k=4 accept a positive proof only when its raw segments fit and reparse to same decision. A cautious gate also defers any theory containing a broad negation cue or any skipped group. Deferred is a potential downstream call, no actual large model used.',
    costs='Single CPU, no neural inference. Median of three fresh parses, merges, index builds and processing all raw queries. One closure per subject vs per query; compare scan and inverted guards + safe exits. Separate retrieval timings exclude evaluator. Baseline grammar attempts each raw sentence independently.',
    seed='deterministic corpus order',
)


def dump(name,obj):
    (BASE/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n',encoding='utf8')


def hashes():
    return {f:sha256((BASE/f).read_bytes()).hexdigest() for f in [
        'natrewrite_logic.py','natrewrite_eval.py','natrewrite_main.py',
        'proofext_fetch.py','proofext_logic.py','resource_run.py']}


def data(split):
    if split not in ('train','dev','test'):
        raise ValueError(split)
    return fetch('OWA/NatLang/meta-'+split+'.jsonl')


def rows(path):
    with path.open(encoding='utf8') as f:
        for line in f:
            yield json.loads(line)


def pattern(p):
    return ' '.join('@' if w in NAMES else '#' if w in ATTRS else w for w in p.words)


def train(path):
    weights=Counter()
    cumulative=Counter()
    last=Counter()
    step=0
    stats=Counter()
    seen=set()
    for epoch in range(4):
        for row in rows(path):
            parts=split(row['theory'])
            units,bindings,rep=align(row,parts)
            if epoch==0:
                stats.update(rep)
                seen.update(pattern(p) for p in parts)
            for i in range(1,len(parts)):
                a,b=bindings.get(i-1,set()),bindings.get(i,set())
                if len(a)!=1 or len(b)!=1:
                    if epoch==0:
                        stats['training_boundaries_skipped']+=1
                    continue
                target=a==b
                if epoch==0:
                    stats['training_pairs']+=1
                    stats['positive_pairs']+=target
                step+=1
                x=features(parts[i-1],parts[i])
                if (sum(weights[f] for f in x)>0)!=target:
                    for f in x:
                        cumulative[f]+=(step-last[f])*weights[f]
                        last[f]=step
                        weights[f]+=1 if target else -1
    model={f:round((cumulative[f]+(step+1-last[f])*v)/step,7) for f,v in weights.items()}
    stats['patterns']=len(seen)
    stats['parameters']=len(model)
    return model,stats,seen


def run_answers(text,qs,model,mode):
    parts=split(text)
    graph=Graph(parts,model)
    proofs=[graph.prove(query(q),mode) for q in qs]
    return proofs,graph.op


def speed(text,qs,model,cost,shift):
    baseline=None
    trials=defaultdict(list)
    for rep in range(3):
        start=(shift+rep)%len(SPEED)
        for mode in SPEED[start:]+SPEED[:start]:
            t=now()
            predictions,work=run_answers(text,qs,model,mode)
            elapsed=now()-t
            trials[mode].append(elapsed)
            if baseline is None:
                baseline=predictions
            assert baseline==predictions
            if not rep:
                cost[mode].update(work)
    for mode,times in trials.items():
        cost[mode]['time_ns']+=int(median(times))
    # Complete online gate from raw query text, including fresh receiver.
    for strict in (False,True):
        times=[]
        for _ in range(3):
            t=now()
            parts=split(text)
            graph=Graph(parts,model)
            defer_all=strict and (bool(CUE.search(text)) or any(u[0]=='skip' for u in graph.units))
            answers=0
            cache={}
            if not defer_all:
                for q in qs:
                    item=query(q)
                    proof=graph.prove(item,'routed')
                    if not proof or len(proof[1])>4:
                        continue
                    packet=proof[1]
                    if packet not in cache:
                        remnant=' '.join(parts[idx].text for idx in packet)
                        cache[packet]=Graph(split(remnant),model)
                    answers+=outcome(item,proof)==outcome(item,cache[packet].prove(item,'routed'))
            times.append(now()-t)
        cost['gate_cautious' if strict else 'gate_proof_fit'].update(
            time_ns=int(median(times)),accepted=answers,packets_reparsed=len(cache))


def raw_infer(text,questions,model):
    parts=split(text)
    graph=Graph(parts,model)
    backwards=Graph(parts,model,reverse=True)
    raw=Graph(parts,model,raw=True)
    out=[]
    broad=bool(CUE.search(text))
    coherent=all(unit[0]!='skip' for unit in graph.units)
    for q in questions:
        item=query(q)
        fallback=bm25(parts,item)
        ranks={}
        for m in METHODS:
            g=backwards if m=='reverse' else raw if m=='unmerged' else graph
            ranks[m]=order(g,item,m,fallback)
            assert sorted(ranks[m])==list(range(len(parts)))
        strict_count,old=legacy(parts,item)
        predicted={k:g.prove(item,'routed') for k,g in (
            ('graph',graph),('reverse',backwards),('unmerged',raw))}
        predicted['legacy']=old
        predicted['direct']=graph.prove(item,'direct')
        out.append((item,ranks,predicted))
    return parts,graph,strict_count,broad,coherent,out


def evaluate(path,meta,model,seen,splitname):
    counts=Counter()
    alignstats=Counter()
    parsing=Counter()
    costs=defaultdict(Counter)
    budgets={k:{m:Counter() for m in METHODS} for k in (*BUDGETS,'words48')}
    groups=defaultdict(Counter)
    answers=defaultdict(Counter)
    routes=defaultdict(Counter)
    examples={}
    start=process_time()
    for i,row in enumerate(rows(path)):
        text=row['theory']
        qs=tuple(q['question'] for q in row['questions'].values())
        speed(text,qs,model,costs,i)
        parts,graph,n_old,broad,coherent,out=raw_infer(text,qs,model)
        # All label-dependent work starts here, after inference.
        units,bindings,audit=align(row,parts)
        alignstats.update(audit)
        official=extract(row,units)
        alignstats['converted_origins']+=len(official)
        parsing.update(parse_quality(graph,row,units,official))
        parsing['strict_old_segments_parsed']+=n_old
        novel={i for i,p in enumerate(parts) if pattern(p) not in seen}
        parsing['unseen_template_segments']+=len(novel)
        parsing['all_raw_segments']+=len(parts)
        parsing['fresh_theories']+=len(novel)==len(parts)
        if units and audit['unit_split'] and 'punctuation' not in examples:
            k=next(z for z,ids in units.items() if len(ids)>1)
            examples['punctuation']=dict(theory=row['id'],unit=k,raw_ids=sorted(units[k]),
                                         original_separator=';' if ';' in row['sentences'][k] else 'other',
                                         spans=[parts[idx].span for idx in sorted(units[k])])
        for key,s in row['sentences'].items():
            if (match:=STRONG_CUE.search(s)) and key in units:
                attrs={h for ids,p,body,h in official.values() if ids==units[key] and p}
                if match[0].lower().split()[-1] in attrs:
                    alignstats['explicit_negation_candidate_with_positive_fact']+=1
                    if 'negation_warning' not in examples:
                        examples['negation_warning']=dict(theory=row['id'],unit=key,
                                text_fragment=match[0],positive_reference=match[0].lower().split()[-1],
                                raw_ids=sorted(units[key]),status='potential surface/reference mismatch')
        counts['docs']+=1
        counts['broad_cue_docs']+=broad
        cache={}
        packets={}
        for (qid,q),(item,ranks,pred) in zip(row['questions'].items(),out,strict=True):
            ref=q['answer']
            atom=oracle_atoms(q['representation'])[0]
            subject,_,goal,sign=atom
            subject=subject.lower()
            known=ref!='Unknown'
            counts['all_queries']+=1
            counts['query_parse_match']+=item==(subject,goal,sign)
            counts['proved' if known else 'unknown']+=1
            refs=references(q,official)
            full=frozenset(range(len(parts)))
            if (full,subject) not in cache:
                cache[full,subject]=replay(official,full,subject)
            full_verified=(goal in cache[full,subject])==known
            counts['complete_official_replay_correct']+=full_verified and bool(units)
            if known:
                counts['support_mapped']+=bool(refs)
                counts['has_unsplit_reference']+=any(all(len(ids)==1 for ids,_,_,_ in official.values() if ids & z) for z in refs)
                counts['no_covered_reference']+=not refs
            for method,proof in pred.items():
                label=outcome(item,proof)
                scores=answers[method]
                scores.update(queries=1,correct=int(label==ref),proved=int(known),unknown=int(not known),
                    proved_correct=int(known and label==ref),unknown_correct=int(not known and label==ref),
                    spurious_on_unknown=int(not known and proof is not None),returned=int(proof is not None))
                if proof:
                    selected=frozenset(proof[1])
                    scores['returned_official_support']+=any(s<=selected for s in refs)
                    scores['returned_segments']+=len(selected)
                    scores['returned_on_proved']+=known
                    scores['exact_depth_on_proved']+=known and proof[0]==q['QDep']
            def packet(indices):
                if indices not in packets:
                    surface=' '.join(parts[idx].text for idx in sorted(indices))
                    packets[indices]=Graph(split(surface),model)
                return outcome(item,packets[indices].prove(item,'routed'))
            def verified(indices):
                if (indices,subject) not in cache:
                    cache[indices,subject]=replay(official,indices,subject)
                return goal in cache[indices,subject]
            chosen_proof=pred['graph']
            if chosen_proof:
                ps=frozenset(chosen_proof[1])
                surface_ok=packet(ps)==outcome(item,chosen_proof)
                credited=any(s<=ps for s in refs)
                answers['graph']['proof_packet_replay_same']+=surface_ok
                answers['graph']['proof_packet_official_verified']+=verified(ps)
                answers['graph']['proof_packet_surface_correct']+=packet(ps)==ref
            else:
                ps=frozenset()
                credited=surface_ok=False
            base=bool(chosen_proof) and len(ps)<=4 and surface_ok
            gates={'proof_fit':base,'cautious':base and coherent and not broad}
            for gate,accept in gates.items():
                routes[gate].update(queries=1,accepted=int(accept),deferred=int(not accept),
                   accepted_wrong=int(accept and outcome(item,chosen_proof)!=ref),
                   accepted_no_reference=int(accept and not credited),
                   accepted_unsupported=int(accept and not verified(ps)),
                   accepted_cue=int(accept and broad),accepted_known=int(accept and known))
            if not known:
                continue
            minsize=min((len(s) for s in refs),default=100000)
            g=groups['depth_'+str(q['QDep'])]
            g.update(proved=1,full_correct=int(outcome(item,chosen_proof)==ref))
            if not credited and 'failed_chain' not in examples:
                examples['failed_chain']=dict(theory=row['id'],query=qid,
                     expected=[sorted(z) for z in sorted(refs,key=lambda z:(len(z),sorted(z)))],
                     chosen=sorted(ps),depth=q['QDep'])
            for key in (('all_support_unseen' if refs and all(z<=novel for z in refs) else 'some_template_seen'),
                        ('any_negation_cue' if broad else 'no_negation_cue')):
                groups[key].update(proved=1,full_correct=int(outcome(item,chosen_proof)==ref),
                                   proof_covered=int(credited))
            for k in (*BUDGETS,'words48'):
                for method,rank in ranks.items():
                    if k=='words48':
                        chosen=set()
                        budget=48
                        for z in rank:
                            if len(parts[z].words)<=budget:
                                chosen.add(z)
                                budget-=len(parts[z].words)
                        indices=frozenset(chosen)
                        fits=any(sum(len(parts[z].words) for z in r)<=48 for r in refs)
                    else:
                        indices=frozenset(rank[:k])
                        fits=minsize<=k
                    cover=any(z<=indices for z in refs)
                    exact=indices in refs
                    official_ok=verified(indices)
                    surface=packet(indices)==ref
                    word_hit=any(goal in parts[z].properties for z in indices)
                    subject_hit=any(subject in parts[z].names for z in indices)
                    scores=budgets[k][method]
                    scores.update(proved=1,budget_fits=int(fits),kept_segments=len(indices),
                        kept_words=sum(len(parts[z].words) for z in indices),full_words=sum(len(p.words) for p in parts),
                        target_word_hit=int(word_hit),both_words_hit=int(subject_hit and word_hit),
                        support_covered=int(cover),support_exact=int(exact),
                        official_replay=int(official_ok),surface_replay=int(surface),
                        surface_right_but_uncovered=int(surface and not cover),covered_but_surface_wrong=int(cover and not surface))
                    if k==4:
                        g[method+'_covered_at_4']+=cover
                        g[method+'_surface_at_4']+=surface
                        if method=='directed':
                            for key in (('all_support_unseen' if refs and all(z<=novel for z in refs) else 'some_template_seen'),
                                        ('any_negation_cue' if broad else 'no_negation_cue')):
                                groups[key]['covered_at_4']+=cover
                                groups[key]['surface_at_4']+=surface
    for gate,c in routes.items():
        assert c['accepted']==costs['gate_'+gate]['accepted']
    result=dict(split=splitname,source=meta,counts=counts,alignment=alignstats,parsing=parsing,
                benchmarks=costs,full_answers=answers,by_budget=budgets,groups=groups,
                routing=routes,examples=examples,cpu_s=round(process_time()-start,3),
                python=platform.python_version(),sha256=hashes())
    dump('natrewrite_'+splitname+'.json',result)
    print(counts,alignstats,parsing,answers['graph'],answers['legacy'],routes)
    for k,b in budgets.items():
        print(k,[(m,c['support_covered'],c['surface_replay']) for m,c in b.items()])
    print('cpu',result['cpu_s'],'costs',costs)


def main(mode):
    frozen=BASE/'natrewrite_frozen.json'
    if mode=='dev':
        path,meta=data('train')
        model,stats,seen=train(path)
        dump('natrewrite_model.json',dict(model=model,train=meta,training=stats))
        path,meta=data('dev')
        evaluate(path,meta,model,seen,'dev')
    elif mode=='freeze':
        dev=json.loads((BASE/'natrewrite_dev.json').read_text(encoding='utf8'))
        assert dev['sha256']==hashes()
        info=dict(protocol=PLAN,sha256=hashes(),
            model_sha256=sha256((BASE/'natrewrite_model.json').read_bytes()).hexdigest(),
            dev_sha256=sha256((BASE/'natrewrite_dev.json').read_bytes()).hexdigest())
        dump(frozen.name,info)
        print('frozen',sha256(frozen.read_bytes()).hexdigest())
    elif mode=='test':
        frozen=json.loads(frozen.read_text(encoding='utf8'))
        assert frozen['sha256']==hashes() and json.loads(json.dumps(PLAN))==frozen['protocol']
        assert frozen['model_sha256']==sha256((BASE/'natrewrite_model.json').read_bytes()).hexdigest()
        model=json.loads((BASE/'natrewrite_model.json').read_text(encoding='utf8'))['model']
        train_path,_=data('train')
        seen={pattern(p) for row in rows(train_path) for p in split(row['theory'])}
        path,meta=data('test')
        evaluate(path,meta,model,seen,'test')
    else:
        raise SystemExit('dev freeze test')


if __name__=='__main__':
    main(sys.argv[1])

