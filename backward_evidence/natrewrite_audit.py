"""Post-test diagnosis. Do not use the grouping oracle for retrieval."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json,random,re
from statistics import median
from time import perf_counter_ns as now
from natrewrite_main import (BASE, data, rows, raw_infer, hashes, dump, METHODS,
                             outcome, query, Graph, split, order, bm25)
from natrewrite_eval import align, extract, references
from natrewrite_logic import statement,CUE, STRONG_CUE,ATTRS,NAMES


def replay_grouped(parts,official_groups,item):
    """Oracle boundaries ONLY. Roles and direction still come from surface words."""
    if item is None:
        return 'Unknown'
    s,goal,sign=item
    known=set()
    edges=[]
    for ids in official_groups.values():
        kind,key,props=statement(tuple(sorted(ids)),parts)
        if kind=='fact' and key==s:
            known.update(props)
        if kind=='rule':
            edges.append((props,key))
    while True:
        additions={w for cond,w in edges if cond<=known}-known
        if not additions:
            return (sign=='+') if goal in known else 'Unknown'
        known.update(additions)


def timing(text,qs,model,method):
    """Standalone ranking work. BM25 is a full fallback for every ranking."""
    parts=split(text)
    graph=Graph(parts,model,reverse=method=='reverse',raw=method=='unmerged') if method!='bm25' else None
    out=[]
    for q in qs:
        x=query(q)
        base=bm25(parts,x)
        out.append(order(graph,x,method,base))
    return out


def qtile(xs,p):
    return sorted(xs)[round(p*(len(xs)-1))]


def bootstrap(blocks,keylist):
    rng=random.Random(20261218)
    n=len(blocks)
    ans={k:[] for k in keylist}
    for _ in range(2000):
        idx=rng.choices(range(n),k=n)
        positive=sum(blocks[i]['known'] for i in idx)
        for k in keylist:
            ans[k].append(sum(blocks[i][k] for i in idx)/positive)
    return {k:dict(mean=sum(block[k] for block in blocks)/sum(block['known'] for block in blocks),
                   lo=qtile(a,.025),hi=qtile(a,.975)) for k,a in ans.items()}


def audit(splitname,model):
    path,_=data(splitname)
    stats=Counter()
    examples=[]
    warnings=[]
    times=Counter()
    blocks=[]
    for i,row in enumerate(rows(path)):
        text=row['theory']
        qs=[x['question'] for x in row['questions'].values()]
        parts,g,legacy,broad,coherent,out=raw_infer(text,qs,model)
        units,bindings,report=align(row,parts)
        official=extract(row,units)
        actual={frozenset(z) for z in g.groups}
        issues=[k for k,ids in units.items() if ids not in actual]
        stats['unaligned_theories']+=bool(issues)
        if splitname=='test':
            sessions={k:[] for k in METHODS}
            for rep in range(3):
                start=(i+rep*2)%len(METHODS)
                for method in METHODS[start:]+METHODS[:start]:
                    t=now()
                    rankings=timing(text,qs,model,method)
                    sessions[method].append(now()-t)
                    assert rankings==[ranks[method] for _,ranks,_ in out]
            for method,t in sessions.items():
                times[method]+=int(median(t))
        broken=[]
        b=Counter()
        for (qid,q),(item,ranks,pred) in zip(row['questions'].items(),out,strict=True):
            ref=q['answer']
            prediction=outcome(item,pred['graph'])
            oracle=replay_grouped(parts,units,item)
            stats['questions']+=1
            stats['errors']+=ref!=prediction
            stats['oracle_errors']+=ref!=oracle
            if prediction!=ref:
                broken.append(qid)
                stats['errors_corrected_by_boundaries']+=ref==oracle
            refs=references(q,official)
            if ref=='Unknown':
                continue
            b['known']+=1
            covers={}
            for m in METHODS:
                selected=set(ranks[m][:4])
                covers[m]=any(x<=selected for x in refs)
            for m in METHODS:
                b[m]+=covers[m]
                if m!='directed':
                    b['gain_over_'+m]+=int(covers['directed'])-int(covers[m])
            b['budget_possible']+=any(len(r)<=4 for r in refs)
        if broken:
            stats['theories_with_errors']+=1
            if len(examples)<8:
                examples.append(dict(id=row['id'],questions=broken,bad_boundaries=issues,
                                     predicted_groups=[g for g in g.groups if len(g)>1]))
        for k,s in row['sentences'].items():
            if not (match:=STRONG_CUE.search(s)):
                continue
            prop=match[0].split()[-1].lower()
            if any(ids==units[k] and p and h==prop for ids,p,bdy,h in official.values()):
                stats['fact_negation_warnings']+=1
                warnings.append(dict(theory=row['id'],unit=k,surface_cue=match[0],property=prop,
                                double_negation_context=bool(re.search(r"doesn't mean.*isn't",s,re.I))))
        blocks.append(b)
    results=dict(split=splitname,stats=stats,misaligned_examples=examples,negation_warnings=warnings,
                 full_ranking_ns=times)
    if splitname=='test':
        results['theory_bootstrap']=bootstrap(blocks,['directed','gain_over_bm25','gain_over_unmerged',
                                                      'gain_over_undirected','budget_possible'])
        main=json.loads((BASE/'natrewrite_test.json').read_text(encoding='utf8'))
        assert all(sum(block[m] for block in blocks)==main['by_budget']['4'][m]['support_covered'] for m in METHODS)
    print(splitname,stats,times,results.get('theory_bootstrap'))
    return results


if __name__=='__main__':
    frozen=json.loads((BASE/'natrewrite_frozen.json').read_text(encoding='utf8'))
    assert frozen['sha256']==hashes()
    model=json.loads((BASE/'natrewrite_model.json').read_text(encoding='utf8'))['model']
    result=dict(phase='Post-test diagnostics only. Official grouping replaces boundary predictions in oracle scoring alone. Ranking timings re-run all methods independently. Paired 2,000-replicate theory bootstrap, seed 20261218. Correlated templates across theories not controlled.',
                sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                dev=audit('dev',model),test=audit('test',model))
    dump('natrewrite_audit.json',result)

