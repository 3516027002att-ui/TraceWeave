"""Known-batch and unknown-horizon signed multi-request routing experiment."""
from collections import Counter, defaultdict
from hashlib import sha256
import itertools
import json
from pathlib import Path
import platform
import random
from statistics import median
import sys
from time import perf_counter_ns as now, process_time as cpu
from proofext_fetch import CACHE, fetch
from proofext_logic import parse_theory, parse_sentence, dual
from proofext_measure import reference_matches, replay
from routeproof_logic import NAMES, run

BASE = Path(__file__).resolve().parent
FREEZE = BASE/'routeproof_frozen.json'
SEED = 'owad5-routing-explicit-shared-v2'
SIZES = (1,2,4,8,16,'all')
FAMILIES = ('different','repeat','mixed')
THRESHOLDS = dict(batch_route=(1,2,3,4,5,6,8,12,16,32),
                  online_cap=(2,4,6,8,10,12,16,20,24,32,48,96))
METHODS = ('ground','anchor','independent','online_union','batch_union','batch_route','online_cap','batch_cap')
PROTO = dict(
    scope='Exploratory. Test split seen in the earlier proofext study. Only development timings inform routing thresholds.',
    cold='All methods start from parsed source statements and signed query tuples, freshly build all indexes, answer and retain immutable depth/source/intermediate certificates. Timings include indexing, routing, switching, memoization, certificate reconstruction and disposal of transient indexes. Shared parsing, verification and disk I/O outside timers.',
    known='batch_union expands the union of all signed targets including opposites. batch_route chooses anchor at >=k distinct dual pairs. batch_cap buys full forward at B unexpanded signed goals or immediately if at least B signed targets requested.',
    online='ground and anchor always close first. independent shares the head index and returned certificates only. online_union completes per-request dependency cones, persisting within theory. online_cap abandons sparse computation immediately before its Bth distinct signed expansion and recompiles anchor. No online method knows future query count.',
    workloads='mixed shuffles original questions per theory. different retains just the first occurrence of a goal ignoring sign. repeat repeats a single signed question exactly as many times as mixed. Sizes are capped at each family length.',
    costs='Sum of within-theory per-workload per-method median nanoseconds, 3 cold trials in rotating order. Counters recorded separately. Same pair memoization for all. Positive/negative query orientations share a delivery and only swap outputs.',
    tuning='Minimize equally weighted mean of ratios to fastest of anchor/online_union/batch_union in each of 18 dev cells. Cold 3 trials per candidate. Lower threshold wins ties. batch_cap reuses online_cap threshold. No test fitting.',
    bound='For proxy costs one per new signed state and B for full forward, switch before the Bth expansion costs at most (2-1/B)*min(m,B), m the untapped union size. Add separate sparse setup, request handling and proof costs. This is not a runtime guarantee.',
    methods=METHODS, families=FAMILIES, sizes=SIZES, thresholds=THRESHOLDS, seed=SEED,
    validation='Gold labels, shortest depth and official support/intermediate sets not available to any solver. Check each distinct delivered certificate against the gold alternatives, independently replay each distinct source subset and sign, and verify every returned answer. Unknown must also match gold.',
)


def write(fname,obj):
    (BASE/fname).write_text(json.dumps(obj,indent=2)+'\n',encoding='utf8')


def hashes():
    return {name:sha256((BASE/name).read_bytes()).hexdigest() for name in (
        'routeproof_logic.py','routeproof_main.py','proofext_logic.py','proofext_measure.py',
        'proofext_fetch.py','resource_run.py')}


def scenarios(row):
    all_items = [(key,parse_sentence(q['question'])[1]) for key,q in row['questions'].items()]
    random.Random(SEED+row['id']).shuffle(all_items)
    found, unique = set(), []
    for k,a in all_items:
        if a[:3] not in found:
            found.add(a[:3])
            unique.append((k,a))
    base = {'mixed':all_items,'different':unique,'repeat':[all_items[0]]*len(all_items)}
    for group in FAMILIES:
        for k in SIZES:
            items = base[group] if k=='all' else base[group][:k]
            yield group,str(k),tuple(a for _,a in items),tuple(key for key,_ in items)


def corpus(split):
    path = CACHE / f'OWA-depth-5-meta-{split}.jsonl'
    if not path.is_file():
        path,_ = fetch(f'OWA/depth-5/meta-{split}.jsonl')
    with path.open('rb') as file:
        checksum = __import__('hashlib').file_digest(file,'sha256').hexdigest()
    assert checksum == json.loads((BASE/f'proofext_{split}.json').read_text(encoding='utf8'))['source']['sha256']
    with path.open(encoding='utf8') as file:
        for line in file:
            yield json.loads(line)


def timed(clauses, targets, variants, shift, reps=3):
    trials = defaultdict(list)
    results = {}
    for r in range(reps):
        offset = (shift + r*max(1,len(variants)//3))%len(variants)
        for method,val in variants[offset:]+variants[:offset]:
            t = now()
            output, work = run(clauses,targets,method,val)
            elapsed = now()-t
            trials[method,val].append(elapsed)
            if not r:
                results[method,val] = (output,work)
    for method,val in variants:
        output,work = results[method,val]
        yield method,val,int(median(trials[method,val])),output,work


def tune():
    variants = [(m,0) for m in ('anchor','online_union','batch_union')]
    variants.extend((method,val) for method,grid in THRESHOLDS.items() for val in grid)
    tally = defaultdict(Counter)
    start = cpu()
    for i,row in enumerate(corpus('dev')):
        clauses,_ = parse_theory(row['theory'])
        for j,(family,k,goals,keys) in enumerate(scenarios(row)):
            answers = tuple(row['questions'][qid]['answer'] for qid in keys)
            for m,v,t,output,_ in timed(clauses,goals,variants,i+j):
                assert tuple(True if p else False if n else 'Unknown' for p,n in output)==answers
                tally[family,k][m,v] += t
    scores = {}
    chosen = {}
    for method,grid in THRESHOLDS.items():
        scores[method] = {val:sum(block[method,val]/min(block[m,0] for m in ('anchor','online_union','batch_union'))
                                 for block in tally.values())/len(tally) for val in grid}
        chosen[method] = min(grid, key=lambda v:(scores[method][v],v))
    chosen['batch_cap'] = chosen['online_cap']
    result = dict(chosen=chosen, scores=scores, sha256=hashes(), protocol=PROTO,
                  dev_cpu_s=round(cpu()-start,4),dev_theories=i+1,
                  dev_times_ns={f'{g}_{k}':{f'{m}_{v}':n for (m,v),n in block.items()} for (g,k),block in tally.items()})
    write(FREEZE.name,result)
    print('hash',sha256(FREEZE.read_bytes()).hexdigest(),chosen,scores,result['dev_cpu_s'])


def check_replies(goals,keys,output,clauses,refs,verified,decoded):
    for target,qid,(yes,no) in zip(goals,keys,output,strict=True):
        lookup = (qid,yes,no)
        if lookup in verified:
            continue
        assert not (yes and no)
        label = True if yes else False if no else 'Unknown'
        assert label == refs[qid]['answer']
        proof = yes or no
        if proof:
            d,sources,mids = proof
            assert d==refs[qid]['QDep']
            assert reference_matches(refs[qid],sources,mids) == (True,True)
            if sources not in decoded:
                decoded[sources] = replay(clauses,sources)
            closure = decoded[sources]
            assert (target in closure)==bool(yes) and (dual(target) in closure)==bool(no)
        verified.add(lookup)


def evaluate():
    frozen = json.loads(FREEZE.read_text(encoding='utf8'))
    assert hashes()==frozen['sha256'] and json.loads(json.dumps(PROTO))==frozen['protocol']
    params = frozen['chosen']
    budget = params['online_cap']
    variants = [(m,params.get(m,0)) for m in METHODS]
    cells = {g:{str(k):{m:Counter() for m in METHODS} for k in SIZES} for g in FAMILIES}
    max_proxy = 0.
    stats, start, wall = Counter(),cpu(),now()
    for i,row in enumerate(corpus('test')):
        t = now()
        clauses,spans = parse_theory(row['theory'])
        stats['source_parse_ns'] += now()-t
        verified,decoded = set(),{}
        for j,(family,k,goals,keys) in enumerate(scenarios(row)):
            distinct = len({q[:3] for q in goals})
            stats['workloads'] += 1
            stats['delivered_queries_per_method'] += len(goals)
            measures = {}
            for method,param,elapsed,output,work in timed(clauses,goals,variants,i+j):
                check_replies(goals,keys,output,clauses,row['questions'],verified,decoded)
                c = dict(zip(NAMES,work,strict=True))
                assert c['distinct']==distinct
                c.update(total_ns=elapsed,queries=len(goals),theories=1)
                measures[method]=c
                cells[family][k][method].update(c)
            a,b = measures['online_union'],measures['batch_union']
            assert a['expanded']==b['expanded'] and a['lazy_instances']==b['lazy_instances']
            assert a['expanded']<=measures['independent']['expanded']
            m = a['expanded']
            assert m>=2*distinct
            for name in ('online_cap','batch_cap'):
                c = measures[name]
                bought = c['preselected'] + c['switched']
                assert bought==int(m>=budget)
                actual = c['expanded'] + budget*bought
                assert actual*budget <= (2*budget-1)*min(m,budget)
                max_proxy = max(max_proxy,actual/min(m,budget))
                cells[family][k][name].update(proxy=actual,oracle_proxy=min(m,budget))
            for method in ('batch_route','online_cap','batch_cap'):
                t = measures[method]['total_ns']
                best = min(measures[v]['total_ns'] for v in ('anchor','online_union','batch_union'))
                cells[family][k][method].update(oracle_ns=best)
        stats['theories'] += 1
        stats['different_certificates_checked'] += len(verified)
        stats['distinct_source_replays'] += len(decoded)
    result = dict(scope=PROTO['scope'],frozen_sha256=sha256(FREEZE.read_bytes()).hexdigest(),
                  python=platform.python_version(),processor=platform.processor(),
                  params=params,stats=stats,maximum_proxy_ratio=max_proxy,ratio_bound=2-1/budget,
                  cells=cells,cpu_s=round(cpu()-start,4),wall_s=round((now()-wall)/1e9,4))
    write('routeproof_test.json',result)
    print(stats,result['cpu_s'],max_proxy)
    for g,group in cells.items():
        print(g, *METHODS)
        for k,block in group.items():
            print(k,block['anchor']['queries'],*(round(block[m]['total_ns']/1e6,1) for m in METHODS))


if __name__ == '__main__':
    if sys.argv[1]=='tune':
        tune()
    elif sys.argv[1]=='evaluate':
        evaluate()
    else:
        raise SystemExit('tune or evaluate')

