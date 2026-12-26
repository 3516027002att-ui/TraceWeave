"""Run development, freeze method, evaluate ProofWriter OWA depth-5 on CPU.

python -B resource_run.py resource_proofext_dev.json proofext_main.py dev
python -B proofext_main.py freeze
python -B resource_run.py resource_proofext_main.json proofext_main.py test
"""
from collections import Counter, defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import random
import sys
from time import perf_counter_ns as now, process_time, perf_counter
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
from tokenizers import Tokenizer, __version__ as tokenizers_version
from proofext_fetch import fetch, TAG, URL
from proofext_logic import (parse_theory, parse_sentence, oracle_atoms, answer, dual,
                            close_full, compile_full, compile_lazy, Demand, reconstruct)
from proofext_measure import (reference_matches, replay, check_interventions, check_negations)
from probe import DEFAULT, REV

BASE = Path(__file__).resolve().parent
TOKENIZER = DEFAULT / 'tokenizer.json'
FROZEN = BASE / 'proofext_frozen.json'
K = (1, 2, 4, 8, 'all')
SEED = 'pw-owa-depth5-v1-20261218'
METHODS = ('forward', 'independent', 'shared')
ORDERS = ('shuffled','original','distinct')
REPEATS = 3
PLAN = dict(
    split='ProofWriter V2020.12.3 OWA/depth-5 meta-dev for rule design, meta-test for evaluation',
    parser='Controlled grammar derived from dev. Parse theory and question strings alone, no formal representations in inference. All source and query forms independently checked against formal labels.',
    inference='Open world, explicit negation. Both signed goals. Forward baseline is indexed queue closure. Independent and shared are exact backward dependency expansion with depth-ordered least fixed points. Direct facts terminate expansion. Sharing within one theory only.',
    order='Original, deterministic shuffled within theory and first unsigned goal per shuffled order (distinct). Prefixes 1,2,4,8,all capped at total. Each block starts cold. Index compilation once/method/block. Shared retains completed nodes. Timings include one proof DAG per decidable query and exclude common text parsing, verification, tokenization, and file IO. Sum over theories of per-block median total ns among three repetitions, method order rotated.',
    operations='Grounded rule instances, antecedent incidences indexed or read once at instantiation, satisfied antecedent queue wakes, facts loaded during deduction, signed literals reached, per-query DAG nodes and support sizes. Full template parsing is always paid. Different operations have different CPU costs.',
    validation='For every question audit answer against official label, shortest depth for decidable questions, match any official support + intermediate sets, independently scan replay on selected source sentences. Every retained sentence is separately removed on replay. Unknown checked on full theory, never on empty support. Also compare three strategies across both orders.',
    token='One selected head token per eligible source. Replace property by purple or transitive verb by help(s), absent from source and questions. All unchanged IDs compared on complete theory. Skip multi-ID targets. This is source disabling for the old language. No recovery of the original tested.',
    pair='All eligible one- and two-source deletions in a packed least fixed point. Jointly necessary iff neither single changes the answer and both together do. Independently reparse and scan edited text for every single and every pair with any interaction. No use of support labels in selection.',
    negation='Delete each one-ID not in text. Positive emphatic do/does allowed. Exactly one original signed literal must flip. Independently reparse, compare full closure and repeated scans, measure answer changes across all supplied queries. Report conflict separately.',
    limits='Controlled English and known grammar. Open-ended text, unknown rules, other edits and higher-order interactions not covered. No neural inference. No proof minimality or global compression claim.',
    seed=SEED, prefixes=K, methods=METHODS, archive=URL, etag=TAG,
    tokenizer_repo='Mapika/decider-0.8b', revision=REV,
)


def fingerprint():
    names = ['proofext_main.py', 'proofext_logic.py', 'proofext_measure.py',
             'proofext_fetch.py', 'probe.py', 'resource_run.py']
    return {p.name: sha256(p.read_bytes()).hexdigest() for p in
            [BASE / name for name in names] + [TOKENIZER]}


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2)+'\n', encoding='utf8')


def batch(clauses, items, method, expected, outcomes):
    """Each method starts from parsed clauses, identical pre-parsed query list."""
    t0 = now()
    if method == 'forward':
        compiled = compile_full(clauses)
    else:
        compiled = compile_lazy(clauses)
    t1 = now()
    cache = None
    if method == 'forward':
        depths, reasons, wakes = close_full(compiled)
        total = [len(compiled[3]), sum(compiled[2]), wakes, len(compiled[0]),
                 len(depths), len(depths), 0, 0]
    elif method == 'shared':
        cache = Demand(compiled)
    else:
        total = [0]*8
    output = []
    dag_size = source_size = 0
    for key, goal in items:
        if method == 'forward':
            label = answer(depths, goal)
        else:
            if method == 'independent':
                cache = Demand(compiled)
            label = cache.expand(goal)
            depths, reasons = cache.depths, cache.reasons
            if method == 'independent':
                total[0] += cache.n_edges
                total[1] += cache.n_inputs
                total[2] += cache.n_wakes
                total[3] += cache.n_facts
                total[4] += len(cache.closed)
                total[5] += len(depths)
                total[6] += cache.n_reads
                total[7] += cache.n_reused
        proof, d = None, None
        if label in (True, False):
            root = goal if label else dual(goal)
            proof = reconstruct(reasons, root)
            d = depths[root]
            dag_size += sum(1 for k in proof[0] if k.startswith('triple')) + len(proof[1])
            source_size += len(proof[0])
        output.append((key, label, d, proof))
    if method == 'shared':
        total = [cache.n_edges, cache.n_inputs, cache.n_wakes, cache.n_facts,
                 len(cache.closed), len(cache.depths), cache.n_reads, cache.n_reused]
    t2 = now()
    counts = dict(zip(('instances','antecedent_slots','queue_wakes','facts_loaded',
                       'expanded','derived_or_direct','demand_pops','cache_hits'), total))
    counts.update(theories=1, questions=len(items), dag_nodes=dag_size,
                  proof_source_count=source_size, compile_ns=t1-t0,
                  solve_prove_ns=t2-t1, total_ns=t2-t0)
    for key, label, d, proof in output:
        assert (label, d) == expected[key], (key, method, label, d, expected[key])
        if outcomes is not None and proof:
            outcomes[key] = proof
    return counts


def sanity():
    text = ('Anne is red. Bob is blue. If someone is red and blue then they are nice. '
            'If someone is kind then they are big. If someone is big then they are kind. '
            'If someone is nice then they are not kind.')
    queries = ['Anne is nice.', 'Anne is kind.', 'Bob is big.', 'Anne is not red.']
    for x,expected in ((text, ['Unknown']*3+[False]),
                       ('Anne is blue. '+text, [True, False, 'Unknown', False]),
                       ('Anne is blue. Anne is kind. '+text, [True, 'Conflict', 'Unknown', False])):
        clauses, _ = parse_theory(x)
        m = Demand(compile_lazy(clauses))
        forward, _, _ = close_full(compile_full(clauses))
        for q,label in zip(queries, expected):
            atom = parse_sentence(q)[1]
            assert m.expand(atom) == answer(forward,atom) == label
            assert m.expand(dual(atom)) == answer(forward,dual(atom))


def run(split):
    tokenhash = fingerprint()
    if split == 'test':
        frozen = json.loads(FROZEN.read_text(encoding='utf8'))
        assert tokenhash == frozen['sha256'] and json.loads(json.dumps(PLAN)) == frozen['protocol']
    sanity()
    filename, meta = fetch(f'OWA/depth-5/meta-{split}.jsonl')
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    result = dict(split=split, source=meta, sha256=tokenhash, protocol=PLAN,
                  environment=dict(python=platform.python_version(),tokenizers=tokenizers_version,
                                   processor=platform.processor()))
    start, proc = perf_counter(), process_time()
    counts, interventions, negations = Counter(), Counter(), Counter()
    depth, groups = defaultdict(Counter), defaultdict(Counter)
    cost = {order: {str(k): {method: Counter() for method in METHODS} for k in K}
            for order in ORDERS}
    examples = {}
    seen = set()
    with filename.open(encoding='utf8') as src:
        for row in src:
            data = json.loads(row)
            docid, text = data['id'], data['theory']
            assert docid not in seen
            seen.add(docid)
            t = now()
            clauses, spans = parse_theory(text)
            questions = {key: parse_sentence(x['question'])[1] for key,x in data['questions'].items()}
            counts['parse_text_and_questions_ns'] += now()-t
            counts['theories'] += 1
            counts['all_questions'] += len(questions)
            counts['source_sentences'] += len(clauses)
            counts['chars'] += len(text)
            refs = {**data['triples'], **data['rules']}
            assert refs.keys() == clauses.keys()
            for key,(body, head) in clauses.items():
                lo, hi = spans[key]
                counts['source_rule' if body else 'source_fact'] += 1
                counts['exact_source_span'] += text[lo:hi] == refs[key]['text']
                counts['exact_parse'] += (*body, head)==oracle_atoms(refs[key]['representation'])
            compiled = compile_full(clauses)
            depths, reasons, _ = close_full(compiled)
            independent = replay(clauses, clauses)
            assert set(depths) == independent
            expected = {}
            for qid, goal in questions.items():
                label = answer(depths, goal)
                root = goal if label else dual(goal)
                expected[qid] = (label, depths[root] if label in (True,False) else None)
                ref = data['questions'][qid]
                counts['exact_query_parse'] += (goal,)==oracle_atoms(ref['representation'])
                counts['correct'] += label == ref['answer']
                counts['pred_'+str(label)] += 1
                if label == 'Unknown':
                    assert goal not in independent and dual(goal) not in independent
                    counts['unknown_double_checked'] += 1
            ordered = list(questions.items())
            shuffled = list(ordered)
            random.Random(SEED+docid).shuffle(shuffled)
            distinct = list({a[:3]:(k,a) for k,a in reversed(shuffled)}.values())
            distinct = [item for item in shuffled if item in distinct]
            traced = {}
            for order, entries in [('shuffled',shuffled),('original',ordered),('distinct',distinct)]:
                for k in K:
                    items = entries if k=='all' else entries[:k]
                    runs = defaultdict(list)
                    for rep in range(REPEATS):
                        shift = (counts['theories']+rep)%3
                        for method in METHODS[shift:] + METHODS[:shift]:
                            keep = order=='shuffled' and k=='all' and method=='shared' and rep==0
                            runs[method].append(batch(clauses, items, method, expected, traced if keep else None))
                    for method, trials in runs.items():
                        stats = sorted(trials, key=lambda x:x['total_ns'])[len(trials)//2]
                        cost[order][str(k)][method].update(stats)
            for qid,(support,mids) in traced.items():
                ref = data['questions'][qid]
                label, d = expected[qid]
                goal = questions[qid]
                matches, proof_matches = reference_matches(ref,support,mids)
                ok = answer(replay(clauses, support), goal) == label
                indispensable = sum(answer(replay(clauses,support-{k}),goal)!=label for k in support)
                metrics = dict(proved=1, exact_depth=int(d==ref['QDep']),
                               official_any_support=int(matches), official_support_and_mids=int(proof_matches),
                               official_multi=int(len(ref['proofsWithIntermediates'])>1),
                               replay_sufficient=int(ok), replay_deletions=len(support),
                               replay_deletion_changes=indispensable,
                               replay_subset_minimal=int(ok and indispensable==len(support)))
                counts.update(metrics)
                groups[d].update(metrics)
                if not proof_matches and 'proof_disagreement' not in examples:
                    examples['proof_disagreement'] = dict(theory=docid,question=qid,support=sorted(support))
            check_interventions(text,clauses,spans,compiled,questions,depths,traced,
                                tokenizer,interventions,depth,examples,docid)
            check_negations(text, clauses, spans, questions, depths, traced, tokenizer, negations, examples, docid)
    result.update(counts=counts, proof_by_depth=dict(sorted(groups.items())),
                  intervention=interventions, intervention_by_depth=dict(sorted(depth.items())),
                  negation=negations, sampled_cases=examples, costs=cost, wall_s=round(perf_counter()-start,4),
                  process_cpu_s=round(process_time()-proc,4))
    write(BASE / f'proofext_{split}.json',result)
    print(split,counts,interventions)
    for key,methods in cost['shuffled'].items():
        print(key,{m: (v['instances'],v['antecedent_slots'],round(v['total_ns']/1e6,2)) for m,v in methods.items()})
    print('process CPU seconds',result['process_cpu_s'])


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'freeze':
        dev = json.loads((BASE / 'proofext_dev.json').read_text(encoding='utf8'))
        assert dev['sha256'] == fingerprint()
        write(FROZEN, dict(sha256=fingerprint(), protocol=PLAN,
                           dev_sha256=sha256((BASE / 'proofext_dev.json').read_bytes()).hexdigest()))
        print('frozen',sha256(FROZEN.read_bytes()).hexdigest())
    elif mode in ('dev', 'test'):
        run(mode)
    else:
        raise SystemExit('choose dev, freeze, test')

