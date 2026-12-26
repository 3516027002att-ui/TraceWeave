"""Exploratory post-test check from official representations and prime supports.

Separate from proofext_logic. No forward/backward solver or packed deletion
masks imported. A monotone antichain plus transversal dual enumerates all
inclusion-minimal sets of source sentences that prove or break a signed atom.
"""
from collections import defaultdict, Counter
from hashlib import sha256
import itertools
import json
import os
from pathlib import Path
import re
from time import perf_counter
from proofext_fetch import CACHE
from probe import DEFAULT

os.environ['TOKENIZERS_PARALLELISM'] = 'false'
from tokenizers import Tokenizer

BASE = Path(__file__).resolve().parent


def bit_indices(bits):
    while bits:
        b = bits & -bits
        yield b
        bits ^= b


def prime(candidates):
    kept = set()
    for item in sorted(set(candidates), key=int.bit_count):
        if not any((x & item) == x for x in kept):
            kept.add(item)
    return frozenset(kept)


def hit(supports):
    cuts = frozenset({0})
    for proof in sorted(supports, key=int.bit_count):
        cuts = prime(c | b for c in cuts for b in bit_indices(proof))
    return cuts


def atoms(rep):
    # Evaluation only. Reconstruct directly from the official metadata.
    raw = re.findall('"([^"]+)"',rep)
    assert len(raw)%4 == 0
    return [(s, p, o, '+' if sign=='+' else '-') for s,p,o,sign in zip(*[iter(raw)]*4)]


def solve(d, ids):
    templates = {k: atoms(v['representation']) for k,v in {**d['triples'], **d['rules']}.items()}
    substitutions = {'someone','something'}
    entities = {s for seq in templates.values() for s,p,o,g in seq if s not in substitutions}
    entities.update(o for seq in templates.values() for s,p,o,g in seq if p!='is')
    supports = defaultdict(frozenset)
    templates2 = []
    for k, seq in templates.items():
        if len(seq)==1:
            supports[seq[0]] |= {ids[k]}
        else:
            for entity in (sorted(entities) if any(z[0] in substitutions for z in seq) else [None]):
                converted = [(entity if s in substitutions else s,p,o,g) for s,p,o,g in seq]
                templates2.append((ids[k],converted[:-1],converted[-1]))
    while True:
        modified = False
        for key, inputs, output in templates2:
            options = {key}
            for a in inputs:
                options = {c | z for c in options for z in supports[a]}
            if not options:
                continue
            new = prime(supports[output] | options)
            if new != supports[output]:
                modified = True
                supports[output] = new
        if not modified:
            return supports


def candidate_ids(d, ids, tk):
    eligible = 0
    for key, ref in {**d['triples'], **d['rules']}.items():
        text = ref['text']
        s, p, o, sign = atoms(ref['representation'])[-1]
        lexical = ' '+o if p=='is' else ' '+re.findall(
            r'\b(needs?|visits?|sees?|chases?|eats?|likes?) the ', text)[-1]
        if len(tk.encode(lexical,add_special_tokens=False).ids)==1:
            eligible |= ids[key]
    return eligible


def merge_stats(stats, distinct, depth, qid, d, ids, eligible, proofs, cuts, examples):
    n = sum(ids.values())
    count = len(proofs)
    all_single = [c for c in cuts if c.bit_count()==1]
    covered = [c for c in cuts if c & eligible == c]
    single = [c for c in covered if c.bit_count()==1]
    pairs = [c for c in covered if c.bit_count()==2]
    higher = [c for c in covered if c.bit_count()>2]
    high_all = [c for c in cuts if c.bit_count()>2]
    earliest = min(p.bit_length() for p in proofs)
    first_set = [p for p in proofs if p.bit_length()==earliest]
    earliest_bit = 1 << (earliest-1)
    assert all(p & earliest_bit for p in first_set)
    assert not any(p.bit_length()<earliest for p in proofs)
    # Equality on this specific source position, not arbitrary word attribution.
    redundant_later = earliest_bit not in all_single
    short_len = min(p.bit_count() for p in proofs)
    earliest_len = min(p.bit_count() for p in first_set)
    old = set()
    for p in d['questions'][qid]['proofsWithIntermediates']:
        sources = set(re.findall(r'(?:triple|rule)\d+',p['representation']))
        old.add(sum(ids[x] for x in sources))
    assert all(any((u & p)==u for u in proofs) for p in old)
    metrics = dict(questions=1, minimal_support_count=count, minimal_cut_count=len(cuts),
                   multiple_minimal_supports=int(count>1), official_sets_not_minimal=sum(x not in proofs for x in old),
                   questions_missing_at_least_one_minimal_support=int(not proofs.issubset(old)),
                   questions_with_official_nonminimal_set=int(not old.issubset(proofs)),
                   earliest_proof_source_ordinal=earliest, full_source_count=len(ids),
                   first_trigger_no_longer_needed=int(redundant_later),
                   first_trigger_single_id_and_no_longer_needed=int(redundant_later and bool(earliest_bit & eligible)),
                   later_shorter_proof=int(short_len<earliest_len), necessary_token_edits=len(single),
                   all_source_necessary=len(all_single), has_joint_pair=int(bool(pairs)),
                   has_joint_no_single=int(bool(pairs) and not single), jointly_necessary_pairs=len(pairs),
                   has_joint_no_necessary_source=int(bool(pairs) and not all_single),
                   full_native_coverage=int(eligible==n), fully_covered_joint_alone=int(bool(pairs) and not single and eligible==n),
                   has_cut_beyond_pair=int(bool(high_all)), has_eligible_cut_beyond_pair=int(bool(higher)),
                   has_only_higher_order_cuts=int(bool(high_all) and min(c.bit_count() for c in cuts)>2),
                   eligible_only_higher_order=int(bool(higher) and not single and not pairs),
                   fully_covered_only_higher_order=int(bool(higher) and not single and not pairs and eligible==n),
                   has_three_way_cut=int(any(c.bit_count()==3 for c in covered)))
    stats.update(metrics)
    if distinct:
        depth['distinct_signed_target_merged'].update(metrics)
    depth[str(d['questions'][qid]['QDep'])].update(metrics)
    for label,condition in [
        ('higher_only', metrics['fully_covered_only_higher_order']),
        ('late_backup', redundant_later and earliest_bit & eligible and d['questions'][qid]['QDep']>=2),
        ('later_shorter', metrics['later_shorter_proof']),
        ('deep_pair', bool(pairs) and d['questions'][qid]['QDep']==5)]:
        if condition and label not in examples:
            def keys(mask):
                return [k for k,b in ids.items() if mask & b]
            examples[label] = dict(theory=d['id'],question=qid,depth=d['questions'][qid]['QDep'],
                                   earliest_trigger=keys(earliest_bit)[0],eligible=keys(eligible),
                                   minimal_supports=[keys(p) for p in sorted(proofs)],
                                   minimal_cuts=[keys(c) for c in sorted(cuts)])


def run():
    test = json.loads((BASE / 'proofext_test.json').read_text(encoding='utf8'))
    file = CACHE/'OWA-depth-5-meta-test.jsonl'
    with file.open('rb') as f:
        assert test['source']['sha256'] == __import__('hashlib').file_digest(f,'sha256').hexdigest()
    tokenizer = Tokenizer.from_file(str(DEFAULT/'tokenizer.json'))
    totals = Counter()
    depth = defaultdict(Counter)
    by_cut, by_support, by_family, by_min_cut = Counter(), Counter(), Counter(), Counter()
    examples = {}
    max_supports = max_cuts = unknown = 0
    start = perf_counter()
    with file.open(encoding='utf8') as f:
        for line in f:
            d = json.loads(line)
            seen = set()
            ids = {k: 1<<i for i,k in enumerate([*d['triples'], *d['rules']])}
            eligible = candidate_ids(d, ids, tokenizer)
            derived = solve(d,ids)
            cache = {}
            for key,q in d['questions'].items():
                goal = atoms(q['representation'])[0]
                opposite = (*goal[:3], '-' if goal[3]=='+' else '+')
                if q['answer']=='Unknown':
                    assert not derived[goal] and not derived[opposite]
                    unknown += 1
                    continue
                target, other = (goal,opposite) if q['answer'] else (opposite,goal)
                proofs = derived[target]
                assert proofs and not derived[other]
                if proofs not in cache:
                    cache[proofs] = hit(proofs)
                    assert hit(cache[proofs]) == proofs
                cuts = cache[proofs]
                merge_stats(totals,target not in seen,depth,key,d,ids,eligible,proofs,cuts,examples)
                seen.add(target)
                by_cut.update(c.bit_count() for c in cuts)
                by_min_cut.update([min(c.bit_count() for c in cuts)])
                by_support.update(p.bit_count() for p in proofs)
                by_family.update([len(proofs)])
                max_supports = max(max_supports,len(proofs))
                max_cuts = max(max_cuts,len(cuts))
    checks = {k:test['intervention'][k] == totals[k] for k in totals if k in test['intervention']}
    assert unknown==test['counts']['pred_Unknown'] and all(checks.values())
    result = dict(scope='Post-test exploratory audit from independently parsed OFFICIAL FORMAL metadata, using source-set antichains and minimal transversals; no claim of a second language parser.',
                  source=test['source'], script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                  frozen_test_result_sha256=sha256((BASE / 'proofext_test.json').read_bytes()).hexdigest(),
                  totals=totals, unknown=unknown, exact_packed_method_agreement=checks,
                  max_supports=max_supports,max_cuts=max_cuts,by_depth=depth,
                  all_minimal_cut_sizes=dict(sorted(by_cut.items())),
                  smallest_cut_size_per_question=dict(sorted(by_min_cut.items())),
                  all_minimal_support_sizes=dict(sorted(by_support.items())),
                  how_many_supports_per_question=dict(sorted(by_family.items())),
                  cases=examples,wall_s=round(perf_counter()-start,4))
    (BASE / 'proofext_audit.json').write_text(json.dumps(result, indent=2)+'\n',encoding='utf8')
    print(totals,by_min_cut,by_cut,by_family,checks)
    print(depth['distinct_signed_target_merged'])


if __name__ == '__main__':
    run()

