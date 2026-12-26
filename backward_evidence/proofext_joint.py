"""Post-test replays of high-order interactions and prefix timing in raw text."""
from collections import Counter
from itertools import combinations
from hashlib import sha256
from pathlib import Path
import json, os
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
from tokenizers import Tokenizer
from proofext_fetch import CACHE
from proofext_logic import parse_theory, parse_sentence, dual, answer, compile_full, close_full
from proofext_measure import replay, edit_candidates
from proofext_audit import solve, hit, candidate_ids
from probe import DEFAULT

BASE = Path(__file__).resolve().parent


def edited(text, edits, keys, orig_ids, tk):
    revised = text
    changes = [edits[k] for k in keys]
    for a,b,pos,orig,alt,repl in sorted(changes,reverse=True):
        revised = revised[:a]+repl+revised[b:]
    new = tk.encode(revised,add_special_tokens=False).ids
    diff = {i for i,(x,y) in enumerate(zip(orig_ids,new)) if x!=y}
    assert len(new)==len(orig_ids) and diff=={v[2] for v in changes}
    cls, _ = parse_theory(revised)
    return replay(cls,cls)


def run():
    tk = Tokenizer.from_file(str(DEFAULT/'tokenizer.json'))
    stats, examples = Counter(), {}
    filename = CACHE/'OWA-depth-5-meta-test.jsonl'
    with filename.open(encoding='utf8') as file:
        for raw in file:
            d = json.loads(raw)
            text = d['theory']
            cls, spans = parse_theory(text)
            ids = {k:1<<i for i,k in enumerate(cls)}
            supports = solve(d,ids)
            # Source-order relevance. Reparse each original sentence prefix,
            # independently of the antichain method.
            first = {}
            for k,(lo,hi) in spans.items():
                prefix, _ = parse_theory(text[:hi])
                depths,_,_ = close_full(compile_full(prefix))
                for atom in depths:
                    first.setdefault(atom,k)
            eligible = candidate_ids(d, ids, tk)
            edits = {}
            orig_ids = tk.encode(text,add_special_tokens=False).ids
            for qid,q in d['questions'].items():
                if q['answer']=='Unknown':
                    continue
                question = parse_sentence(q['question'])[1]
                target = question if q['answer'] else dual(question)
                proofs = supports[target]
                trigger = first[target]
                ordinal = min(p.bit_length() for p in proofs)
                assert ids[trigger].bit_length()==ordinal
                stats['prefix_first_agreement'] += 1
                subsequent = any(not p & ids[trigger] for p in proofs)
                if subsequent:
                    stats['later_backup'] += 1
                    if ids[trigger]&eligible:
                        if not edits:
                            edits = edit_candidates(text, cls, spans, tk, Counter())
                        prefix_text = text[:spans[trigger][1]]
                        prefix_ids = tk.encode(prefix_text,add_special_tokens=False).ids
                        assert target not in edited(prefix_text,edits,[trigger],prefix_ids,tk)
                        assert target in edited(text,edits,[trigger],orig_ids,tk)
                        stats['prefix_necessary_full_redundant_confirmed'] += 1
                cuts = hit(proofs)
                size = min(c.bit_count() for c in cuts)
                if size < 3:
                    continue
                assert eligible==sum(ids.values())
                if not edits:
                    edits = edit_candidates(text, cls, spans, tk, Counter())
                stats['questions_minimum_'+str(size)] += 1
                failure = min(c for c in cuts if c.bit_count()==size)
                bad = [k for k,b in ids.items() if failure&b]
                for k in range(1,size):
                    for keys in combinations(cls,k):
                        assert answer(edited(text,edits,keys,orig_ids,tk),question)==q['answer']
                        stats['tests_smaller_than_required_'+str(k)] += 1
                assert answer(edited(text,edits,bad,orig_ids,tk),question)=='Unknown'
                stats['one_minimum_failure_reproduced'] += 1
                examples.setdefault(str(size),dict(theory=d['id'],question=qid,depth=q['QDep'],
                                    changes={k:edits[k] for k in bad},original=q['answer'],joint='Unknown'))
    base = json.loads((BASE/'proofext_audit.json').read_text(encoding='utf8'))
    assert stats['one_minimum_failure_reproduced']==base['totals']['has_only_higher_order_cuts']
    assert stats['later_backup']==base['totals']['first_trigger_no_longer_needed']
    assert stats['prefix_necessary_full_redundant_confirmed']==base['totals']['first_trigger_single_id_and_no_longer_needed']
    result = dict(scope='Post-test. Every lower cardinality native edit set and one minimum failing set per high-order-only query. Confirm first triggering source by chronology. Test every eligible triggering-head edit that loses necessity later.',
                  sha256=sha256(Path(__file__).read_bytes()).hexdigest(),stats=stats,examples=examples,
                  audit_sha256=sha256((BASE/'proofext_audit.json').read_bytes()).hexdigest())
    (BASE/'proofext_joint.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print(stats,examples)


if __name__ == '__main__':
    run()

