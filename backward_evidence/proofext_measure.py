"""Pure evaluation and counterfactual checks for proofext_logic."""
from collections import Counter, defaultdict
from itertools import combinations
import re
from proofext_logic import (answer, dual, parse_sentence, parse_theory, oracle_atoms,
                            compile_full, close_full)


def replay(clauses, keys):
    """Independent slow repeated scans, fresh grounding on retained sources only."""
    domain = set()
    base = set()
    rules = []
    for key in keys:
        body, head = clauses[key]
        for s, p, o, _ in body + (head,):
            if s not in ('something', 'someone'):
                domain.add(s)
            if p != 'is':
                domain.add(o)
        if body:
            rules.append((body, head))
        else:
            base.add(head)

    def substitute(atom, s):
        return (s, *atom[1:]) if atom[0] in ('someone', 'something') else atom

    while True:
        extra = set()
        for body, head in rules:
            for x in domain:
                if all(substitute(a, x) in base for a in body):
                    extra.add(substitute(head, x))
        if not extra - base:
            return base
        base.update(extra)


def reference_matches(question, support, mids):
    same_support = same_proof = False
    for proof in question['proofsWithIntermediates']:
        sources = frozenset(re.findall(r'triple\d+|rule\d+', proof['representation']))
        atoms = frozenset(oracle_atoms(x['representation'])[0]
                          for x in (proof['intermediates'] or {}).values())
        same_support |= sources == support
        same_proof |= sources == support and atoms == mids
    return same_support, same_proof


def deletion_masks(clauses, compiled):
    """Compute all single and double source removals in parallel.

    World 0 is the original. World 1..n drops source 1..n respectively.
    Each additional world drops its assigned pair. This is exact for this
    finite family of changes. Compute a least fixed point with Python int masks.
    """
    keys = tuple(clauses)
    pairs = list(combinations(keys, 2))
    n = 1 + len(keys) + len(pairs)
    all_bits = (1 << n) - 1
    one = {key: 1 << i for i, key in enumerate(keys, 1)}
    two = {pair: 1 << i for i, pair in enumerate(pairs, 1+len(keys))}
    enabled = {k: all_bits ^ one[k] for k in keys}
    for (a, b), bit in two.items():
        enabled[a] ^= bit
        enabled[b] ^= bit
    masks = defaultdict(int)
    for key, (body, head) in clauses.items():
        if not body:
            masks[head] |= enabled[key]
    while True:
        changed = False
        for e in compiled[-1]:
            value = enabled[e.key]
            for a in e.body:
                value &= masks[a]
            if value & ~masks[e.head]:
                masks[e.head] |= value
                changed = True
        if not changed:
            return one, two, masks


def edit_candidates(text, clauses, spans, tokenizer, counts):
    """A fresh head symbol cannot have a consumer or coincide with an old query.
    Pin one native token per eligible source. Verify offsets and ID equality
    for the entire theory, not just the altered word.
    """
    enc = tokenizer.encode(text, add_special_tokens=False)
    counts['source_native_ids'] += len(enc.ids)
    by_span = {bounds: i for i, bounds in enumerate(enc.offsets)}
    edits = {}
    for key, (body, head) in clauses.items():
        lo, hi = spans[key]
        sentence = text[lo:hi]
        _, p, obj, _ = head
        if p == 'is':
            a, b = hi - len(obj) - 2, hi - 1
            replacement = ' purple'
            assert text[a:b] == ' ' + obj
        else:
            match = list(re.finditer(r' (needs?|visits?|sees?|chases?|eats?|likes?) the ', sentence))[-1]
            a, b = lo+match.start(), lo+match.end(1)
            replacement = ' helps' if match[1].endswith('s') else ' help'
        if (a, b) not in by_span:
            counts['multi_id_head_skipped'] += 1
            continue
        pos = by_span[a, b]
        revised = text[:a] + replacement + text[b:]
        alt = tokenizer.encode(revised, add_special_tokens=False)
        assert enc.ids[:pos] == alt.ids[:pos] and enc.ids[pos+1:] == alt.ids[pos+1:]
        assert enc.ids[pos] != alt.ids[pos]
        newbody, newhead = parse_sentence(revised[lo:hi+len(replacement)-(b-a)])
        assert newbody == body and newhead != head
        edits[key] = (a, b, pos, enc.ids[pos], alt.ids[pos], replacement)
        counts['single_edits'] += 1
    return edits


def verify_edited_theory(text, edits, keys, targets, masks, maskbit, tokenizer, counts):
    """A second parse and a full independent source replay on actual altered text."""
    revised = text
    changed = sorted((edits[k] for k in keys), reverse=True)
    for a, b, pos, orig, alt, repl in changed:
        revised = revised[:a] + repl + revised[b:]
    original = tokenizer.encode(text, add_special_tokens=False).ids
    variant = tokenizer.encode(revised, add_special_tokens=False).ids
    assert len(original) == len(variant)
    assert {i for i,(x, y) in enumerate(zip(original, variant)) if x != y} == {x[2] for x in changed}
    changed_clauses, _ = parse_theory(revised)
    reachable = replay(changed_clauses, changed_clauses)
    for target in targets:
        for a in (target, dual(target)):
            assert (a in reachable) == bool(masks[a] & maskbit)
        counts['edited_text_question_checks'] += 1
    counts['edited_text_replays'] += 1


def check_interventions(text, clauses, spans, compiled, questions, depths, traced,
                        tokenizer, stats, bydepth, examples, theory_id):
    counts = Counter()
    one, two, masks = deletion_masks(clauses, compiled)
    edits = edit_candidates(text, clauses, spans, tokenizer, counts)
    all_queries = list(questions.values())
    assert all(a[1] != 'helps' and a[2] != 'purple'
               for body, head in clauses.values() for a in (*body,head))
    assert all(a[1] != 'helps' and a[2] != 'purple' for a in all_queries)
    # Check all edited single heads and EVERY pair that hides a joint effect.
    checks = {(key,): one[key] for key in edits}
    for qid, goal in questions.items():
        assert all(bool(masks[a] & 1) == (a in depths) for a in (goal, dual(goal)))
        label = answer(depths, goal)
        if label not in (True, False):
            counts['unknown_questions_excluded'] += 1
            continue
        root = goal if label else dual(goal)
        support, mids = traced[qid]
        lost = {k for k, bit in one.items() if not masks[root] & bit}
        assert lost <= support
        strict = lost & edits.keys()
        eligible = support & edits.keys()
        joint = [(a,b) for (a,b), bit in two.items()
                 if a in edits and b in edits and a not in lost and b not in lost and not masks[root] & bit]
        assert all(a in support or b in support for a,b in joint)
        for pair in joint:
            checks[pair] = two[pair]
        if joint and 'joint' not in examples:
            a,b = pair = joint[0]
            examples['joint'] = dict(theory=theory_id, question=qid, depth=depths[root],
                                     one_proof=sorted(support), all_indispensable_sources=sorted(lost),
                                     pair=pair, edit_a=edits[a], edit_b=edits[b],
                                     original=label, edit_a_only=label, edit_b_only=label, both='Unknown')
        if depths[root] == 5 and strict and 'deep' not in examples:
            k = sorted(strict)[0]
            examples['deep'] = dict(theory=theory_id,question=qid,one_proof=sorted(support),
                                    source=k, edit=edits[k], original=label, altered='Unknown')
        num_edits = len(edits)
        metrics = dict(questions=1, sources=len(clauses), on_proof=len(support),
                       all_source_necessary=len(lost), eligible_on_proof=len(eligible),
                       eligible_single_tests=num_edits, necessary_token_edits=len(strict),
                       insensitive_on_proof=len(eligible-strict),
                       has_insensitive_on_proof=int(bool(eligible-strict)),
                       has_necessary=int(bool(strict)), all_eligible_necessary=int(eligible==strict),
                       eligible_pair_tests=num_edits*(num_edits-1)//2, jointly_necessary_pairs=len(joint),
                       has_joint_pair=int(bool(joint)),
                       has_joint_outside_proof=int(any(a not in support or b not in support for a,b in joint)),
                       has_joint_no_single=int(bool(joint) and not strict),
                       has_joint_no_necessary_source=int(bool(joint) and not lost),
                       full_native_coverage=int(num_edits==len(clauses)),
                       fully_covered_joint_alone=int(bool(joint) and not lost and num_edits==len(clauses)))
        counts.update(metrics)
        bydepth[depths[root]].update(metrics)
    for keys, bit in checks.items():
        verify_edited_theory(text, edits, keys, all_queries, masks, bit, tokenizer, counts)
        counts['single_full_replays' if len(keys)==1 else 'pair_full_replays'] += 1
    stats.update(counts)


def check_negations(text, clauses, spans, questions, depths, traced, tokenizer, stats, examples, docid):
    """Delete exactly the native token ' not'. Check whether the altered
    statement changes an answer, including conflict and newly provable cases.
    """
    original = tokenizer.encode(text, add_special_tokens=False)
    by_span = {span: i for i,span in enumerate(original.offsets)}
    for m in re.finditer(r' not\b', text):
        stats['occurrences'] += 1
        if m.span() not in by_span:
            stats['multi_id_skipped'] += 1
            continue
        index = by_span[m.span()]
        key = next(k for k,(lo,hi) in spans.items() if lo <= m.start() and hi >= m.end())
        changed = text[:m.start()] + text[m.end():]
        alt = tokenizer.encode(changed, add_special_tokens=False)
        assert original.ids[:index] + original.ids[index+1:] == alt.ids
        parsed, _ = parse_theory(changed)
        assert [k for k in clauses if clauses[k] != parsed[k]] == [key]
        atoms = lambda clause: clause[0] + (clause[1],)
        left, right = atoms(clauses[key]), atoms(parsed[key])
        diff = [(i,a,b) for i,(a,b) in enumerate(zip(left,right)) if a!=b]
        assert len(left)==len(right) and len(diff)==1 and diff[0][1][-1]=='-' and dual(diff[0][1])==diff[0][2]
        zone = 'fact' if len(left)==1 else 'conclusion' if diff[0][0]==len(left)-1 else 'premise'
        stats['native_deleted'] += 1
        stats[zone+'_edits'] += 1
        after, _, _ = close_full(compile_full(parsed))
        assert set(after) == replay(parsed,parsed)
        n_changed = 0
        for qid,t in questions.items():
            stats['comparisons'] += 1
            before, following = answer(depths,t), answer(after,t)
            if before == following:
                continue
            stats['changed'] += 1
            stats[zone+'_changed'] += 1
            stats[f'{before}_to_{following}'] += 1
            n_changed += 1
            if before in (True, False):
                original_depth = depths[t if before else dual(t)]
                stats['changed_original_depth_'+str(original_depth)] += 1
                stats['changed_with_source_outside_original_proof'] += key not in traced[qid][0]
                if original_depth >= 4 and 'negation' not in examples:
                    examples['negation'] = dict(theory=docid, question=qid, source=key,
                                                zone=zone, char_span=m.span(), native_offset=index,
                                                native_id=original.ids[index], before=before,
                                                after=following, depth=original_depth)
        stats['edits_with_change'] += n_changed>0
        stats['max_changed_in_theory'] = max(n_changed,stats['max_changed_in_theory'])

