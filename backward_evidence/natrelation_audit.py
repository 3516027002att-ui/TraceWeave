"""已见 NatLang 的事后核验。只读默认模式，--write 只创建本实验的 JSON。

不调用网络、分词器、神经模型或计时函数。冻结分组模型只接收正文和问题。
"""
from pathlib import Path
from collections import Counter, defaultdict
from hashlib import file_digest
from math import comb
from random import Random
import json
import os
import re
import sys
import tempfile
import psutil

P = psutil.Process()
if os.name == 'nt':
    P.nice(psutil.IDLE_PRIORITY_CLASS)
else:
    P.nice(15)
P.cpu_affinity([P.cpu_affinity()[0]])
assert len(P.cpu_affinity()) == 1
if psutil.virtual_memory().available < 225 * 2**20:
    raise MemoryError('整机可用内存过低')
from natrewrite_logic import Graph, split, statement, query, ATTRS, NAMES
from natrewrite_eval import align, extract, references
from ambiguity_logic import score_tables, Pending, adapt

D = Path(__file__).resolve().parent
CACHE = Path(tempfile.gettempdir()) / 'openo1-proofext-181233-ba19'
OUT = D / 'natrelation_results.json'
ATTR = sorted(ATTRS)
IDX = {a: i for i, a in enumerate(ATTR)}
assert len(ATTR) == 10
S = 1 << len(ATTR)
ALL = (1 << S) - 1
PLANES = tuple(sum(1 << j for j in range(S) if j >> i & 1) for i in range(len(ATTR)))
BY_SIZE = tuple(sum(1 << j for j in range(S) if j.bit_count() == i) for i in range(11))
K = (1, 4, 8, 12)
OFF = re.compile(r'\("([^"]+)" "is" "([^"]+)" "([+-])"\)')


def load(name):
    return json.loads((D / name).read_text(encoding='utf8'))


def sha(path):
    with path.open('rb') as f:
        return file_digest(f, 'sha256').hexdigest()


def check_files():
    lock = load('natrewrite_frozen.json')
    assert sha(D / 'natrewrite_frozen.json') == '65c335def2e8584744bb7d8bd6c2f577e5d6fdc46c881bab4fb830578420d6c8'
    expected = {**lock['sha256'], 'natrewrite_model.json': lock['model_sha256'],
                'natrewrite_dev.json': lock['dev_sha256']}
    for name, h in load('ambiguity_results.json')['files'].items():
        assert expected.setdefault(name, h) == h
    for sp in ('dev', 'test'):
        for name, h in load('natbudget_audit_' + sp + '.json')['hashes'].items():
            if name != 'tokenizer.json':
                assert expected.setdefault(name, h) == h
    for path, h in expected.items():
        assert sha(D / path) == h, path
    for name in ('natrewrite_frozen.json', 'natrewrite_test.json', 'ambiguity_results.json',
                 'natbudget_audit_dev.json', 'natbudget_audit_test.json', 'natrelation_audit.py'):
        expected[name] = sha(D / name)
    return expected


def official(row, parts):
    """重新读官方四元组，与旧验证程序及词序对齐逐条比对。"""
    locations, bindings, report = align(row, parts)
    assert report['valid'] and not report['part_spans_two_units']
    prior = extract(row, locations)
    result = {}
    for k, meta in (row['triples'] | row['rules']).items():
        atoms = OFF.findall(meta['representation'])
        assert atoms and all(a in IDX and sign == '+' for _, a, sign in atoms)
        span = tuple(sorted(locations[row['mappings'][k]]))
        head = atoms[-1][1]
        body = frozenset(a for _, a, _ in atoms[:-1])
        assert len(body) + 1 == len(atoms) and head not in body
        if body:
            assert k in row['rules'] and all(x in ('someone', 'something') for x, _, _ in atoms)
            entity = None
        else:
            entity = atoms[0][0].lower()
            assert k in row['triples'] and entity in NAMES
        assert prior[k] == (frozenset(span), entity, body, head)
        result[k] = span, entity, body, head
    assert result.keys() == prior.keys() and len(set(result.values())) == len(result)
    return list(result.values()), bindings, locations, prior


def decode(groups, units):
    rows = []
    for span, (tag, name, values) in zip(groups, units, strict=True):
        if tag == 'fact':
            rows.extend((span, name, frozenset(), a) for a in sorted(values))
        elif tag == 'rule':
            rows.append((span, None, values, name))
        else:
            assert tag == 'skip'
    return rows


def projections(rows):
    fields = defaultdict(set)
    for span, who, body, h in rows:
        fields['source_props'].update((span, a) for a in body | {h})
        if who:
            fields['fact_subject'].add((span, who))
            fields['fact_attr'].add((span, h))
            fields['fact_binding'].add((span, who, h))
            fields['fact_content'].add((who, h))
        else:
            fields['rule_attrs'].add((span, body | {h}))
            fields['rule_body'].add((span, body))
            fields['rule_head'].add((span, h))
            fields['rule_directed'].add((span, body, h))
            fields['rule_edges'].update((span, b, h) for b in body)
            fields['rule_content'].add((body, h))
    return fields


def compare_fields(ref, pred, stats):
    for field in sorted(ref.keys() | pred.keys()):
        gold, obs = ref[field], pred[field]
        stats[field].update(reference=len(gold), predicted=len(obs), matched=len(gold & obs),
                            missing=len(gold - obs), extra=len(obs - gold), documents_unequal=int(gold != obs))


def program(rows):
    facts = defaultdict(set)
    rules = []
    for _, who, body, h in rows:
        if who:
            facts[who].add(IDX[h])
        else:
            rules.append((IDX[h], tuple(sorted(IDX[a] for a in body))))
    return dict(facts), tuple(rules)


def bit_closure(facts, rules):
    """第 j 位是加入属性集合 j 后的可证性。第 0 位对应原文。"""
    current = list(PLANES)
    for x in facts:
        current[x] = ALL
    while True:
        more = False
        for head, body in rules:
            add = ALL
            for a in body:
                add &= current[a]
            if add & ~current[head]:
                current[head] |= add
                more = True
        if not more:
            return tuple(current)


def scalar(facts, rules, extra=()):
    reached = set(extra) | set(facts)
    while True:
        more = {h for h, cond in rules if all(b in reached for b in cond)} - reached
        if not more:
            return reached
        reached.update(more)


def whole(facts, rules, people):
    table = {s: bit_closure(facts.get(s, ()), rules) for s in people}
    for s in people:
        assert {i for i, v in enumerate(table[s]) if v & 1} == scalar(facts.get(s, ()), rules)
    return table


def present(table):
    return {(s, ATTR[a]) for s, v in table.items() for a, bit in enumerate(v) if bit & 1}


def outcomes(stats, pairs, ref, pred):
    c = Counter()
    for pair in pairs:
        ok, claim = pair in ref, pair in pred
        c['proved' if ok else 'unknown'] += 1
        c['lost' if ok else 'spurious'] += int(ok != claim)
    stats.update(c)
    stats.update(n=len(pairs), docs=1, error_docs=int(bool(c['lost'] + c['spurious'])),
                 lost_docs=int(bool(c['lost'])), spurious_docs=int(bool(c['spurious'])))
    return c


def changes(facts, rules, people):
    """只改已有理论的一处。替换后与别的来源重复的条目也保留。"""
    for s in sorted(facts):
        for a in sorted(facts[s]):
            residual = facts[s] - {a}
            for b in range(len(ATTR)):
                if b != a:
                    yield 'attribute', (s, ATTR[a], ATTR[b]), {s: residual | {b}}, rules, None, b in residual
            for t in people:
                if s != t:
                    known = facts.get(t, set())
                    yield 'subject', (s, t, ATTR[a]), {s: residual, t: known | {a}}, rules, None, a in known
    for i, (h, body) in enumerate(rules):
        for a in body:
            r = (a, tuple(sorted((set(body) - {a}) | {h})))
            yield ('direction', (i, ATTR[h], ATTR[a]), {}, rules[:i] + (r,) + rules[i+1:],
                   ((h, body), r), r in rules)


def local_test(old_program, new_program, people, base, truth, counts):
    """只核验双方差异子句。在同一主体、同一侧、相同前提下复用一次闭包。"""
    def grounded(prog):
        facts, rules = prog
        clauses = {(who, (), k) for who, ls in facts.items() for k in ls}
        clauses.update((who, body, h) for who in people for h, body in rules)
        return clauses
    a, b = grounded(old_program), grounded(new_program)
    requests = defaultdict(set)
    for side, diff in enumerate((b - a, a - b)):
        for who, body, h in diff:
            requests[side, who, body].add(h)
    counts.update(docs=1, changed_sets=int(bool(requests)), calls=len(requests),
                  goals=sum(map(len, requests.values())), subjects=len(people), exhaustive_pairs=len(people)*S)
    missed = 0
    for (side, who, body), goals in requests.items():
        f, rules = (old_program, new_program)[side]
        got = scalar(f.get(who, ()), rules, body)
        mask = 1 << sum(1 << i for i in body)
        target = (base, truth)[side][who]
        assert got == {i for i, v in enumerate(target) if v & mask}
        missed += len(goals - got)
    assert bool(missed) == (base != truth)
    counts.update(misses=missed, non_equivalent_docs=int(bool(missed)))


def probe_edits(docid, facts, rules, people, base, pair_set, orders, stats, examples):
    """枚举受控改写。另用局部 Horn 蕴含逐一验证全扩展是否等价。"""
    allowed = {s: {IDX[h] for x, h in pair_set if x == s} for s in people}
    for kind, change, replace, altered, swapped, duplicate in changes(facts, rules, people):
        c = stats[kind]
        c['variants'] += 1
        c['duplicate_target'] += int(duplicate)
        c['paired_supplements_affected_people'] += S * (len(people) if swapped else len(replace))
        c['paired_supplements_all_people'] += S * len(people)
        c['paired_supplements_up_to_one'] += 11 * len(people)
        c['paired_supplements_up_to_three'] += sum(comb(len(ATTR), j) for j in range(4)) * len(people)
        affected = 0
        visible = set()
        now = set()
        any_change = 0
        differs = False
        shortest_witness = 11
        calls = 0
        for s in (people if swapped else replace):
            f = facts.get(s, set())
            f2 = replace.get(s, f)
            new = bit_closure(f2, altered)
            old = base[s]
            if swapped:
                (before, body), (after, body2) = swapped
                # 任一侧新增的一条规则若能被另一侧在其前提下推出，就对所有补充事实冗余。
                for head, premise, scan, other, own in ((before, body, altered, new, old),
                                                        (after, body2, rules, old, new)):
                    calls += 1
                    pass_one = head in scalar(f, scan, premise)
                    code = sum(1 << i for i in premise)
                    assert pass_one == bool((other[head] >> code) & 1)
                    if pass_one:
                        continue
                    if not differs:
                        c['calls_to_first_or_all'] += calls
                    differs = True
                    # 只有两边本来都知道的属性可以直接从见证前提中去掉。
                    witness = sum(1 << i for i in premise if not (new[i] & old[i] & 1))
                    assert (own[head] >> witness) & 1 and not (other[head] >> witness) & 1
                    shortest_witness = min(shortest_witness, witness.bit_count())
            else:
                first, second = scalar(f2, rules), scalar(f, rules)
                calls += 2
                differs |= not f <= first or not f2 <= second
                assert first == {i for i, v in enumerate(new) if v & 1}
                assert second == {i for i, v in enumerate(old) if v & 1}
            for i, (x, y) in enumerate(zip(old, new)):
                diff = x ^ y
                if not diff:
                    continue
                affected += diff.bit_count()
                any_change |= diff
                if diff & 1:
                    pair = (s, ATTR[i])
                    now.add(pair)
                    if i in allowed[s]:
                        visible.add(pair)
                        c['lost_pairs' if x & 1 else 'spurious_pairs'] += 1
        assert differs == bool(any_change)
        c['scalar_full_scan_calls'] += calls
        if swapped and not differs:
            c['calls_to_first_or_all'] += calls
        assert visible == now & pair_set
        c['all_supplement_differences'] += affected
        c['current_pair_changes'] += len(now)
        c['current_detectable'] += int(bool(now))
        c['asked_detectable'] += int(bool(visible))
        c['future_detectable'] += int(differs)
        c['equivalent'] += int(not differs)
        c['duplicate_equivalent'] += int(duplicate and not differs)
        if differs:
            minimum = next(j for j, plane in enumerate(BY_SIZE) if plane & any_change)
            c['min_added_' + str(minimum)] += 1
            c['single_or_empty'] += int(minimum <= 1)
            if swapped and minimum > 0:
                assert minimum <= shortest_witness <= 3
                c['extra_witness_' + str(shortest_witness - minimum)] += 1
            category = 'asked' if visible else 'unasked' if now else 'requires_new_facts'
            c[category] += 1
            name = kind + '_' + category
            if name not in examples:
                examples[name] = dict(id=docid, change=change, min_extra=minimum,
                                      changed_pairs=sorted(now), asked_changed=sorted(visible))
                if swapped:
                    examples[name].update(original_body=[ATTR[i] for i in swapped[0][1]],
                                          changed_body=[ATTR[i] for i in swapped[1][1]])
                if not now:
                    j = (any_change & BY_SIZE[minimum]) & -(any_change & BY_SIZE[minimum])
                    extension = j.bit_length() - 1
                    extra = [i for i in range(len(ATTR)) if extension >> i & 1]
                    for subject in people:
                        x = scalar(facts.get(subject, ()), rules, extra)
                        y = scalar(replace.get(subject, facts.get(subject, ())), altered, extra)
                        if x != y:
                            examples[name].update(subject=subject, extra=[ATTR[i] for i in extra],
                                lost=sorted(ATTR[i] for i in x-y), spurious=sorted(ATTR[i] for i in y-x))
                            break
                    assert 'subject' in examples[name]
        m, v = len(pair_set), len(visible)
        if v:
            for order_name, targets in orders.items():
                first = next(j for j, pair in enumerate(targets, 1) if pair in visible)
                for n in K:
                    c[order_name + '_k' + str(n)] += int(first <= n)
            for n in K:
                c['expected_k' + str(n)] += 1 - comb(m-v, n) / comb(m, n)


def actual_exposure(ref, prediction, pairs, stats):
    """模型实际错误的全部单主体补充结果。已有目标与未问目标分开。"""
    for s in ref:
        union = 0
        for i, (x, y) in enumerate(zip(ref[s], prediction[s])):
            d = x ^ y
            union |= d
            stats['pair_supplements'] += S
            stats['lost'] += (x & ~y).bit_count()
            stats['spurious'] += (y & ~x).bit_count()
            if d:
                stats['changed_pair_somewhere'] += 1
                if not d & 1:
                    stats['only_after_supplement'] += 1
                    stats['only_after_supplement_among_asked'] += int((s, ATTR[i]) in pairs)
        stats['subject_worlds'] += S
        stats['changed_subject_worlds'] += union.bit_count()


def ambiguity_flags(parts, pending, pred_now):
    """不读参考。改变未定边界，逐一重算哪些主体属性的可证状态能变化。"""
    hard = list(pending.hidden)
    varied = set()
    flags = set()
    for mask in range(1 << len(hard)):
        decisions = pending.init | {i: bool(mask >> j & 1) for j, i in enumerate(hard)}
        groups = []
        a = 0
        for j in range(len(parts)):
            if not decisions.get(j, False):
                groups.append(tuple(range(a, j+1)))
                a = j + 1
        prog = decode(groups, [statement(g, parts) for g in groups])
        facts, rules = program(prog)
        visible = {(who, ATTR[i]) for who, known in facts.items() for i in scalar(known, rules)}
        flags.update(visible ^ pred_now)
        varied.add(frozenset(visible))
    assert frozenset(pred_now) in varied
    return flags, len(varied)


def flag_stats(stats, questions, flags, ref, pred):
    stats.update(documents=1, n=len(questions), flagged_docs=int(bool(set(questions) & flags)))
    for key in questions:
        marked, wrong = key in flags, (key in ref) != (key in pred)
        stats.update(flagged=int(marked), errors=int(wrong), caught=int(marked and wrong),
                     unflagged_errors=int(wrong and not marked), correct_flagged=int(marked and not wrong),
                     lost_caught=int(wrong and marked and key in ref),
                     spurious_caught=int(wrong and marked and key not in ref))


def source_checks(parts, ref, graph, stats, field_stats):
    ref_proj = projections(ref)
    pred = decode(graph.groups, graph.units)
    observed = projections(pred)
    compare_fields(ref_proj, observed, field_stats)
    names = {sp: {k for i in sp for k in parts[i].names} for sp, *_ in ref}
    attrs = {sp: {k for i in sp for k in parts[i].properties} for sp, *_ in ref}
    for sp, h in ref_proj['source_props']:
        stats['raw_props'] += 1
        stats['raw_props_found'] += int(h in attrs[sp])
    for sp, who in ref_proj['fact_subject']:
        stats['raw_names'] += 1
        stats['raw_names_found'] += int(who in names[sp])
    for sp, body, h in ref_proj['rule_directed']:
        stats['rules'] += 1
        stats['arity_' + str(len(body))] += 1
        stats['raw_rule_attr_set'] += int(body | {h} == attrs[sp])
        if (sp, body | {h}) in observed['rule_attrs']:
            stats['same_rule_bag'] += 1
            stats['same_bag_direction_wrong'] += int((sp, body, h) not in observed['rule_directed'])
    stats['facts'] += len(ref_proj['fact_binding'])
    return pred


def per_split(sp, model):
    frozen = load('natrewrite_' + sp + '.json')
    prior = load('natbudget_audit_' + sp + '.json')
    ambiguity = load('ambiguity_results.json')[sp]
    source = CACHE / ('OWA-NatLang-meta-' + sp + '.jsonl')
    assert sha(source) == frozen['source']['sha256'] == prior['source']['sha256'] == ambiguity['source']['sha256']
    seed = prior['seed']
    assert seed == 'natbudget-20261218-v1'
    tables = score_tables(model)
    rng = Random(719993)
    counts, raw_words, future, probes = Counter(), Counter(), Counter(), Counter()
    fields, errors, variants = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    warnings = defaultdict(Counter)
    cases, examples = [], {}
    prior_check = Counter()
    depths = defaultdict(Counter)
    with source.open('rb') as f:
        for line in f:
            row = json.loads(line)
            text = row['theory']
            parts = split(text)
            graph = Graph(parts, model)
            questions = list(row['questions'].items())
            # 推断只看文章和问题字符串，先算后对齐。
            items = [query(q['question']) for _, q in questions]
            assert all(items)
            original = [graph.prove(item) for item in items]
            parts_pending = Pending(parts, tables)
            boundaries = parts_pending.resolve()
            pending_tight = Pending(parts, tables, 'tight')
            assert pending_tight.resolve() == boundaries
            prediction = decode(graph.groups, graph.units)
            predicted_facts, predicted_rules = program(prediction)
            hypothesis = {(s, ATTR[i]) for s, vals in predicted_facts.items() for i in scalar(vals, predicted_rules)}
            flags = {}
            for name, pending in [('coarse', parts_pending), ('tight', pending_tight)]:
                flags[name], worlds = ambiguity_flags(parts, pending, hypothesis)
                counts[name + '_worlds'] += 1 << len(pending.hidden)
                counts[name + '_distinct_closures'] += worlds
            assert flags['tight'] <= flags['coarse']
            assert {i for i, v in boundaries.items() if v} == {k for g in graph.groups for k in g[:-1]}
            ref, bindings, units, old_ref = official(row, parts)
            pred = source_checks(parts, ref, graph, raw_words, fields)
            people = sorted({s for _, s, _, _ in ref if s} | {t[0] for t in items})
            assert set(graph.facts) <= set(people)
            counts.update(docs=1, people=len(people), queries=len(items), segments=len(parts),
                          boundaries=len(boundaries), coarse=len(parts_pending.hidden),
                          skipped_groups=sum(tag == 'skip' for tag, _, _ in graph.units))
            actual = {i: bindings[i] == bindings[i+1] for i in boundaries}
            missed = [i for i in boundaries if actual[i] != boundaries[i]]
            counts['boundary_errors'] += len(missed)
            counts['boundary_error_docs'] += int(bool(missed))
            counts['coarse_excludes'] += int(any(actual[i] != v for i, v in parts_pending.init.items()))
            facts, rules = program(ref)
            ref_all = whole(facts, rules, people)
            pred_all = whole(*program(pred), people)
            local_test((facts, rules), program(pred), people, ref_all, pred_all, probes)
            ref_now, pred_now = present(ref_all), present(pred_all)
            assert hypothesis == pred_now
            fixed_groups = [tuple(sorted(ss)) for ss in units.values()]
            fixed = decode(fixed_groups, [statement(g, parts) for g in fixed_groups])
            fixed_now = present(whole(*program(fixed), people))
            counts['fixed_graph_discrepancy_docs'] += int(set(fixed) != set(ref))
            # 方向负对照固定分组，只将无主语规则的首个属性当作结论。
            reverse = decode(graph.groups, [statement(g, parts, True) for g in graph.groups])
            reverse_now = present(whole(*program(reverse), people))
            targets = [t[:2] for t in items]
            distinct = set(targets)
            all_pairs = {(s, a) for s in people for a in ATTR}
            assert distinct <= all_pairs
            for mode, flagged in flags.items():
                for key, pairs in [('signed', targets), ('distinct', distinct), ('complete', all_pairs)]:
                    flag_stats(warnings[mode + '_' + key], pairs, flagged, ref_now, pred_now)
                if mode == 'coarse':
                    assert fixed_now ^ pred_now <= flagged
            counts.update(distinct=len(distinct), all_pairs=len(all_pairs))
            actual_exposure(ref_all, pred_all, distinct, future)
            outcomes(errors['signed_all'], targets, ref_now, pred_now)
            outcomes(errors['reverse_all'], targets, ref_now, reverse_now)
            outcomes(errors['fixed_groups_all'], targets, ref_now, fixed_now)
            outcomes(errors['distinct_all'], sorted(distinct), ref_now, pred_now)
            outcomes(errors['all_pairs'], sorted(all_pairs), ref_now, pred_now)
            outcomes(errors['unasked'], sorted(all_pairs - distinct), ref_now, pred_now)
            outcomes(errors['fixed_groups_pairs'], sorted(all_pairs), ref_now, fixed_now)
            order = {}
            for name, generator in [('ambiguity', rng), ('natbudget', Random(seed + row['id']))]:
                permutation = list(range(len(targets)))
                generator.shuffle(permutation)
                first = {}
                for j in permutation:
                    first.setdefault(targets[j], j)
                assert len(first) >= 12 and set(first) == distinct
                order[name] = list(first)
                for n in K:
                    subset = order[name][:n]
                    if name == 'natbudget':
                        flag_stats(warnings['coarse_k' + str(n)], subset, flags['coarse'], ref_now, pred_now)
                    outcomes(errors[name + '_k' + str(n)], subset, ref_now, pred_now)
                    outcomes(errors[name + '_next' + str(n)], order[name][n:], ref_now, pred_now)
                    if not (set(subset) & (ref_now ^ pred_now)):
                        outcomes(errors[name + '_after_clean' + str(n)], order[name][n:], ref_now, pred_now)
                if name == 'natbudget':
                    qids = set(list(first.values())[:12])
                else:
                    for n in (1,4,8,len(first)):
                        ys = order[name][:n]
                        assert adapt(parts_pending, ys, 'answer') == tuple(pair in pred_now for pair in ys)
            broken, unsupported = [], []
            for j, ((qid, q), item, proof) in enumerate(zip(questions, items, original, strict=True)):
                who, a, sign = item
                assert OFF.findall(q['representation']) == [(who.title(), a, sign)]
                target = targets[j]
                assert (sign == '+' if target in ref_now else 'Unknown') == q['answer']
                assert bool(proof) == (target in pred_now)
                confirmed = False
                if proof:
                    used = frozenset(proof[1])
                    confirmed = any(ss <= used for ss in references(q, old_ref))
                    counts['no_complete_support'] += int(not confirmed)
                    counts['right_without_support'] += int(not confirmed and target in ref_now)
                    if not confirmed:
                        unsupported.append(qid)
                if j in qids:
                    prior_check.update(proved=int(target in ref_now), unknown=int(target not in ref_now),
                                       wrong_on_unknown=int(target not in ref_now and bool(proof)),
                                       answered=int(bool(proof)), confirmed=int(confirmed and target in ref_now))
                if target in ref_now:
                    depths[str(q['QDep'])].update(n=1, lost=int(not proof))
                if target in ref_now ^ pred_now:
                    broken.append(dict(qid=qid, subject=who, attribute=a, sign=sign, official=q['answer'],
                                       predicted=(sign == '+' if proof else 'Unknown'), depth=q['QDep']))
            if set(pred) != set(ref) or broken or missed:
                def render(rows):
                    return sorted([[list(i), s or '*', sorted(body), h] for i, s, body, h in rows])
                cases.append(dict(id=row['id'], wrong_boundaries=missed, lost=render(set(ref)-set(pred)),
                                  extra=render(set(pred)-set(ref)), broken=broken, unsupported=unsupported,
                                  unasked_lost=sorted(ref_now - pred_now - distinct),
                                  unasked_spurious=sorted(pred_now - ref_now - distinct),
                                  minimal_changes_order={k: [j+1 for j,pair in enumerate(v) if pair in ref_now ^ pred_now]
                                                         for k, v in order.items()}))
            probe_edits(row['id'], facts, rules, people, ref_all, distinct, order, variants, examples)
            if counts['docs'] % 50 == 0:
                assert psutil.virtual_memory().available >= 180*2**20 and P.memory_info().rss < 90 * 2**20
    for label, k in [('graph', 'signed_all'), ('reverse', 'reverse_all')]:
        f = frozen['full_answers'][label]
        e = errors[k]
        assert e['n'] == f['queries'] and e['proved'] - e['lost'] == f['proved_correct']
        assert e['spurious'] == f['spurious_on_unknown']
    for label, k in [('facts', 'fact_binding'), ('rules', 'rule_directed')]:
        for key, col in [('predicted','predicted'), ('reference','reference'), ('matched','correct')]:
            assert fields[k][key] == frozen['parsing'][label + '_' + col]
    a = ambiguity['totals']
    for key, k in [('docs','docs'), ('queries','q'), ('distinct','distinct'), ('coarse','coarse'), ('coarse_worlds','worlds'),
                   ('boundaries','boundaries'), ('boundary_errors','boundary_missed'), ('coarse_excludes','coarse_excludes_gold')]:
        assert counts[key] == a[k], (key, counts[key], a[k])
    for k, v in prior_check.items():
        assert prior['cells']['middle']['distinct12']['full'][k] == v, (k, v)
    for c in variants.values():
        assert c['variants'] == c['equivalent'] + c['asked'] + c['unasked'] + c['requires_new_facts']
        assert c['future_detectable'] == c['variants'] - c['equivalent']
        assert c['current_detectable'] == c['asked'] + c['unasked']
        assert c['asked_detectable'] == c['asked']
    return dict(source=frozen['source'], counts=counts, lexical=raw_words, fields=fields,
                errors=errors, depths=depths, finite_extensions=future, local_checks=probes, warnings=warnings,
                edits=variants, cases=cases,
                examples=examples, natbudget_full=prior_check)


def main():
    if not __debug__:
        raise RuntimeError('请打开断言')
    data = dict(files=check_files(), domain='已见 OWA/NatLang，保留源范围，枚举正一元属性和单处改写。')
    model = load('natrewrite_model.json')['model']
    assert len(model) == 336
    for name in ('dev', 'test'):
        data[name] = per_split(name, model)
        print(name, data[name]['counts'], flush=True)
    result = json.dumps(data, ensure_ascii=False, indent=1, sort_keys=True, allow_nan=False) + '\n'
    if sys.argv[1:] == ['--write']:
        OUT.write_text(result, encoding='utf8')
    elif not sys.argv[1:]:
        assert OUT.read_text(encoding='utf8') == result
    else:
        raise ValueError('默认核验，--write 只写 natrelation_results.json')
    mem = P.memory_info()
    peak = getattr(mem, 'peak_wset', mem.rss)
    assert peak < 90*2**20
    print('通过', '工作集峰值 MiB', round(peak/2**20, 2), '逻辑处理器', P.cpu_affinity())


if __name__ == '__main__':
    main()
