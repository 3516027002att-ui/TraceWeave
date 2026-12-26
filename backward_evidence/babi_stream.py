"""CPU-only evidence retrieval on the public bAbI 1k English splits.

python -B babi_stream.py --train-only   # freeze before inspecting test examples
python -B babi_stream.py                # run unchanged script on both splits

No remote code or tar extraction. Only the new statement is parsed by the online
index. Reporting also simulates baselines and a fresh receiver for each selected
packet. No task number, labels, support IDs or future bytes enter either component.
Rules were designed after examining train templates and train support annotations.
"""
import argparse
import collections
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path
import platform
import re
import sys
import tarfile
import tempfile
import time
import urllib.request

BASE = Path(__file__).resolve().parent
CACHE = Path(tempfile.gettempdir()) / 'openo1-audit-babi-181205-aec52'
SOURCES = {
    'parlai': ('https://dl.fbaipublicfiles.com/parlai/babi/babi.tar.gz',
               'f7f0bee187efca0d81c3daac1b162cda4eb7f9505dee5ad6846eabbed3dbf92e'),
    'keras': ('https://s3.amazonaws.com/text-datasets/babi_tasks_1-20_v1-2.tar.gz',
              '84f5296ab9a1ad0dc9464e08c491d65cd08830fca3acae9ab86f75e0fb81573c')
}
TASKS = (1, 2, 3, 5, 9, 11, 12, 13)
KS = (1, 2, 3, 4)
PLAN = {
    'split': 'tasks_1-20_v1-2/en, train for rule design, official test for evaluation',
    'tasks': TASKS, 'budgets': KS,
    'selector': 'Parse once per new statement. Index actor position, per-object movement transitions, last release, antecedents and transfers. Select references at query time.',
    'trace': 'Use final acquisition/release and relevant moves for location queries. Before-query uses most recent matching transition in current or last holding episode.',
    'trace_plus': 'For before-queries add the acquisition witnessing the holding episode.',
    'ablations': 'unfrozen uses the last actor movement at question time, ignoring object release and holding episode. Other query forms unchanged.',
    'baselines': 'All earlier statements, last k statements, top k by number of distinct overlapping English words after stopword removal (most recent breaks ties). No gold-dependent k.',
    'receiver': 'Fresh chronological subset only, no story IDs or other metadata. Before-queries link to the latest explicit actor-object action, bound by drop if released. A separate stricter replay requires explicit acquisition before both moves, with no intervening release. Other queries identical.',
    'units': 'Case-insensitive exact answer with abstentions counted wrong. Gold set inclusion, exact match and mean per-question support recall. Length excludes query, IDs and punctuation. Not bit costs or a compression ratio.',
    'ablate': 'For each trace or trace_plus, re-run the receiver once per individual sentence deletion. Report the fraction of all questions answered correctly with each deletion causing failure, receiver-specific, not global minimality.',
    'scope': 'Synthetic finite templates. Rules use training vocabulary and generator conventions. Support IDs are a reference set, not a proof of minimality or sufficiency. No human annotation, model or GPU.',
}
def digest(data):
    return hashlib.sha256(data).hexdigest()

def get_archive(key):
    url, expected = SOURCES[key]
    CACHE.mkdir(parents=True, exist_ok=True)
    fn = CACHE / (key + '_babi.tar.gz')
    if not fn.exists():
        tmp = fn.with_suffix('.part')
        with urllib.request.urlopen(url, timeout=45) as src, tmp.open('wb') as dst:
            while b := src.read(65536):
                dst.write(b)
                if dst.tell() > 30_000_000:
                    raise ValueError('oversized archive')
        tmp.replace(fn)
    with fn.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != expected:
            raise ValueError(f'checksum failed for {key}')
    return fn

def read_split(archive, split):
    data = {}
    with tarfile.open(archive, 'r:gz') as tf:
        for m in tf:
            a = re.fullmatch(r'tasks_1-20_v1-2/en/qa(\d+)_[-\w]+_' + split + '.txt', m.name)
            if a and (task := int(a[1])) in TASKS:
                assert m.isfile() and m.size < 3_000_000 and task not in data
                data[task] = (m.name, tf.extractfile(m).read())
    assert set(data) == set(TASKS)
    return data

STOP = set('the to there where before is was who gave received did give what in and'.split())
def words(s):
    return re.findall('[a-z]+', s.lower())

@dataclass(frozen=True, slots=True)
class Event:
    op: str
    actors: tuple
    value: str
    target: str = ''

def parse_statement(s):
    t = words(s)
    if t[-1] == 'there':
        t.pop()
    if t[0] in ('afterwards', 'after', 'following', 'then'):
        t = t[(2 if t[1] == 'that' else 1):]
    if t[0] in ('he', 'she', 'they'):
        actors, t = (), t[1:]
    elif t[1] == 'and':
        actors, t = (t[0], t[2]), t[3:]
    else:
        actors, t = (t[0],), t[1:]
    v = t[0]
    if v in ('moved', 'went', 'travelled', 'journeyed', 'is'):
        op = 'neg' if 'not' in t or 'no' in t else 'at'
        return Event(op, actors, t[-1])
    if v in ('got', 'took', 'picked', 'grabbed'):
        return Event('take', actors, t[-1])
    if v in ('put', 'dropped', 'left', 'discarded'):
        return Event('drop', actors, t[-1])
    if v in ('handed', 'gave', 'passed'):
        return Event('give', actors, t[2], t[-1])
    raise ValueError(s)

def parse_question(s):
    w = words(s)
    if w[0] == 'is':
        return ('yn', w[1], w[-1])
    if w[:2] == ['where', 'is']:
        return ('object' if w[2] == 'the' else 'person', w[-1])
    if w[:2] == ['where', 'was']:
        return ('before', w[3], w[-1])
    if w[0] == 'what':
        return ('gift', w[2], w[-1])
    if w[:2] == ['who', 'received']:
        return ('recipient', w[-1])
    if w[:2] == ['who', 'did']:
        return ('recipient_of', w[2], w[-2])
    if w[:2] == ['who', 'gave']:
        return ('giver_to', w[3], w[-1]) if 'to' in w else ('giver', w[-1])
    raise ValueError(s)

class Index:
    """Online store. No question at update time. Stored values are scalars and pointers."""
    def __init__(self):
        self.last = ((), ())
        self.at, self.arrival = {}, {}
        self.carry = collections.defaultdict(set)
        self.owner, self.start, self.last_action = {}, {}, {}
        self.object_at, self.transitions, self.gifts = {}, {}, {}
        self.writes = 0

    def acquire(self, i, a, obj):
        self.carry[a].add(obj)
        self.owner[obj] = a
        self.start[obj] = self.last_action[obj] = i
        self.object_at[obj] = self.at.get(a)
        self.transitions[obj] = {}

    def put(self, i, e):
        self.writes += 1
        actors, refs = (e.actors, (i,)) if e.actors else (self.last[0], self.last[1] + (i,))
        self.last = actors, refs
        if e.op in ('at', 'neg'):
            for a in actors:
                prev = self.at.get(a)
                self.at[a] = (e.value, refs)
                if prev:
                    self.arrival[a, e.value] = prev[1] + refs
                for obj in self.carry[a]:
                    self.writes += 1
                    b = self.object_at[obj]
                    if b:
                        self.transitions[obj][e.value] = b[1] + refs
                    self.object_at[obj] = self.at[a]
        else:
            a, obj = actors[0], e.value
            if e.op == 'take':
                self.acquire(i, a, obj)
            else:
                self.carry[a].discard(obj)
                self.last_action[obj] = i
                if e.op == 'give':
                    dest = e.target
                    for key in [('gift', a, dest), ('recipient', obj), ('recipient_of', a, obj),
                                ('giver_to', obj, dest), ('giver', obj)]:
                        self.gifts[key] = i
                    self.acquire(i, dest, obj)

    def trace(self, q, mode):
        op, key = q[:2]
        if op in ('person', 'yn'):
            return self.at[key][1] if key in self.at else ()
        if op not in ('object', 'before'):
            return (self.gifts[q],) if q in self.gifts else ()
        if key not in self.last_action:
            return ()
        a, last = self.owner[key], self.last_action[key]
        if op == 'before':
            selected = (self.arrival.get((a, q[2]), ()) if mode == 'unfrozen'
                        else self.transitions[key].get(q[2], ()))
        else:
            ref = self.at.get(a) if mode == 'unfrozen' else self.object_at[key]
            selected = ref[1] if ref else ()
        ids = {last, *selected}
        if mode == 'trace_plus' and op == 'before':
            ids.add(self.start[key])
        return tuple(sorted(ids))

def replay(packet, question):
    """Independent retrospective scan of just the selected lines. Same grammar, no index."""
    q = parse_question(question)
    op, key = q[:2]
    actors, history = (), []
    for statement in packet:
        e = parse_statement(statement)
        actors = e.actors or actors
        history.append((e, actors))
    answer = None
    if op in ('person', 'yn'):
        for e, group in reversed(history):
            if key not in group or e.op not in ('at', 'neg'):
                continue
            if op == 'person':
                answer = e.value if e.op == 'at' else None
            elif e.op == 'at':
                answer = 'yes' if q[2] == e.value else 'no'
            elif q[2] == e.value:
                answer = 'no'
            break
    elif op in ('object', 'before'):
        actions = [(i, group[0], e.op) for i, (e, group) in enumerate(history)
                   if e.op in ('take', 'drop') and e.value == key]
        if not actions:
            return None, None
        last, actor, kind = actions[-1]
        limit = last if kind == 'drop' else len(history)
        moves = [(i, e.value) for i, (e, group) in enumerate(history)
                 if e.op == 'at' and actor in group and i < limit]
        if op == 'object':
            answer = moves[-1][1] if moves else None
        else:
            for (i, value), (_, dest) in reversed(list(zip(moves, moves[1:]))):
                if dest == q[2]:
                    before = [(a, k) for t, a, k in actions if t < i]
                    explicit = bool(before and before[-1] == (actor, 'take')
                                    and all(t < i or t >= limit for t, a, k in actions))
                    return value, value if explicit else None
    else:
        for e, group in reversed(history):
            if e.op != 'give':
                continue
            a, obj, dest = group[0], e.value, e.target
            if op == 'gift' and (a, dest) == q[1:]:
                answer = obj
            if op == 'recipient' and obj == key or op == 'recipient_of' and (a, obj) == q[1:]:
                answer = dest
            if op == 'giver' and obj == key or op == 'giver_to' and (obj, dest) == q[1:]:
                answer = a
            if answer:
                break
    return answer, answer

def select(index, history, tokens, question):
    q = parse_question(question)
    out = {mode:index.trace(q, mode) for mode in ('trace', 'trace_plus', 'unfrozen')}
    all_ids = tuple(history)
    out['all'] = all_ids
    terms = set(words(question)) - STOP
    rank = sorted(all_ids, key=lambda i:(len(tokens[i] & terms), i), reverse=True)
    for k in KS:
        out[f'last_{k}'] = all_ids[-k:]
        out[f'words_{k}'] = tuple(sorted(rank[:k]))
    return out

def evaluate(data, known, is_test):
    agg = collections.defaultdict(collections.Counter)
    examples, seen, shapes = {}, set(), set()
    totals = collections.Counter()
    previous_writes = 0
    for line in io.StringIO(data.decode('utf-8')):
        number, value = line.strip().split(' ', 1)
        i = int(number)
        if i == 1:
            index, history, tokens, lengths = Index(), {}, {}, {}
            totals['stories'] += 1
            previous_writes = 0
        if '\t' not in value:
            e = parse_statement(value)
            index.put(i, e)
            totals['online_events_plus_carried_item_updates'] += index.writes - previous_writes
            previous_writes = index.writes
            history[i] = value
            tokens[i] = set(words(value))
            lengths[i] = len(words(value))
            totals['statements'] += 1
            totals['statement_words'] += lengths[i]
            totals['max_episode_lines'] = max(totals['max_episode_lines'], len(history))
        else:
            question, target, refs = value.split('\t')
            question = question.strip()
            proposals = select(index, history, tokens, question)
            # Labels used only after selection. One isolated receiver per unique packet.
            predictions = {}
            for picked in proposals.values():
                assert tuple(sorted(set(picked))) == picked and set(picked) <= history.keys()
                if picked not in predictions:
                    predictions[picked] = replay(tuple(history[p] for p in picked), question)
            gold = set(map(int, refs.split()))
            target = target.lower()
            assert gold <= history.keys()
            totals['questions'] += 1
            totals['gold_facts'] += len(gold)
            for method, picked in proposals.items():
                simple, strict = predictions[picked]
                met = agg[method]
                pset = set(picked)
                met['answer'] += simple == target
                met['explicit_answer'] += strict == target
                met['abstain'] += simple is None
                met['explicit_abstain'] += strict is None
                met['complete_support'] += gold <= pset
                met['exact_support'] += gold == pset
                met['recall'] += len(gold & pset) / len(gold)
                met['joint'] += gold <= pset and simple == target
                met['sentences'] += len(picked)
                met['words'] += sum(lengths[p] for p in picked)
                met['right_without_full_support'] += simple == target and not gold <= pset
                met['explicit_failed_with_full_support'] += strict != target and gold <= pset
                if method in ('trace','trace_plus'):
                    cuts = []
                    for lost in picked:
                        sub = tuple(k for k in picked if k != lost)
                        if sub not in predictions:
                            predictions[sub] = replay(tuple(history[k] for k in sub), question)
                        cuts.append(predictions[sub])
                    met['correct_each_deletion_breaks'] += simple == target and all(x[0] != target for x in cuts)
                    met['explicit_correct_each_deletion_breaks'] += strict == target and all(x[1] != target for x in cuts)
                fail = 'answer' if simple != target else 'support' if not gold <= pset else 'explicit' if strict != target else ''
                if is_test and fail and method in ('trace','trace_plus','unfrozen','last_3','words_3','all') and method not in examples:
                    examples[method] = {'failure':fail, 'story':totals['stories'], 'query_id':i,
                        'question':question, 'gold_answer':target, 'prediction':simple, 'explicit':strict,
                        'selected':picked, 'gold_support':sorted(gold),
                        'excerpt':{str(k):history[k] for k in sorted(pset | gold | set(proposals['trace_plus']))}}
            value = question
        shape = re.sub(r'\b(mary|sandra|john|daniel|jeff|fred|bill|football|apple|milk|bathroom|bedroom|garden|office|kitchen|hallway)\b', '_', value.lower())
        shapes.add(shape)
        seen.add(value)
        if is_test:
            totals['unseen_text_lines'] += value not in known[0]
            totals['unseen_template_lines'] += shape not in known[1]
    n = totals['questions']
    assert n == 1000 and totals['stories'] == 200
    stats = {}
    for method, counts in agg.items():
        stats[method] = {k:round(v/n, 7) for k, v in counts.items()}
    totals['distinct_templates'] = len(shapes)
    totals['distinct_text_lines'] = len(seen)
    return dict(counts=dict(totals), methods=stats, failures=examples), (seen, shapes)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-only', action='store_true')
    args = parser.parse_args()
    start = time.perf_counter()
    import psutil
    proc = psutil.Process()
    archives = {k:get_archive(k) for k in SOURCES}
    frozen = {'plan':PLAN, 'code_sha256':digest(Path(__file__).read_bytes())}
    lock = CACHE / 'training_protocol.json'
    result = dict(**frozen, sources=SOURCES, checksums={}, protocol_check=False,
        official_checksum_source='https://github.com/facebookresearch/ParlAI/blob/main/parlai/tasks/babi/build.py',
        mirror_source='https://github.com/keras-team/keras/blob/2.3.1/examples/babi_memnn.py',
        hash_note='ParlAI checksum verified against official source. Keras hash computed locally. All selected member bytes compared to ParlAI.',
        note='Strict explicit possession check concerns before questions only. Predicted packets are sets of original statements in canonical chronological order. No labels, question IDs, support IDs, story positions, or index values sent to receiver.')
    known = {}
    for split in (['train'] if args.train_only else ['train','test']):
        if split == 'test':
            if not lock.exists() or json.loads(lock.read_text(encoding='utf8')) != json.loads(json.dumps(frozen)):
                raise RuntimeError('freeze code and plan by running --train-only first')
            result['protocol_check'] = True
        selected = read_split(archives['parlai'], split)
        assert selected == read_split(archives['keras'], split)
        result[split] = {}
        for task in TASKS:
            path, buf = selected[task]
            result['checksums'][path] = digest(buf)
            stats, vocab = evaluate(buf, known.get(task), split == 'test')
            if split == 'train':
                known[task] = vocab
            result[split][str(task)] = stats
            print(split, task, {m:tuple(r[k] for k in ['answer','explicit_answer','complete_support','sentences'])
                 for m,r in stats['methods'].items() if m in ('trace','trace_plus','unfrozen','all','words_3')}, flush=True)
        del selected
    if args.train_only:
        lock.write_text(json.dumps(frozen, indent=2), encoding='utf8')
    output = CACHE/'train.json' if args.train_only else BASE/'babi_stream_results.json'
    output.write_text(json.dumps(result, indent=1, ensure_ascii=False)+'\n', encoding='utf8')
    memory = proc.memory_info()
    metrics = {'python':platform.python_version(), 'psutil':psutil.__version__, 'elapsed_s':time.perf_counter()-start,
        'cpu_s':time.process_time(), 'gpu':False, 'child_processes':len(proc.children()),
        'rss_mib':memory.rss/1048576, 'peak_working_set_mib':getattr(memory, 'peak_wset', 0)/1048576,
        'train_only':args.train_only, 'code_sha256':frozen['code_sha256'],
        'source_archive_sha256':SOURCES['parlai'][1], 'output_sha256':digest(output.read_bytes())}
    print(metrics)
    fn = CACHE/'train_resource.json' if args.train_only else BASE/'resource_babi.json'
    fn.write_text(json.dumps(metrics, indent=1)+'\n', encoding='utf8')

if __name__ == '__main__':
    main()
