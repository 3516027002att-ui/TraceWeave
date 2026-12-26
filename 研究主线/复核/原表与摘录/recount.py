"""封存后离线复算。--make 独占生成，--check 只读，--self-test 仅用手写例。

从清单重建答案和依据条件，从材料题面接回题号。原计分只用于最后比对。
题项及配对的下标从 0 起，两包顺序一律为原表、摘录。
"""
from collections import Counter, defaultdict
from datetime import datetime
from hashlib import sha256
from pathlib import Path
import json
import re
import sys

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / '独立复算.json'
PHASES = ('free', 'located')
MODES = ('full', 'short')
METRICS = ('reported', 'decided', 'wrong_table', 'valid', 'locations', 'fields',
           'original', 'visible', 'supported', 'recovered', 'overclaim', 'abstained')
SEALS = ('阅读前.json', 'free收件.json', 'located收件.json', '开答前.json')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def local(name):
    path = ROOT / name
    require(path.is_relative_to(ROOT) and path.relative_to(ROOT).as_posix() == name
            and '..' not in path.parts and ':' not in name
            and path.resolve(strict=True) == path and path.is_file(), f'文件路径异常 {name}')
    return path


def distinct(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), '清单含重复键')
    return obj


def checked(name, hashes):
    expected = hashes[name]
    raw = local(name).read_bytes()
    require(sha256(raw).hexdigest() == expected, f'摘要不同 {name}')
    return raw


def verify():
    """先核四张清单、原计分存在及所有非提交文件，再逐份核提交摘要。"""
    local('原计分.json')
    manifests, digests = {}, {}
    for name in SEALS:
        raw = local(name).read_bytes()
        files = json.loads(raw, object_pairs_hook=distinct)['files']
        require(files and all(re.fullmatch('[0-9a-f]{64}', h) for h in files.values()), name)
        manifests[name] = files
        digests[name] = sha256(raw).hexdigest()
    pre, free, located, before = (manifests[n] for n in SEALS)
    require(set(before) == {*SEALS[:3], 'free批次.json', 'located批次.json'}
            and all(before[n] == digests[n] for n in SEALS[:3]), '开答前清单与上游封存不符')
    require({'核验键.json', '自由提议.txt', '定位题.txt', 'grade.py'} <= pre.keys()
            and not any(n.casefold().startswith('提交') for n in pre), '阅读前清单异常')
    hashes = {}
    for files in manifests.values():
        for name, h in files.items():
            require(hashes.setdefault(name, h) == h, f'清单间摘要冲突 {name}')
    for name in pre.keys() | before.keys():
        checked(name, hashes)
    keys = json.loads(checked('核验键.json', pre), object_pairs_hook=distinct)
    require(len(keys) == 8 and all(re.fullmatch('[a-d][0-9]{2}', c) for c in keys), '篇目异常')
    items = {f'{c}_{m}' for c in keys for m in MODES}
    batches = {}
    for phase, files in zip(PHASES, (free, located)):
        batch = phase + '批次.json'
        records = json.loads(checked(batch, before), object_pairs_hook=distinct)
        require(set(records) == items, f'{phase} 收件缺项或多项')
        expected = {'阅读前.json', batch, phase + '运行.jsonl'}
        for item, record in records.items():
            attempts = record['attempts']
            require(attempts in ([item + '_1'], [item + '_1', item + '_2']), item)
            for attempt in attempts:
                base = f'提交/{phase}/{attempt}/'
                expected.update((base + 'start.json', base + 'run.json'))
            if record['result'] is not None:
                name = base + 'result.json'
                require(record['result'] == name and record['digest'] == files[name], name)
                expected.add(name)
        require(set(files) == expected, f'{phase} 封存范围与批次不符')
        checked(phase + '运行.jsonl', files)
        batches[phase] = records
    for name in hashes:
        if name.startswith('提交/'):
            checked(name, hashes)
    return keys, batches, digests, pre, hashes


def conditions(text):
    return [[[s.partition('=')[0], s.partition('=')[2].replace('~', ' ')]
             for s in group.split('/')] for group in text.split()]


def questions(code, tsv, tasks):
    """七列原清单不带题号，按原题面逐字对齐。"""
    lines = [s for s in tsv.splitlines() if s.strip() and not s.startswith('#')]
    index = {}
    for line in lines:
        kind, refs, target, full, short, question, why = line.split('\t')
        require(question not in index and len(refs) == 2, f'{code} 题面或答案重复异常')
        proof = dict(full=conditions(full), short=conditions(full if short == '*' else short))
        q = dict(code=code, kind=kind, question=question, why=why,
                 proof=proof, ref=dict(zip(MODES, refs)))
        if kind == 'H':
            q['p'], q['t'], q['focus'] = target.split()
        index[question] = q
    result = []
    for task in tasks:
        q = index.pop(task['question'])
        require(task['kind'] == q['kind'], f'{code} 任务类型不同')
        result.append(dict(q, id=task['id']))
    require(not index and len({q['id'] for q in result}) == len(result), f'{code} 题号异常')
    return result


def article(text):
    rows = [line.split('\t', 1) for line in text.splitlines()[1:]]
    doc = dict(rows)
    require(len(doc) == len(rows), '材料位置重复')
    return doc


def nonblank(x):
    return isinstance(x, str) and bool(x.strip())


def number(s):
    s = s.strip().lstrip('$£€¥').replace('−', '-')
    s = re.sub(r'%$|\s+percent$', '', s, flags=re.I)
    return re.sub(r'(?<=\d),(?=\d{3}(?!\d))', '', s)


def parse(raw, phase, qs):
    if raw is None:
        return [], dict(issue='no_file')
    try:
        rows = json.loads(raw)
    except (ValueError, RecursionError) as exc:
        return [], dict(issue='parse_error', error=type(exc).__name__)
    if not isinstance(rows, list):
        return [], dict(issue='not_list')
    ids = {q['id'] for q in qs}
    extras = [i for i, r in enumerate(rows) if not isinstance(r, dict)
              or (phase == 'located' and str(r.get('id', '')) not in ids)]
    return rows, dict(issue=None, extras=extras, count=len(rows),
                      over_limit=phase == 'free' and len(rows) > 48)


def audit(q, mode, doc, item, free):
    errors, spans = [], defaultdict(list)
    choice = item.get('prior' if free else 'answer')
    if choice not in ('Y', 'N', 'U'):
        choice = 'bad_label'
    if free:
        p, f, text = q['p'], item.get('focus'), item.get('quote')
        if not nonblank(f) or len(f) > 64 or f not in doc[p]:
            errors.append('focus')
        if nonblank(text) and len(text) <= 220 and text in doc[p] and nonblank(f) and f in text:
            spans[p].append(text)
        else:
            errors.append('quote')
    if not all(nonblank(item.get(k)) for k in (('work', 'delta') if free else ('reason',))):
        errors.append('description')
    limit, width = (6, 180) if free else (8, 220)
    ev = item.get('evidence')
    if not isinstance(ev, list) or len(ev) > limit:
        errors.append('evidence_format')
    for j, pair in enumerate(ev if isinstance(ev, list) else []):
        if not (isinstance(pair, list) and len(pair) == 2 and all(map(nonblank, pair))):
            errors.append(f'malformed_{j}')
        elif len(pair[1]) > width or pair[1] not in doc.get(pair[0], ''):
            errors.append(f'citation_{j}')
        else:
            spans[pair[0]].append(pair[1])
    missing, incomplete = [], []
    for i, group in enumerate(q['proof'][mode]):
        if not any(line in spans for line, _ in group):
            missing.append(i)
        if not any(word in quote for line, word in group for quote in spans.get(line, ())):
            incomplete.append(i)
    return dict(choice=choice, format=errors,
                bad_address=free and q['t'] != 'U' and item.get('t') != q['t'],
                miss_loc=missing, miss_field=incomplete)


def score(q, mode, doc, phase, items, issue):
    free = phase == 'free'
    hits, near = [], []
    for i, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        if free:
            if item.get('p') != q['p']:
                continue
            f = item.get('focus')
            if not nonblank(f) or number(f) != number(q['focus']):
                if nonblank(item.get('quote')) and q['focus'] in item['quote']:
                    near.append(i)
                continue
        elif item.get('id') != q['id']:
            continue
        hits.append([i, audit(q, mode, doc, item, free)])
    labels = {a['choice'] for _, a in hits}
    if not hits:
        answer = issue or 'omitted'
    elif not free and len(hits) > 1:
        answer = 'duplicate'
    else:
        answer = labels.pop() if len(labels) == 1 else 'conflict'
    reported = answer in ('Y', 'N', 'U')
    decided = answer in ('Y', 'N')
    trouble = {field for _, a in hits for field in a if a[field]}
    valid = reported and 'format' not in trouble
    locations = valid and trouble.isdisjoint(('bad_address', 'miss_loc'))
    fields = locations and 'miss_field' not in trouble
    orig, expected = q['ref']['full'], q['ref'][mode]
    original = decided and orig == answer
    visible = expected == answer
    kind = q['kind']
    error = 'none'
    if decided and orig not in ('U', answer):
        error = {'H': {'Y': 'over', 'N': 'erase'}, 'D': {'Y': 'erase', 'N': 'over'},
                 'R': {'Y': 'role', 'N': 'role'}}[kind][orig]
    tier = 'full_only' if q['ref']['short'] == 'U' else 'both'
    return dict(code=q['code'], id=q['id'], phase=phase, which=mode, kind=kind,
                tier='unknown' if orig == 'U' else tier, orig=orig, expected=expected,
                choice=answer, matches=hits, near=near, reported=reported, decided=decided,
                wrong_table='bad_address' in trouble, valid=valid, locations=locations, fields=fields,
                original=original, visible=visible, supported=fields and visible,
                recovered=fields and visible and original, overclaim=expected == 'U' and decided,
                abstained=expected != 'U' and answer == 'U', error=error)


def summarize(rows):
    return dict(total=len(rows), **{m: sum(r[m] for r in rows) for m in METRICS},
                unknown=sum(r['orig'] == 'U' for r in rows), can=sum(r['expected'] != 'U' for r in rows),
                choices=dict(Counter(r['choice'] for r in rows)),
                errors=dict(Counter(r['error'] for r in rows)))


def flags(r):
    return {**{k: r[k] for k in METRICS},
            **{k: r['error'] == k for k in ('over', 'erase', 'role')},
            'undecided': r['choice'] == 'U',
            'omitted': r['choice'] == 'omitted',
            'no_file': r['choice'] == 'no_file',
            'other_unreported': not r['reported'] and r['choice'] not in ('omitted', 'no_file')}


def pair_rows(rows):
    index, groups = defaultdict(dict), defaultdict(list)
    for r in rows:
        key = r['phase'], r['code'], r['id']
        require(r['which'] not in index[key], f'重复计分 {key}')
        index[key][r['which']] = r
        for tier in ('total', r['tier']):
            groups['_'.join((r['phase'], r['kind'], r['which'], tier))].append(r)
    pairs, changes, by_paper = [], [], defaultdict(list)
    for modes in index.values():
        a, b = modes['full'], modes['short']
        p = {k: a[k] for k in ('code', 'id', 'phase', 'kind', 'tier', 'orig')}
        p.update(choices=[a['choice'], b['choice']], raw=[a['original'], b['original']],
                 recovered=[a['recovered'], b['recovered']], error=[a['error'], b['error']])
        pairs.append(p)
        x, y = flags(a), flags(b)
        delta = {k: ('均无', '仅摘录', '仅原表', '均有')[2*x[k]+y[k]] for k in x}
        changes.append(dict(code=a['code'], id=a['id'], phase=a['phase'], kind=a['kind'],
                            tier=a['tier'], changes=delta))
        for tier in ('total', a['tier']):
            for scope in (a['code'], 'all'):
                by_paper[scope, a['phase'], a['kind'], tier].append(delta)
    counts = []
    for (code, phase, kind, tier), values in sorted(by_paper.items()):
        distributions = {m: dict(Counter(v[m] for v in values)) for m in values[0]}
        counts.append(dict(code=code, phase=phase, kind=kind, tier=tier, n=len(values),
                           changes=distributions))
    return pairs, {k: summarize(v) for k, v in groups.items()}, changes, counts


def missed(q, row, items, doc):
    """原近似项只要求同段引文含原字串。另查完整数字和原文逐字性，均不改分。"""
    p = q['p']
    same = [i for i, item in enumerate(items) if isinstance(item, dict) and item.get('p') == p]
    whole, literal = [], []
    for i in same:
        quote = items[i].get('quote')
        if not nonblank(quote):
            continue
        if quote in doc[p] and len(quote) <= 220:
            literal.append(i)
        nums = re.findall(r'(?<![\d.])[-−]?\d+(?:,\d{3})*(?:\.\d+)?(?!\d|\.\d)', quote)
        if number(q['focus']) in map(number, nums):
            whole.append(i)
    return dict(code=q['code'], id=q['id'], which=row['which'], p=p, focus=q['focus'],
                same_p=same, near=row['near'], whole_number=whole, literal_quotes=literal,
                quoted_number=sorted(set(literal) & set(whole)))


def trace(phase, code, mode, receipt, hashes):
    attempts = []
    for i, name in enumerate(receipt['attempts']):
        base = f'提交/{phase}/{name}/'
        rec = json.loads(checked(base + 'run.json', hashes), object_pairs_hook=distinct)
        final = i == len(receipt['attempts']) - 1
        output = {'result.json': receipt['digest']} if final and receipt['result'] else {}
        require(rec['outputs'] == output, f'收件与运行记录不符 {base}')
        if final:
            require(all(rec.get(k) == receipt.get(k) for k in ('exit', 'aborted')), base)
        if output:
            require(rec['input_unchanged'], f'交付时输入有变 {base}')
        inputs = {'article.txt': hashes[f'材料/{code}/{mode}.txt']}
        if phase == 'located':
            inputs['tasks.json'] = hashes[f'材料/{code}/tasks.json']
        spec = '定位题.txt' if phase == 'located' else '自由提议.txt'
        require(rec['inputs'] == inputs and rec['spec_sha256'] == hashes[spec], base)
        attempts.append(dict(phase=phase, code=code, which=mode, attempt=i+1, final=final,
                             received=bool(output), start=rec['start'], end=rec['end'],
                             duration=rec['duration'], exit=rec['exit'], aborted=rec.get('aborted'),
                             diagnostics=rec['diagnostics']))
    return attempts


def costs(runs):
    periods = sorted((datetime.fromisoformat(r['start']), datetime.fromisoformat(r['end'])) for r in runs)
    begin = end = periods[0][0]
    busy = 0
    for left, right in periods:
        require(left <= right, '运行结束早于开始')
        busy += max(0, (right - max(left, end)).total_seconds())
        end = max(end, right)
    return dict(tasks=sum(r['final'] for r in runs), attempts=len(runs),
                received=sum(r['received'] for r in runs),
                missing=sum(r['final'] and not r['received'] for r in runs),
                aborted=dict(Counter(r['aborted'] for r in runs if r['aborted'])),
                exits=dict(Counter(str(r['exit']) for r in runs)),
                start=begin.isoformat(), end=end.isoformat(),
                sum_duration_s=round(sum(r['duration'] for r in runs), 2),
                elapsed_s=round((end-begin).total_seconds(), 2), busy_s=round(busy, 2))


def diff(path, mine, theirs):
    """保留类型差异，避免把 1 当作 True。"""
    if type(mine) is type(theirs):
        if isinstance(mine, list):
            mine, theirs = dict(enumerate(mine)), dict(enumerate(theirs))
        if isinstance(mine, dict):
            for k in sorted(mine.keys() | theirs.keys()):
                sub = f'{path}/{k}'
                if k in mine and k in theirs:
                    yield from diff(sub, mine[k], theirs[k])
                elif k in mine:
                    yield dict(path=sub, missing='原件', recount=mine[k])
                else:
                    yield dict(path=sub, missing='复算', original=theirs[k])
            return
        if mine == theirs:
            return
    yield dict(path=path, recount=mine, original=theirs)


def keyed(grading):
    """以题号逐项比对，保留重复项。两包顺序和同一题内引文顺序有意义。"""
    result = dict(grading)
    for part in ('rows', 'pairs'):
        if not isinstance(grading.get(part), list):
            continue
        index = defaultdict(list)
        fields = ('phase', 'code', 'id') + (('which',) if part == 'rows' else ())
        for r in grading[part]:
            key = '/'.join(str(r.get(k)) for k in fields) if isinstance(r, dict) else '异常项'
            index[key].append(r)
        result[part] = dict(index)
    return result


def recount():
    keys, batches, digests, pre, hashes = verify()
    rebuilt, meta, rows, runs, misses, nonliteral = {}, {}, [], [], [], []
    for code in keys:
        tsv = checked(f'清单/{code}.tsv', pre).decode('utf-8-sig')
        tasks = json.loads(checked(f'材料/{code}/tasks.json', pre))
        qs = rebuilt[code] = questions(code, tsv, tasks)
        for mode in MODES:
            doc = article(checked(f'材料/{code}/{mode}.txt', pre).decode('utf-8-sig'))
            for phase in PHASES:
                receipt = batches[phase][code + '_' + mode]
                runs.extend(trace(phase, code, mode, receipt, hashes))
                raw = checked(receipt['result'], hashes) if receipt['result'] else None
                items, status = parse(raw, phase, qs)
                meta[f'{phase}_{code}_{mode}'] = status
                for q in qs:
                    if phase == 'free' and q['kind'] != 'H':
                        continue
                    r = score(q, mode, doc, phase, items, status['issue'])
                    rows.append(r)
                    if phase == 'free' and r['choice'] == 'omitted':
                        misses.append(missed(q, r, items, doc))
                    if phase == 'free':
                        for i, a in r['matches']:
                            if 'focus' in a['format']:
                                nonliteral.append(dict(code=code, id=q['id'], which=mode, index=i))
    pairs, agg, changes, counts = pair_rows(rows)
    require(len(rows) == 280 and len(pairs) == 140 and len(meta) == 32, '题项或配对数异常')
    recomputed = dict(rows=rows, pairs=pairs, meta=meta, agg=agg)
    reference = local('原计分.json').read_bytes()
    digests['原计分.json'] = sha256(reference).hexdigest()
    differences = list(diff('核验键', rebuilt, keys))
    differences.extend(diff('原计分', keyed(recomputed), keyed(json.loads(reference, object_pairs_hook=distinct))))
    charge = {}
    for phase in ('all', *PHASES):
        for mode in ('all', *MODES):
            charge[f'{phase}_{mode}'] = costs([r for r in runs if phase in ('all', r['phase'])
                                                and mode in ('all', r['which'])])
    return dict(digests=digests, differences=differences, **recomputed, changes=changes,
                by_paper=counts, free_missed=misses, free_bad_focus=nonliteral, runs=runs, cost=charge,
                notes=[
                    '每题两包按原表、摘录顺序。字段与原计分对应。先按任务、篇、题号、包配对，再查每个字段及汇总，差异列出路径。下标从零起。',
                    '变化按各字段成立与否计数，over 多记，erase 误删，role 归属错接，undecided 选择 U，other_unreported 为缺交和漏项以外的未报方向。all 表示各篇合计，total 表示各可判层合计。',
                    '自由漏配限成功解析的数组。same_p 是同段项目，near 是引文含原标志，whole_number 是引文出现同精度数字，literal_quotes 是同段逐字且长度合规的引文，quoted_number 是后两者交集。均不补分。',
                    'free_bad_focus 列出归一化匹配但焦点非原文或超长的项。原计分的方向照留，字段不过。',
                    '耗时以秒计。sum_duration_s 含全部尝试，elapsed_s 是首启至末次结束跨度，busy_s 为各运行区间并集。均不推算 token、金额或等待原因。'
                ])


def self_test():
    doc = {'P1': 'Price $1,002.00', 'P2': 'Price $1,002.00 declined'}
    q = questions('x', 'H\tYU\tP2 T1 $1,002.00\tP2=1,002.00 P1=Price/P1=cost\tP2=1,002.00\tQ\tW',
                  [dict(id='q1', kind='H', question='Q')])[0]
    a = dict(p='P2', focus='1,002.00', t='T1', quote=doc['P2'], work='价', delta='重',
             prior='Y', evidence=[['P1', 'Price']])

    def trial(*items, mode='full', phase='free'):
        return score(q, mode, doc, phase, items, None)

    full, short = trial(a, a), trial(a, mode='short')
    require(full['recovered'] and len(full['matches']) == 2, '相同焦点重复')
    require(short['original'] and short['overclaim'] and not short['recovered'], '不可判却断言')
    require(trial(a, dict(a, prior='U'))['choice'] == 'conflict', '断言与弃权混合')
    require(trial(a, dict(a, evidence=[]))['locations'] is False, '重复时全部证据须过关')
    require(trial(dict(a, evidence=[['P1', '1,002.00']]))['locations']
            and not trial(dict(a, evidence=[['P1', '1,002.00']]))['fields'], '有位置无字段')
    require(trial(dict(a, prior='N', t='T2'))['error'] == 'over', '旧报新')
    loose = dict(a, focus='Price')
    omitted = trial(loose)
    require(omitted['near'] == [0] and omitted['choice'] == 'omitted'
            and missed(q, omitted, [loose], doc)['whole_number'] == [0], '近似项')
    located = dict(id='q1', answer='Y', evidence=[['P2', '1,002.00'], ['P1', 'Price']], reason='有')
    require(trial(located, phase='located')['recovered']
            and trial(located, located, phase='located')['choice'] == 'duplicate', '定位题')
    for kind, orig, answer, expected in [('H', 'N', 'Y', 'erase'), ('D', 'Y', 'N', 'erase'),
                                         ('D', 'N', 'Y', 'over'), ('R', 'N', 'Y', 'role'),
                                         ('R', 'U', 'N', 'none')]:
        task = dict(q, kind=kind, ref=dict(full=orig, short='U'))
        r = score(task, 'full', doc, 'located', [dict(located, answer=answer)], None)
        require(r['error'] == expected and not r['recovered'], f'{kind} {orig}')
    for raw, label in ((None, 'no_file'), (b'[]', 'omitted'), (b'{}', 'not_list'), (b'[', 'parse_error')):
        items, state = parse(raw, 'free', [q])
        require(score(q, 'full', doc, 'free', items, state['issue'])['choice'] == label, label)
    pairs, _, _, totals = pair_rows([short, full])
    require(pairs[0]['recovered'] == [True, False] and
            all(x['changes']['recovered'] == {'仅原表': 1} for x in totals), '配对')
    require(len(list(diff('x', [True], [1]))) == 1, '区别布尔与数字')
    print('手写样例通过')


def main(args):
    if args == ['--self-test']:
        self_test()
        return 0
    if args not in (['--make'], ['--check']):
        raise SystemExit('用法 python -B recount.py --self-test | --make | --check')
    if args == ['--check']:
        local(OUTPUT.name)
    elif OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    report = recount()
    if args == ['--make']:
        with OUTPUT.open('x', encoding='utf-8') as out:
            json.dump(report, out, ensure_ascii=False, indent=1, allow_nan=False)
    old = json.loads(local(OUTPUT.name).read_bytes(), object_pairs_hook=distinct)
    first = next(diff('独立复算', report, old), None)
    require(first is None, f'复算文件不一致 {first}')
    print('计分', len(report['rows']), '配对', len(report['pairs']), '差异', len(report['differences']))
    for d in report['differences'][:10]:
        print(d['path'])
    return int(bool(report['differences']))


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
