"""事后符号投影复核。python -B -X utf8 projection.py write 或 check。

只重放封存提议的排名，不运行分词、前向或模型加载。先从原提议和正文重建
全部胜者，在内存固定后才读取旧分和私图。输出保留有歧义的地址集合。
"""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
import hashlib
import json
import os
import re
import runpy
import sys

sys.dont_write_bytecode = True
for variable in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS',
                 'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS', 'RAYON_NUM_THREADS'):
    os.environ[variable] = '1'
os.environ.update(TOKENIZERS_PARALLELISM='false', CUDA_VISIBLE_DEVICES='',
                  HF_HUB_OFFLINE='1')
import numpy as np

G = Path(__file__).resolve().parent
MODELS = ('qwen', 'dec', 'smol', 'bloom')
TEXT5 = ('near', 'sentence', 'list', 'syntax', 'later')
TEXT6 = TEXT5 + ('framed',)
STATES = ('pure12', 'pureend', 'local12', 'localend', 'joint12', 'jointend')
FRAMES = ('framed', 'frame12', 'frameend')
BASE = TEXT5 + STATES
METHODS = BASE + FRAMES
ALL = ('positive', 'negative') + METHODS
TAGS = ('primary', 'unique', 'any', 'all', 'all_mixed', 'many', 'sentence')
FOCUS = ('joint12', 'jointend', 'frame12', 'frameend')
EPS = 1e-8
SEED, DRAWS = 241224, 20000
SENT = re.compile(r'[\n!?。]|\.(?!\d)(?=\s|$)')


def read(path):
    return json.loads(path.read_bytes())


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, separators=(',', ':'),
                                     sort_keys=True, allow_nan=False).encode()).hexdigest()


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def programs():
    original = read(G/'freeze.json')['files']
    frame = read(G/'frame_lock.json')['files']
    assert original == {f: sha(G/f) for f in original}
    assert frame['base'] == sha(G/'freeze.json')
    assert frame['methods'] == {f: sha(G/f) for f in frame['methods']}
    prop = runpy.run_path(str(G/'propose.py'))
    fr = runpy.run_path(str(G/'frames.py'))
    assert prop['EPS'] == EPS
    return original, frame, prop, fr


def verified_paths(root, model, original, frame, states):
    folder = root/'blind'/model
    mark = read(folder/'seal.json')
    assert mark['tag'].isalnum()
    work = folder/mark['tag']
    fdir = root/'frame'/model
    start, done = read(work/'start.json'), read(work/'done.json')
    assert sha(work/'done.json') == mark['receipt']
    assert sha(work/'start.json') == done['start'] and sha(work/'run.log') == done['log']
    assert not done['rc'] and not done['stop'] and done['low'] >= 1900 and done['peak'] <= 980
    assert start['pins'] == original and start['worker'] == original['propose.py']
    assert start['kind'] == root.name and start['model'] == model
    assert start['state'] == sha(root/'states.json')
    state = states['models'][model]
    assert state['logs'] == start['logs']
    assert start['inputs'] == {h: dict(v, **{'input.txt': h}) for h, v in state['files'].items()}
    assert set(start['inputs']) == set(done['outputs'])
    fs, lock = read(fdir/'start.json'), read(fdir/'seal.json')
    assert fs['pins'] == frame and fs['inputs'] == done['outputs']
    assert (fs['kind'], fs['model']) == (root.name, model)
    assert lock['start'] == sha(fdir/'start.json')
    assert set(lock['outputs']) == set(done['outputs'])
    return work, fdir, done['outputs'], lock['outputs']


def decide(scores, pairs, cues):
    """按原顺序留全部胜出 pair。判断地址是 cue，重复提及共用一个 cue 仍算唯一。"""
    if not scores:
        return (), (), 'empty', None, None
    best = min(scores.values())
    winners = tuple(k for k, s in scores.items()
                    if s[:-1] == best[:-1] and s[-1]-best[-1] <= EPS)
    addresses = tuple(sorted({pairs[k]['j'] for k in winners}))
    signs = {cues[j]['y'] for j in addresses}
    if len(addresses) == 1:
        category = 'unique'
    elif len(signs) == 1 and None not in signs:
        category = 'same'
    else:
        category = 'mixed'
    old = cues[addresses[0]]['y'] if category == 'unique' else None
    new = next(iter(signs)) if category == 'same' else old
    return winners, addresses, category, old, new


def selftest():
    pairs = [{'j': j} for j in (0, 0, 1, 2, 3)]
    cues = [{'y': y} for y in (1, 1, -1, None)]
    def check(indices, category, old, new):
        assert decide({i: (1, 2) for i in indices}, pairs, cues)[2:] == (category, old, new)
    check([], 'empty', None, None)
    check([0, 1], 'unique', 1, 1)
    check([0, 1, 2], 'same', None, 1)
    check([0, 3], 'mixed', None, None)
    check([0, 4], 'mixed', None, None)
    scores = {0: (1, 0.), 2: (1, EPS), 3: (1, EPS * 1.001), 4: (2, -1.)}
    assert decide(scores, pairs, cues)[:2] == ((0, 2), (0, 1))


def replay(text, trace, frame_record, prop, fr):
    M, C, P = (trace[k] for k in ('mentions', 'cues', 'pairs'))
    mentions, cues = prop['find'](text)
    for old, fresh in ((M, mentions), (C, cues)):
        assert len(old) == len(fresh)
        assert all(all(row[k] == v for k, v in item.items()) for row, item in zip(old, fresh))
    assert len({tuple(c['span']) for c in C}) == len(C)
    assert [(p['i'], p['j']) for p in P] == [(i, j) for i, m in enumerate(M) for j in m['choices']]
    expected = [m['picks'] for m in M]
    prop['decide'](M, C, P)
    assert expected == [m['picks'] for m in M]
    assert fr['run'](text, trace) == frame_record
    local, line = defaultdict(list), defaultdict(list)
    for k, p in enumerate(P):
        m, c = M[p['i']], C[p['j']]
        assert c['y'] in (-1, 1)
        assert p['meta'] == prop['form'](text, m, c)
        a, b = sorted((m, c), key=lambda x: x['span'][0])
        assert p['source'] == a['tokens'] and p['query'] == b['tokens'][1]-1
        assert p['visible'] == (a['tokens'][1] <= b['tokens'][0] and a['prefix'] and b['prefix'])
        assert all((p['a'+stage] is not None) == p['visible'] for stage in ('12', 'end'))
        local[p['i']].append(k)
        line[m['line'][0], m['h']].append(k)
    out, ties, records = [], [], []
    for i, m in enumerate(M):
        scores = {name: {} for name in METHODS}
        for k in line[m['line'][0], m['h']]:
            p = P[k]
            f = p['meta']
            syntax, frame, tail = f[3:], p['frame'], [f[2], f[0]]
            scores['later'][k] = syntax + tail
            scores['framed'][k] = frame + tail
            if p['i'] == i:
                scores['near'][k] = [f[0]]
                scores['sentence'][k] = [f[1], f[0]]
                scores['list'][k] = [f[4], f[2]]
                scores['syntax'][k] = syntax + tail
            if p['visible']:
                for block in ('12', 'end'):
                    z = [-p['a'+block]]
                    scores['joint'+block][k] = syntax + z
                    scores['frame'+block][k] = frame + z
                    if p['i'] == i:
                        scores['pure'+block][k] = z
                        scores['local'+block][k] = syntax + z
        assert list(scores['near']) == local[i]
        row = dict(h=m['h'], span=m['span'], values={}, evidence={})
        ambiguous = defaultdict(list)
        for name in METHODS:
            wins, addresses, cat, old, new = decide(scores[name], P, C)
            ref = (frame_record['rows'][i] if name in FRAMES else m['picks'])[name]
            assert ref == (wins[0] if cat == 'unique' else None)
            if ref is not None:
                row['evidence'][name] = [P[ref]['i'], P[ref]['j']]
            row['values'][name] = (cat, old, new)
            if len(addresses) > 1:
                ambiguous[wins, addresses, cat, new].append(name)
            records.append((i, name, wins, addresses, cat, old, new))
        for (wins, addresses, cat, new), names in ambiguous.items():
            ties.append(dict(i=i, h=m['h'], span=m['span'], methods=names, category=cat,
                             sign=new, pairs=[[k, P[k]['i'], P[k]['j']] for k in wins],
                             cues=[[j, C[j]['span'], C[j]['neg'], C[j]['y']] for j in addresses]))
        out.append(row)
    return dict(rows=out, ties=ties, winners=digest(records), pairs=len(P))


def blind(root, model, programs_, states):
    original, frame, prop, fr = programs_
    work, fd, outputs, framed = verified_paths(root, model, original, frame, states)
    rebuilt = {}
    for h, dg in sorted(outputs.items()):
        path, first, second = root/'text'/(h+'.txt'), work/(h+'.json'), fd/(h+'.json')
        assert sha(path) == h and sha(first) == dg and sha(second) == framed[h]
        trace = read(first)
        assert trace['sha'] == h
        rebuilt[h] = replay(path.read_bytes().decode(), trace, read(second), prop, fr)
    pins = dict(proposals=sha(work/'done.json'), frame=sha(fd/'seal.json'),
                winners=digest({h: r['winners'] for h, r in rebuilt.items()}),
                windows=len(rebuilt), mentions=sum(len(x['rows']) for x in rebuilt.values()),
                pairs=sum(x['pairs'] for x in rebuilt.values()))
    return rebuilt, pins


def score_doc(root, key, article, prev, replayed):
    """按私图的原地址重新成组。未能匹配提议的可核项也进分母。"""
    h = article['hash']
    assert (prev['h'], prev['doi']) == (h, article['doi'])
    s = (root/'text'/(h+'.txt')).read_bytes().decode()
    rows = replayed['rows']
    lookup = {tuple(m['span']): i for i, m in enumerate(rows)}
    assert len(lookup) == len(rows)
    gold = defaultdict(set)
    for report in article['table']['rows']:
        gold[report['h']].add(report['y'])
    accepted = {k: next(iter(v)) for k, v in gold.items() if len(v) == 1}
    assert accepted == article['table']['gold']
    paragraphs, seen = defaultdict(list), set()
    assert len(article['uses']) == len(prev['cases'])
    for use, original in zip(article['uses'], prev['cases']):
        p, code, y = use['p'], use['h'], use['y']
        a, b = use['span']
        assert y == accepted.get(code) and ''.join(s[a:b].split()) == 'H'+code
        i = lookup.get((a, b))
        first = (p, code) not in seen
        seen.add((p, code))
        sentence = len(SENT.findall(s[use['b'][0]:a]))
        if i is None:
            val = {m: ('empty', None, None) for m in METHODS}
            evidence = {}
        else:
            assert rows[i]['h'] == code
            val = rows[i]['values']
            evidence = {k: x for k, x in rows[i]['evidence'].items() if k in BASE}
        old = dict(positive=1, negative=-1, **{m: val[m][1] for m in METHODS})
        new = dict(positive=1, negative=-1, **{m: val[m][2] for m in METHODS})
        assert original == dict(index=i, p=p, h=code, pos=a, first=first, sentence=sentence,
                                y=y, pred={m: old[m] for m in ALL if m not in FRAMES},
                                evidence=evidence)
        if y is None:
            continue
        paragraphs[p].append(dict(uid=f'{key}:{p}:H{code}@{a}', index=i, y=y, first=first,
                                  sentence=sentence, old=old, new=new,
                                  cat={m: val[m][0] for m in METHODS}))
    result = defaultdict(list)
    pending = iter(prev['units'])
    for p, cases in paragraphs.items():
        def add(tag, items, suffix=''):
            addr = f'{key}:{p}'+suffix
            actual = next(pending)
            n = len(items)
            signs = Counter(x['y'] for x in items)
            assert actual == dict(p=p, tag=tag, n=n, indices=[x['index'] for x in items],
                                  mixed=len(signs)>1, cap=max(signs.values()),
                                  hits={m: sum(x['old'][m] == x['y'] for x in items)
                                        for m in ALL if m not in FRAMES},
                                  abstain={m: sum(x['old'][m] is None for x in items)
                                           for m in ALL if m not in FRAMES})
            result[tag].append((article['doi'], addr, items))
        first = [x for x in cases if x['first']]
        add('any', first)
        add('all', cases)
        n = Counter(x['y'] for x in first)
        if len(n) == 2:
            add('primary', first)
            add('all_mixed', cases)
            if len(first) == len(cases):
                add('unique', first)
            if min(n.values()) > 1:
                add('many', first)
        for sentence in sorted({x['sentence'] for x in cases}):
            items = [x for x in cases if x['sentence'] == sentence]
            if len({x['y'] for x in items}) > 1:
                add('sentence', items, f':s{sentence}')
    assert next(pending, None) is None
    return result


def classes(categories):
    c = Counter(categories)
    assert set(c) <= {'unique', 'same', 'mixed', 'empty'}
    return dict(unique=c['unique'], empty=c['empty'], same=c['same'], mixed=c['mixed'],
                unresolved=c['empty']+c['mixed'])


def flags(groups, mode):
    """整段以全部符号相符为通过。逐项按篇合并本篇所有符合条件的项。"""
    units, items, hits = {}, {}, {}
    for doi, address, cases in groups:
        units[address] = doi
        for row in cases:
            assert row['uid'] not in items
            items[row['uid']] = doi
    assert len(units) == len(groups)
    by_paper = sorted(set(units.values()))
    for m in ALL:
        full, indiv, empty = set(), set(), 0
        for doi, address, cases in groups:
            if all(c[mode][m] == c['y'] for c in cases):
                full.add(address)
            indiv.update(c['uid'] for c in cases if c[mode][m] == c['y'])
            empty += sum(c[mode][m] is None for c in cases)
        def rates(pool, correct):
            n = Counter(pool.values())
            k = Counter(pool[t] for t in correct)
            return np.array([k[p]/n[p] for p in by_paper], dtype='f8')
        hits[m] = dict(group=full, item=indiv, abstain=empty,
                       macro=rates(units, full), individual=rates(items, indiv))
    return hits


def pack(data):
    return dict(macro={m: float(x['macro'].mean()) for m, x in data.items()},
                individual={m: mean(x['individual'].tolist()) for m, x in data.items()},
                full={m: len(x['group']) for m, x in data.items()},
                hits={m: len(x['item']) for m, x in data.items()},
                abstentions={m: x['abstain'] for m, x in data.items()})


def resample(n, before, after):
    """每批最多 512 组重采样，复用同一组篇序，重复向量只抽一次。"""
    all_rates = {}
    for block in (before, after):
        for row in block.values():
            for axis in ('macro', 'individual'):
                v = row[axis]
                all_rates[v.tobytes()] = v
    samples = {key: np.empty(DRAWS) for key in all_rates}
    if n >= 5:
        rng = np.random.default_rng(SEED)
        for start in range(0, DRAWS, 512):
            stop = min(start+512, DRAWS)
            take = rng.integers(n, size=(stop-start, n))
            for key, v in all_rates.items():
                samples[key][start:stop] = v[take].mean(1)
    def compare(data, axis, baselines, look):
        best = max(baselines, key=lambda m: data[m][axis].mean())
        score = data[best][axis].mean()
        def draws(method):
            return samples[data[method][axis].tobytes()]
        if n >= 5:
            upper = np.maximum.reduce([draws(m) for m in baselines])
        ans = {'best': best}
        for method in look:
            axis2 = 'group' if axis == 'macro' else 'item'
            a, b = data[method][axis2], data[best][axis2]
            stat = dict(gap=float(data[method][axis].mean()-score), plus=len(a-b), minus=len(b-a))
            if n >= 5:
                stat['ci'] = np.quantile(draws(method)-upper, [.025, .975]).tolist()
            ans[method] = stat
        return ans
    return compare


def verify_report(report, block, common, comparison):
    for key in ('articles', 'groups', 'mentions', 'cap'):
        assert report[key] == common[key]
    if not report['groups']:
        return
    for key in ('macro', 'individual', 'full', 'hits', 'abstentions'):
        assert all(block[key][m] == v for m, v in report[key].items()), key
    assert report['best'] == comparison['best']
    for m in ('joint12', 'jointend', 'pure12', 'frame12', 'frameend'):
        if m in report:
            actual, target = comparison[m], report[m]
            assert actual.keys() == target.keys()
            for key in target:
                assert np.allclose(actual[key], target[key], rtol=0, atol=2e-14), (key, actual, target)


def changes(before, after, groups):
    ans = {}
    for m in METHODS:
        old, new = before[m], after[m]
        gains = sorted(new['item']-old['item'])
        losses = sorted(old['item']-new['item'])
        group_gains = sorted(new['group']-old['group'])
        group_losses = sorted(old['group']-new['group'])
        assert not losses and not group_losses
        newly_wrong = sorted(x['uid'] for _, _, rows in groups for x in rows
                             if x['cat'][m] == 'same' and x['new'][m] != x['y'])
        assert old['abstain']-new['abstain'] == len(gains) + len(newly_wrong)
        if gains or newly_wrong:
            ans[m] = dict(item_gain=gains, item_loss=losses, group_gain=group_gains,
                          group_loss=group_losses, abstain_to_wrong=newly_wrong)
    return ans


def paired(before, after, method, text, groups):
    """固定同一文字法，逐项追踪状态法原净胜例中仅被文字弃权造成的部分。"""
    result = {}
    for axis in ('group', 'item'):
        x0, x1 = before[method][axis], after[method][axis]
        y0, y1 = before[text][axis], after[text][axis]
        erased = (x0-y0) & y1
        assert erased == (x0-y0)-(x1-y1)
        result[axis] = dict(old_plus=sorted(x0-y0), old_minus=sorted(y0-x0),
                            new_plus=sorted(x1-y1), new_minus=sorted(y1-x1),
                            erased_by_text_consensus=sorted(erased))
        if axis == 'group':
            linked = {k: [x['uid'] for x in rows if x['cat'][text] == 'same']
                      for _, k, rows in groups if k in erased}
            assert all(v and set(v) <= (after[text]['item']-before[text]['item']) for v in linked.values())
            result[axis]['decisive_items'] = linked
    return result


def summarize(tag, groups, base_report, frame_report):
    common = dict(articles=len({d for d, _, _ in groups}), groups=len(groups),
                  mentions=sum(len(rows) for _, _, rows in groups),
                  cap=sum(max(Counter(x['y'] for x in rows).values()) for _, _, rows in groups))
    if not groups:
        assert base_report == common and (frame_report is None or frame_report == common)
        return common
    old, new = flags(groups, 'old'), flags(groups, 'new')
    compare = resample(common['articles'], old, new)
    classes_ = {m: classes(x['cat'][m] for _, _, rows in groups for x in rows) for m in METHODS}
    for m, c in classes_.items():
        assert c['unresolved'] == new[m]['abstain']
        assert c['unresolved']+c['same'] == old[m]['abstain']
        assert c['unique']+old[m]['abstain'] == common['mentions']
    out = dict(**common, categories=classes_, changes=changes(old, new, groups))
    for mode, data in (('old', old), ('new', new)):
        section = out[mode] = pack(data)
        for title, texts, methods in (('text5', TEXT5, ('joint12', 'jointend', 'pure12')),
                                      ('text6', TEXT6, FOCUS+('pure12',))):
            section[title] = {axis: compare(data, axis, texts, methods)
                              for axis in ('macro', 'individual')}
    verify_report(base_report, out['old'], common, out['old']['text5']['macro'])
    if frame_report is not None:
        verify_report(frame_report, out['old'], common, out['old']['text6']['macro'])
    # 原计划与附加对照分别列示。原对手与投影后对手不同时，再做固定对手比较。
    if tag in TAGS:
        out['comparisons'] = {}
        for method in FOCUS:
            rival = 'framed' if method.startswith('frame') else 'later'
            opponents = {rival}
            for mode in ('old', 'new'):
                for n in ('text5', 'text6'):
                    for axis in ('macro', 'individual'):
                        opponents.add(out[mode][n][axis]['best'])
            out['comparisons'][method] = {
                t: paired(old, new, method, t, groups) for t in sorted(opponents)}
    return out


def score(root, model, plan, private, batch, model_trace, pins, rules):
    basefile = root/(model+'.json')
    framefile = root/(model+'_frame.json')
    assert sha(basefile) == batch['results'][model]['record']
    base, frame = read(basefile), read(framefile)
    assert base['reports'] == batch['results'][model]['reports']
    assert base['methods'] == rules[0] and base['proposals'] == pins['proposals']
    assert base['graph'] == plan['graph'] and base['state'] == sha(root/'states.json')
    assert frame['prior'] == sha(basefile) and frame['pins'] == rules[1] and frame['seal'] == pins['frame']
    assert set(base['docs']) == set(private)
    assert set(model_trace) == {d['hash'] for d in private.values()}
    assert set(base['reports']) == set(TAGS) and set(frame['reports']) == set(TAGS)-{'all'}
    grouped = defaultdict(list)
    ties, raw = {}, {}
    for key, article in private.items():
        trace = model_trace[article['hash']]
        units = score_doc(root, key, article, base['docs'][key], trace)
        for tag, subset in units.items():
            grouped[tag].extend(subset)
        if trace['ties']:
            ties[key] = trace['ties']
    for m in METHODS:
        raw[m] = classes(r['values'][m][0] for d in model_trace.values() for r in d['rows'])
    report = {tag: summarize(tag, grouped[tag], base['reports'][tag], frame['reports'].get(tag))
              for tag in TAGS}
    q = plan['counts']
    assert report['primary']['articles'] == q['mixed_papers']
    assert report['primary']['groups'] == q['mixed_paras']
    assert report['all']['mentions'] == q['covered']
    assert sum(len(d['uses']) for d in private.values()) == q['mentions']
    assert pins['mentions'] == base['counts']['raw_mentions'] and pins['pairs'] == base['counts']['proposed_pairs']
    pins.update(base_scores=sha(basefile), frame_scores=sha(framefile))
    return dict(verified=pins, raw=raw, ties=ties, reports=report)


NOTES = {
    'scope': '事后复核。旧规保留一个判断地址，否则弃权。新规仅放宽多个不同判断地址同号时的符号判定。所有旧分及准入结论不改。',
    'order': '先在全部批次及模型上重放提议并固定胜者摘要，再开已封私图评分。重放从已封的可见性和注意力分数起，未重新计算模型、分词或状态。',
    'rank': '沿用各自原候选、可见性和排序。字典序最小值之前各维须全等，末维与最小值之差至多 1e-8。多条提及共用同一判断地址只算一个。',
    'categories': 'raw 是全文窗提议，reports 是私图合格分母。unique 为单地址，empty 为无可用候选（含未匹配提议），same 为多个地址且全同一非空符号，mixed 为多个地址异号。unresolved 是 empty 与 mixed 合计，勿再加一次。限定与未决符号原程序已在候选层排除。',
    'ties': '按文档键保存所有多地址胜者。i 是原提及序号，h 是编号，span 为提及区间，pairs 每行为原 pair 序号、实际提及序号、判断序号。cues 每行为判断序号、判断区间、否定区间列表、局部符号。地址均从零开始，窗口内字符半开。仅保留集合，不选代表地址。',
    'groups': 'primary 取同段各编号首现且含两种表决定，unique 再限无重复，many 再限正负各至少两项。any 为可核段的各编号首现，all 为全部可核提及，all_mixed 为主段全部可核提及，sentence 为同句含两种决定的全部可核提及。各分组重叠，不合并。',
    'scores': 'group 是原合格段或句全对，item 是其中逐项相符，弃权按未中。full、hits、abstentions 是原始个数。macro 先按篇平均组全对率，individual 先按篇汇总项后算正确率，再跨 DOI 等权。cap 是各组只报同一符号可中的项数之和。',
    'intervals': '每批每组按 DOI 排序，成对有放回抽篇两万次，种子 241224。每次用该次最强文字法作差，报告 2.5% 和 97.5% 分位，少于五篇不报。旧法比旧文字，新法比新文字。best 为点估计最强者，plus 和 minus 针对该固定对手。常量正负不作有地址基线。',
    'changes': 'changes 省略全零方法。item_gain/loss 与 group_gain/loss 为同一方法新对旧。abstain_to_wrong 为新给出符号但仍错。comparisons 比固定状态法与固定文字法，plus 为仅状态法命中，minus 相反，erased_by_text_consensus 为原状态法独中、文字仅靠同号弃权放宽即追回的部分。decisive_items 给对应整组必需的项。',
    'keys': '项地址为文档键、原段号、H 编号和窗口内起始字符。组地址为文档键与原段号，句组另加句序。documents 给 DOI 和原文哈希。举例 a:3:H2@45 表示文档 a 段 3 的 H2 从窗口字符 45 开始。',
    'limits': '仅检验与同文表格报告符号相符。表行不能验证同号具体出处、语义范围、事实或作者意图。全行事后选择不表示前缀预测。分组、模型共享原文，不是独立重复。事后差区间仅描述本批变动。',
}


def main():
    if not __debug__ or sys.argv[1:] not in (['write'], ['check']):
        raise SystemExit('python -B -X utf8 projection.py write | check')
    target = G/'projection.json'
    write = sys.argv[1] == 'write'
    if write and target.exists():
        raise FileExistsError(target)
    selftest()
    rules = programs()
    inputs = dict(script=sha(Path(__file__)), freeze=sha(G/'freeze.json'),
                  frame_lock=sha(G/'frame_lock.json'))
    result = dict(inputs=inputs, notes=NOTES, text5=list(TEXT5), text6=list(TEXT6),
                  seed=SEED, draws=DRAWS, batches={})
    # 盲重放只读正文、程序、状态清单、提议及其封印。所有模型完成后才打开评分文件。
    staged = {}
    for kind in ('dev', 'test'):
        root = G/kind
        states = read(root/'states.json')
        assert states['plan'] == sha(root/'plan.json') and set(states['models']) == set(MODELS)
        for model in MODELS:
            staged[kind, model] = blind(root, model, rules, states)
            print('replay', kind, model, staged[kind, model][1]['winners'][:12], flush=True)
    prior_doi = set()
    for kind in ('dev', 'test'):
        root = G/kind
        plan, batch = read(root/'plan.json'), read(root/'summary.json')
        assert plan['kind'] == kind and sha(root/'private.json') == plan['graph']
        private = {k: d for k, d in read(root/'private.json').items() if 'hash' in d}
        assert sorted(d['hash'] for d in private.values()) == plan['order']
        doi = {d['doi'] for d in private.values()}
        assert len(doi) == len(private) and not doi & prior_doi
        prior_doi.update(doi)
        models = {}
        result['batches'][kind] = dict(plan=sha(root/'plan.json'), graph=plan['graph'],
            summary=sha(root/'summary.json'), counts=plan['counts'],
            documents={k: [d['doi'], d['hash']] for k, d in private.items()}, models=models)
        anchor = None
        for model in MODELS:
            trace, pins = staged.pop((kind, model))
            signature = digest({h: [[row['values'][m] for m in TEXT6] for row in d['rows']]
                                for h, d in trace.items()})
            if anchor is None:
                anchor = signature
            assert signature == anchor
            item = models[model] = score(root, model, plan, private, batch, trace, pins, rules)
            primary = item['reports']['primary']
            print(kind, model, primary['articles'], primary['groups'], primary['mentions'],
                  primary['changes'].get('framed', {}), primary['new']['text6']['macro']['frame12'], flush=True)
    assert inputs['script'] == sha(Path(__file__))
    body = (json.dumps(result, ensure_ascii=False, sort_keys=True, indent=1, allow_nan=False)+'\n').encode()
    if write:
        with target.open('xb') as out:
            out.write(body)
    assert target.read_bytes() == body
    print('verified', target.name, len(body), sha(target), flush=True)


if __name__ == '__main__':
    main()
