"""Reference-only, post-score diagnostic. Neither model's original score is changed."""
from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import json

import numpy as np


CONTROLS = ('word', 'near', 'early', 'strong', 'match', 'cross', 'row', 'tree', 'anchor', 'native')
MAIN = 'nativeend'
KEYS = CONTROLS + (MAIN,)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def key(r):
    return (r['doi'], *r['full_dst'])


def groupkey(r):
    return (r['doi'], *r['group'])


def references(graph):
    """Whole-group ordinal is supplied by the prewoven graph, never by the scored subset."""
    index = {}
    last = {}
    for name, doc in graph.items():
        for mode, pick in doc['picks'].items():
            assert mode == 'base_table_first'
            offset, stop = pick['bounds']
            for e in sorted(pick['edges'], key=lambda x: x['dst']):
                assert e['orientation'] == 'table_first'
                whole = e['earlier_whole']
                assert type(whole) is int and whole >= 0
                r = dict(doc=name, doi=doc['doi'], h=pick['hash'], group=e['group'], cell=e['cell'],
                         src=e['src'], dst=e['dst'], earlier_whole=whole, whole_first=whole == 0)
                for k in ('src', 'dst'):
                    r['full_'+k] = [x+offset for x in e[k]]
                a, b = r['full_src']
                c, d = r['full_dst']
                assert offset <= a < b <= c < d <= stop
                idx, g = key(r), groupkey(r)
                assert idx not in index, ('duplicate reference', idx)
                ordinal, preceding = last.get(g, (0, -1))
                assert whole > preceding, ('inconsistent whole order', idx, whole, preceding)
                r.update(order=ordinal, first=ordinal == 0, earlier_missing=whole-ordinal)
                last[g] = (ordinal+1, whole)
                index[idx] = r
    return index


def align(graph, scores):
    index = references(graph)
    models = list(scores)
    aligned = {}
    fields = ('doc', 'doi', 'h', 'group', 'cell', 'src', 'dst', 'full_src', 'full_dst', 'first', 'order')
    for m, score in scores.items():
        assert score['model'] == m and score['main'] == MAIN
        assert tuple(score['controls']) == CONTROLS
        lookup = {}
        for r in score['rows']:
            idx = key(r)
            assert idx not in lookup, ('duplicate score', m, idx)
            lookup[idx] = r
        missing, extra = set(index)-set(lookup), set(lookup)-set(index)
        assert not missing and not extra, (m, 'missing', sorted(missing)[:5], 'extra', sorted(extra)[:5])
        for idx, r in lookup.items():
            ref = index[idx]
            for f in fields:
                assert r[f] == ref[f], ('coordinate mismatch', m, idx, f, r[f], ref[f])
            assert r['primary'] == (r['valid'] and len(r['top']) >= 2 and r['variants'] >= 2)
            assert r['primary'] == (r['excluded'] is None)
            assert all(type(r['hit'][k]) is bool and r['hit'][k] ==
                       (r['valid'] and r['picks'][k] == r['i']) for k in KEYS), (m, idx)
        aligned[m] = lookup
    rows = []
    for rid, idx in enumerate(sorted(index)):
        ref = index[idx]
        a, b = (aligned[m][idx] for m in models)
        for f in ('value', 'src_value', 'i', 'j'):
            assert a[f] == b[f], ('model mismatch', idx, f)
        ref.update(id=rid, i=a['i'], j=a['j'], by={m: {k: aligned[m][idx][k] for k in
                   ('primary', 'excluded', 'hit')} for m in models})
        rows.append(ref)
    return rows


def grouped(rows, models):
    groups = defaultdict(list)
    for r in rows:
        groups[groupkey(r)].append(r)
    result = []
    for g, members in sorted(groups.items()):
        if len(members) < 2:
            continue
        hits = {m: dict(hit={k: all(r['by'][m]['hit'][k] for r in members)
                             for k in KEYS}) for m in models}
        result.append(dict(doi=g[0], group=list(g[1:]), id=[r['id'] for r in members], by=hits))
    return result


def sizes(rows):
    counts = Counter(groupkey(r) for r in rows)
    return dict(n=len(rows), papers=len({r['doi'] for r in rows}), groups=len(counts),
                multi=sum(n >= 2 for n in counts.values()),
                multi_papers=len({g[0] for g, n in counts.items() if n >= 2}),
                first=sum(r['whole_first'] for r in rows), window_first=sum(r['first'] for r in rows),
                false_first=[r['id'] for r in rows if r['first'] and not r['whole_first']],
                omitted_prior=sum(bool(r['earlier_missing']) for r in rows))


def matrix(units, model):
    by = defaultdict(list)
    for u in units:
        by[u['doi']].append(u['by'][model]['hit'])
    return np.array([[sum(r[k] for r in by[d])/len(by[d]) for k in KEYS]
                     for d in sorted(by)], dtype=np.float64).reshape(-1, len(KEYS))


def balance(units, model, rival):
    """Address-level transitions and within-group net changes remain separate."""
    gain, loss = [], []
    both = 0
    nets = defaultdict(list)
    for u in units:
        hit = u['by'][model]['hit']
        d = int(hit[MAIN])-int(hit[rival])
        if d > 0:
            gain.append(u['id'])
        if d < 0:
            loss.append(u['id'])
        both += int(hit[MAIN] and hit[rival])
        if isinstance(u['id'], int):
            nets[groupkey(u)].append((u['id'], d))
    within = []
    for _, seq in sorted(nets.items()):
        if len(seq) >= 2:
            plus = sum(d > 0 for _, d in seq)
            minus = sum(d < 0 for _, d in seq)
            within.append(dict(ids=[i for i, _ in seq], gain=plus, loss=minus, net=plus-minus))
    return dict(gain=len(gain), loss=len(loss), net=len(gain)-len(loss), both=both,
                neither=len(units)-len(gain)-len(loss)-both, gain_ids=gain, loss_ids=loss,
                within=dict(groups=len(within), positive=sum(v['net'] > 0 for v in within),
                            negative=sum(v['net'] < 0 for v in within),
                            tied=sum(v['net'] == 0 for v in within),
                            offset=sum(bool(v['gain'] and v['loss']) for v in within),
                            net=sum(v['net'] for v in within), members=within))


def interval(values):
    return np.quantile(values, [.025, .975]).tolist() if values is not None else None


def compare(units, models, fixed=None):
    """Same named baseline for both models. Also show each model's own strongest rival."""
    x = {m: matrix(units, m) for m in models}
    n = len(x[models[0]])
    assert all(len(a) == n for a in x.values())
    out = dict(n=len(units), papers=n, shared=None, fixed=fixed, by={})
    if not n:
        return out
    macro = {m: np.array([col.mean() for col in x[m].T]) for m in models}
    joint = np.mean([a[:-1] for a in macro.values()], axis=0)
    shared = out['shared'] = CONTROLS[int(joint.argmax())]
    fixed = out['fixed'] = fixed or shared
    boots = {}
    if n >= 5:
        draw = np.random.default_rng(241224).integers(n, size=(20000, n))
        for m, a in x.items():
            boots[m] = np.stack([col[draw].mean(1) for col in a.T])
        selected = np.mean([b[:-1] for b in boots.values()], axis=0).argmax(axis=0)
    for m, a in x.items():
        best = CONTROLS[int(macro[m][:-1].argmax())]
        base = out['by'][m] = dict(macro=dict(zip(KEYS, macro[m].tolist())), best=best,
                                    hits={k: sum(r['by'][m]['hit'][k] for r in units) for k in KEYS},
                                    gap=float(macro[m][-1]-macro[m][:-1].max()),
                                    vs_max=None, vs_shared_resampled=None, paired={})
        b = boots.get(m)
        if b is not None:
            base['vs_max'] = interval(b[-1]-b[:-1].max(0))
            base['vs_shared_resampled'] = interval(b[-1]-b[selected, np.arange(len(selected))])
        for rival in dict.fromkeys((shared, fixed, best, 'native')):
            i = CONTROLS.index(rival)
            gap = a[:, -1]-a[:, i]
            base['paired'][rival] = dict(gap=float(gap.mean()), win=int((gap > 0).sum()),
                loss=int((gap < 0).sum()), tie=int((gap == 0).sum()),
                ci=interval(b[-1]-b[i] if b is not None else None),
                transitions=balance(units, m, rival))
    return out


def analyze(graph, scores):
    models = list(scores)
    assert len(models) == 2
    rows = align(graph, scores)
    own = {m: [r for r in rows if r['by'][m]['primary']] for m in models}
    common = [r for r in rows if all(r['by'][m]['primary'] for m in models)]
    neither = [r for r in rows if not any(r['by'][m]['primary'] for m in models)]
    only = {m: [r for r in own[m] if not r['by'][other]['primary']]
            for m, other in (models, models[::-1])}
    assert len(common)+sum(map(len, only.values()))+len(neither) == len(rows)
    common_point = compare(common, models)
    fixed = common_point['shared']
    shared = dict(point=common_point, group=compare(grouped(common, models), models, fixed))
    for label, field in [('whole', 'whole_first'), ('window', 'first')]:
        for first, tag in ((True, 'first'), (False, 'later')):
            shared[label+'_'+tag] = compare([r for r in common if r[field] == first], models, fixed)
    checks = {}
    for m, other in (models, models[::-1]):
        chosen = own[m]
        own_units = grouped(chosen, [m])
        stats = dict(point=compare(chosen, [m], fixed), group=compare(own_units, [m], fixed))
        for k in ('point', 'group'):
            frozen = scores[m]['summary'][k]
            s = stats[k]
            assert (s['n'], s['papers']) == (frozen['n'], frozen['papers']), (m, k, 'size')
            if s['n']:
                recomputed = s['by'][m]
                for field in KEYS:
                    assert recomputed['hits'][field] == frozen['hits'][field], (m, k, field)
                    assert abs(recomputed['macro'][field]-frozen['macro'][field]) < 1e-12
                assert recomputed['best'] == frozen['best']
                if s['papers'] >= 5:
                    np.testing.assert_allclose(recomputed['vs_max'], frozen['vs_max'], atol=1e-12, rtol=0)
        for first, tag in ((True, 'first'), (False, 'later')):
            stats['whole_'+tag] = compare([r for r in chosen if r['whole_first'] == first], [m], fixed)
        checks[m] = dict(size=sizes(chosen), only=sizes(only[m]),
                         only_ids=[r['id'] for r in only[m]],
                         other_excluded=dict(Counter(r['by'][other]['excluded'] for r in only[m])),
                         metrics=stats)
    return dict(all=sizes(rows), common=sizes(common), common_ids=[r['id'] for r in common],
                neither=sizes(neither), own=checks, metrics=shared, rows=rows)


def compute(p, models, write):
    """Write once or recompute and compare. All data are confined to three input JSONs."""
    if not __debug__:
        raise RuntimeError('assertions required')
    models = list(models)
    assert len(models) == len(set(models)) == 2 and type(write) is bool
    assert all(m.isalnum() for m in models)
    dest = p/'common_a.json'
    if write and dest.exists():
        raise FileExistsError(dest)
    graph = p/'private.json'
    digest = sha(graph)
    paths = {m: p/(m+'_a.json') for m in models}
    scores = {m: read(path) for m, path in paths.items()}
    assert all(s['graph'] == digest for s in scores.values())
    assert len({s['source'] for s in scores.values()}) == len({s['input'] for s in scores.values()}) == 1
    out = analyze(read(graph), scores)
    out.update(source=sha(Path(__file__)), graph=digest, scores={m: sha(f) for m, f in paths.items()},
               models=models, main=MAIN, controls=list(CONTROLS), notes=[
                   '仅作诊断。每篇等权，逐项或整组按篇内命中比例计。重新按共同位置组成段表组，至少两项才评整组。',
                   '以 DOI 和全文目标字符地址对齐。id 是 rows 中的零起序号，整组以成员 id 列表指代。',
                   'whole_first 指同段同表 earlier_whole 为零。false_first 为窗内首次却非全文首次的项，'
                   'omitted_prior 统计缺少至少一个更早参考项的位置数。未按交集重新定义首次。',
                   'shared 取当前子集上两模型篇均的平均值最高的同名文字法，fixed 沿用共同逐项的 shared。'
                   '单模型 own 中 shared 为本模型本子集最强法。并列按 controls 顺序。',
                   'paired 给定对照不变。vs_max 按本模型每次抽样重选最强。vs_shared_resampled '
                   '按同一批 DOI 抽样后以模型平均值重选共同对照。种子 241224，20000 次，95% 分位区间，低于 5 篇不报区间。',
                   'transitions 的 gain、loss 为末块法相对对照的新增与丢失命中。within 在逐项指标中按至少两项的组'
                   '计算净变化。整组的 transitions 比较全对与否，组内一增一损不会被算作整组改善。'
               ])
    if write:
        data = json.dumps(out, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode()
        with dest.open('xb') as f:
            f.write(data)
    assert read(dest) == out
    return dict(score=sha(dest), common=out['common'],
                own={m: {k: out['own'][m][k] for k in ('size', 'only')} for m in models},
                baseline=out['metrics']['point']['shared'])
