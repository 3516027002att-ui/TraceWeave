"""Post-freeze diagnostics only. python -B late_diag.py dev|test write|check

The reference and all proposal files must already be sealed. No forward run.
Use 'selftest' for a purely in-memory check with synthetic tokens and rows.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
from statistics import mean, median


TAG = re.compile(r'\bH[ \t]*([1-9]\d?[a-f]?)\b')
# Conservative surface cues only. A shared number does not imply a shared suffix.
ALIAS = re.compile(
    r'\b(?:hypothes(?:is|es)|hyp\.?)[ \t]*(?:no\.?[ \t]*)?'
    r'[(\[]?[ \t]*([1-9]\d?)([a-f]?)\b', re.I)


def number(code):
    return re.match(r'[1-9]\d?', code)[0]


def cues(text, start, stop, code):
    """Only inspect characters actually seen. Coordinates refer to window text."""
    out = []
    for m in ALIAS.finditer(text, start, stop):
        if m[1] == number(code):
            out.append(dict(span=list(m.span()), code=m[1]+m[2].lower()))
    return out


def digit(text, a, pool_codes, native, tokenizer):
    """Observe the very first numeric piece. Never equate it to a source choice."""
    if not a['pool']:
        return dict(reason='empty_pool')
    left, right = a['label']
    num = number(a['code'])
    start = text.index(num, left, right)
    offsets, ids = native['offsets'], native['ids']
    step = next((v for v in a['next'] if offsets[v['t']][1] > start), None)
    if step is None:
        return dict(reason='no_native_step')
    t = step['t']
    lo, hi = offsets[t]
    if lo != start or hi > start+len(num) or hi <= lo or offsets[t-1][1] != start:
        return dict(reason='crossing_or_gap')
    if tokenizer.encode(text[:start], add_special_tokens=False).ids != ids[:t]:
        return dict(reason='recut')
    assert step['token'] == ids[t] and step['top'] == native['best'][t-1]
    assert step['rank'] == native['rank'][t-1]
    piece = text[lo:hi]
    top = tokenizer.decode([step['top']], skip_special_tokens=False)
    if tokenizer.decode([ids[t]], skip_special_tokens=False) != piece:
        return dict(reason='decode_mismatch')
    codes = sorted(set(pool_codes))
    return dict(reason='ok', t=t, piece=piece, complete_number=piece == num,
                top_id=step['top'], top=top, true_id=ids[t], rank=step['rank'],
                hit=step['top'] == ids[t],
                same_number=[c for c in codes if number(c) == num],
                same_prefix=[c for c in codes if number(c).startswith(piece)],
                top_prefix=[c for c in codes if top and number(c).startswith(top)])


def annotate(rows, spans, meta, text, native, tokenizer):
    """Replicate first-use eligibility independently of the score flags."""
    assert len(rows) == len(meta['refs'])
    seen = set()
    for r, ref in zip(rows, meta['refs'], strict=True):
        code, j, origin = r['code'], r['index'], r['origin']
        a = spans[j]
        assert a['code'] == code == ref['code'] and a['label'] == ref['label']
        left, right = a['label']
        assert text[left:right] == ref['raw']
        p0 = ref['block'][0]
        first = code not in seen
        seen.add(code)
        alone = TAG.search(text[p0:left]) is None
        pool = a['pool']
        pre, _, end = a['stops']
        cut = native['offsets'][pre][1] if pre >= 0 else 0
        before = pre >= 0 and cut <= left and a['causal'][0]
        primary = first and alone and len(pool) >= 2 and before
        assert (first, alone, before, primary) == (
            r['first'], r['alone'], r['visible'][0], r['primary'])
        assert len(pool) == r['pool'] and (origin in pool) == r['available']
        alias = cues(text, p0, cut, code) if before and p0 < cut else []
        window = [i for i in range(j) if spans[i]['code'] == code]
        prior = [i for i in window if i > origin]
        window_nondef = [i for i in window if 'body' not in spans[i] and i != origin]
        heads = [i for i in prior if 'body' in spans[i]]
        nondef = [i for i in prior if 'body' not in spans[i]]
        assert bool(prior) == r['repeat']
        same = [i for i in pool if spans[i]['code'] == code]
        pool_codes = [spans[i]['code'] for i in pool]
        r.update(pre_cut=cut if before else None, alias_spans=alias,
                 alias=any(q['code'] == code for q in alias),
                 number_cue=bool(alias), prior_heads=heads, prior_nondef=nondef,
                 window_nondef=window_nondef,
                 same_code_pool=same, multiple=len(same) > 1,
                 repeated_pool_code=len(set(pool_codes)) < len(pool),
                 border=a['border'], causal=a['causal'], end=end, pool_ids=pool,
                 digit=digit(text, a, pool_codes, native, tokenizer))


def collisions(rows, spans, state, eps):
    """One winner per fixed query and source pool, even in multi-target sentences."""
    groups = defaultdict(list)
    for r in rows:
        groups[(r['doc'], r['end'], tuple(r['pool_ids']))].append(r)
    out = []
    for (doc, end, pool), group in groups.items():
        if len({r['code'] for r in group}) < 2:
            continue
        eligible = [r for r in group if r['visible'][2] and r['available']]
        counts = Counter(r['answer'] for r in eligible)
        cap = max(counts.values(), default=0)
        hits = {}
        for method in state:
            key = 'end_'+method
            expected = None
            for r in group:
                scores = spans[r['index']]['trace'][2][method] if pool else []
                assert len(scores) == len(pool)
                if expected is None:
                    expected = scores
                # Identical per-candidate vectors imply identical worst-tie ranks.
                assert scores == expected, (doc, end, method, r['index'])
                idx = r['answer']
                rank = None if idx is None else 1+sum(
                    v >= scores[idx]-eps for i, v in enumerate(scores) if i != idx)
                assert r['ranks'][key] == rank
                assert r['hit'][key] == (r['visible'][2] and rank == 1)
            hits[method] = sum(r['hit'][key] for r in group)
            assert hits[method] <= cap
        out.append(dict(doc=doc, end=end, pool=list(pool), indices=[r['index'] for r in group],
                        codes=[r['code'] for r in group], n=len(group),
                        visible=sum(r['visible'][2] for r in group), eligible=len(eligible),
                        cap=cap, hits=hits))
    return out


def metrics(rows, keys):
    by_doi = defaultdict(list)
    for r in rows:
        by_doi[r['doi']].append(r)
    hits = {k: sum(r['hit'][k] for r in rows) for k in keys}
    macro = {k: mean(mean(r['hit'][k] for r in group) for group in by_doi.values())
             for k in keys} if rows else {}
    return dict(n=len(rows), articles=len(by_doi), in_pool=sum(r['available'] for r in rows),
                hits=hits, macro=macro)


def stages(rows, state):
    out = {}
    common = [r for r in rows if all(r['visible'])]
    for z, stage in enumerate(('pre', 'name', 'end')):
        keys = [stage+'_'+m for m in state]
        if z == 1:
            keys.append('literal')
        valid = [r for r in rows if r['visible'][z]]
        out[stage] = dict(total=len(rows), invisible=len(rows)-len(valid),
                          border_fail=sum(not r['border'][z] for r in rows),
                          recut_fail=sum(not r['causal'][z] for r in rows),
                          visible=metrics(valid, keys),
                          available_visible=metrics([r for r in valid if r['available']], keys),
                          common=metrics(common, keys))
    return out


def digits(rows):
    valid = [r['digit'] for r in rows if r['digit']['reason'] == 'ok']
    return dict(n=len(rows), reasons=dict(Counter(r['digit']['reason'] for r in rows)),
                observed=len(valid), top1=sum(d['hit'] for d in valid),
                median_rank=median(d['rank'] for d in valid) if valid else None,
                full_number=sum(d['complete_number'] for d in valid),
                shared_number=sum(len(d['same_number']) > 1 for d in valid),
                shared_piece=sum(len(d['same_prefix']) > 1 for d in valid),
                top1_shared_piece=sum(d['hit'] and len(d['same_prefix']) > 1 for d in valid),
                top_matches_any_prefix=sum(bool(d['top_prefix']) for d in valid))


def report(rows, groups, sc):
    primary = [r for r in rows if r['primary']]
    collided = {(g['doc'], i) for g in groups for i in g['indices']}
    for r in rows:
        r['collision'] = (r['doc'], r['index']) in collided
    strata = dict(all=rows, primary=primary,
                  empty=[r for r in rows if not r['pool']],
                  single=[r for r in rows if r['pool'] == 1],
                  first_single=[r for r in rows if r['pool'] == 1 and r['first']
                                and r['alone'] and r['visible'][0]],
                  missing=[r for r in rows if not r['available']],
                  collision=[r for r in rows if r['collision']])
    for field in ('alias', 'number_cue', 'prior_heads', 'prior_nondef', 'window_nondef', 'multiple',
                  'repeated_pool_code', 'collision', 'available'):
        for value in (True, False):
            key = 'primary_'+('' if value else 'no_')+field
            strata[key] = [r for r in primary if bool(r[field]) == value]
    strata['primary_clean'] = [r for r in primary if r['available'] and not
                                (r['number_cue'] or r['repeat'] or r['multiple'])]
    frozen = sc.summarize(rows)['primary']
    keys = (*sc.TEXT, 'pre_body12')
    primary_metrics = metrics(primary, keys)
    for key in ('articles', 'n', 'in_pool'):
        assert primary_metrics[key] == frozen[key]
    if primary:
        for key in keys:
            assert primary_metrics['macro'][key] == frozen['macro'][key]
            assert primary_metrics['hits'][key] == frozen['hits'][key]
    return dict(primary=frozen,
                strata={k: metrics(v, keys) for k, v in strata.items()},
                stages={k: stages(v, sc.STATE) for k, v in strata.items()
                        if k in ('all', 'primary', 'single', 'collision', 'primary_no_collision')},
                digits={k: digits(v) for k, v in strata.items()},
                collision_summary=dict(groups=len(groups),
                    **{k: sum(g[k] for g in groups) for k in ('n', 'eligible', 'visible', 'cap')},
                    hits={m: sum(g['hits'][m] for g in groups) for m in sc.STATE}),
                collisions=groups, rows=rows)


def diagnose(sc, kind, model, graph, tokenizer):
    rows, groups = [], []
    base = sc.L/kind
    for key, meta in graph.items():
        if 'hash' not in meta:
            continue
        h = meta['hash']
        text = (base/'text'/(h+'.txt')).read_bytes().decode()
        prop = sc.read(base/'reads'/model/(h+'.json'))
        assert prop['tokenizer'] == sc.MODELS[model]['tokenizer']
        folder = sc.loc(kind, 'main', model)/h
        path = folder/'output.json'
        assert sc.sha(path) == sc.read(folder/'receipt.json')['files']['output.json']
        native = sc.read(path)
        assert len(native['ids']) == len(native['offsets']) == prop['n']
        unit = sc.unit(kind, model, key, meta)
        annotate(unit, prop['spans'], meta, text, native, tokenizer)
        groups.extend(collisions(unit, prop['spans'], sc.STATE, sc.EPS))
        rows.extend(unit)
    assert len(rows) == sc.read(base/'input.json')['refs']
    return report(rows, groups, sc)


def run(kind, action):
    import score as sc
    from tokenizers import Tokenizer
    base = sc.L/kind
    dst = base/'late_diag.json'
    if action == 'write' and dst.exists():
        raise FileExistsError(dst)
    sc.verify(kind)
    graph = sc.read(base/'private.json')
    result = dict(kind=kind, graph=sc.sha(base/'private.json'), method=sc.sha(sc.L/'methods.json'),
                  traces=sc.sha(base/'complete.json'), diagnostic=sc.sha(Path(__file__)),
                  notes=[
                      '主检沿用冻结的 per DOI 等权汇总。额外分层仅作诊断，子集可重叠。',
                      'alias 只查同段可见前缀中的 Hypothesis、Hypotheses、Hyp 加同号，'
                      'number_cue 也收数字相同但后缀不同者。例为 Hypothesis 2 (H2)。',
                      'prior_heads 与 prior_nondef 分别指原定义之后、当前提及之前同号的'
                      '提议行首来源与非来源，前者仅为疑似重述。multiple 指池中目标同号多址。',
                      'window_nondef 覆盖全窗当前位置之前同号、非提议行首来源且非原定义的提及。',
                      'primary_clean 只保留来源在池、无同数字别称、无原定义后同号复现、无目标多址者。',
                      'stages 用可见项、可见且来源在池项、三时点共同可见项分别计分。'
                      'border_fail 与 recut_fail 可重叠。strata 沿用原计分分母。',
                      'digit 为数字首枚前缀重切相同的原生预测，只存全词表首选与真词名次。'
                      'H2a 和 H2b 共享 2，命中首枚不能认定已定位编号。'
                      'same_prefix 和 top_prefix 仅比字面数字前缀，无法恢复候选相对分数。',
                      '碰撞按同文档、同末端词位、同来源池且不同编号统计。cap 为各组可见且'
                      '在池的最高答案频数之和，每种读法分别适用。空池无有效排名。'
                  ], scores={})
    for model in sc.NAMES:
        path = sc.folder(model)/'tokenizer.json'
        assert sc.sha(path) == sc.MODELS[model]['tokenizer']
        tokenizer = Tokenizer.from_file(str(path))
        tokenizer.no_padding()
        tokenizer.no_truncation()
        result['scores'][model] = diagnose(sc, kind, model, graph, tokenizer)
    data = json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode()
    if action == 'write':
        with dst.open('xb') as f:
            f.write(data)
    assert sc.read(dst) == result
    print(kind, action, sc.sha(dst))


def selftest():
    from types import SimpleNamespace
    class Char:
        def encode(self, text, **kwargs):
            return SimpleNamespace(ids=list(map(ord, text)))
        def decode(self, ids, **kwargs):
            return ''.join(map(chr, ids))
    text = 'H2a alpha.\nH2b bravo.\nH2a again.\nSee H2a.\nSupport Hypothesis 2a (H2a) but reject H2b.'
    ids = list(map(ord, text))
    native = dict(ids=ids, offsets=[[i, i+1] for i in range(len(ids))],
                  best=ids[1:], rank=[1]*len(ids))
    spans = []
    rows = []
    meta = dict(refs=[])
    for i, tag in enumerate(TAG.finditer(text)):
        l, h = tag.span()
        span = dict(code=tag[1], label=[l, h])
        spans.append(span)
        if i < 4:
            if i < 3:
                span['body'] = [h, h+3]
            continue
        span.update(pool=[0, 1, 2], stops=[l-1, h-1, len(ids)-1],
                    causal=[True]*3, border=[True]*3,
                    trace=[{}, {}, {'body12': [0.8, 0.1, 0.2]}],
                    next=[dict(t=t, rank=1, token=ids[t], top=ids[t]) for t in range(l, h)])
        meta['refs'].append(dict(label=[l, h], raw=tag[0], code=tag[1],
                                 block=[text.index('Support'), len(text)]))
        rows.append(dict(doc='fake', doi='example', code=tag[1], index=i, origin=i-4,
                         first=True, alone=i == 4, primary=i == 4, repeat=i == 4,
                         visible=[True]*3, available=True, pool=3, answer=i-4,
                         ranks={'end_body12': 1 if i == 4 else 3},
                         hit={'end_body12': i == 4, 'name_body12': False, 'literal': False,
                              'pre_body12': i == 4, 'near': False}))
    annotate(rows, spans, meta, text, native, Char())
    a, b = rows
    assert a['alias'] and not b['alias'] and b['number_cue']
    assert a['prior_heads'] == [2] and a['prior_nondef'] == [3] and a['multiple']
    assert a['window_nondef'] == [3] and b['window_nondef'] == []
    assert digits(rows)['top1_shared_piece'] == 2
    groups = collisions(rows, spans, ['body12'], 1e-8)
    assert groups[0]['cap'] == groups[0]['hits']['body12'] == 1
    sc = SimpleNamespace(STATE=['body12'], TEXT=['near'], summarize=lambda _: dict(primary=dict(
        articles=1, n=1, in_pool=1, macro=dict(near=0, pre_body12=1), hits=dict(near=0, pre_body12=1))))
    assert report(rows, groups, sc)['strata']['primary_clean']['n'] == 0
    b['visible'][1] = False
    assert stages(rows, sc.STATE)['end']['common']['n'] == 1
    spans[-1]['trace'][2]['body12'][0] = .01
    try:
        collisions(rows, spans, sc.STATE, 1e-8)
    except AssertionError:
        pass
    else:
        raise AssertionError('inconsistent end scores not detected')
    print('selftest ok')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kind', choices=['dev', 'test', 'selftest'])
    parser.add_argument('action', nargs='?', choices=['write', 'check'])
    args = parser.parse_args()
    if args.kind == 'selftest' and not args.action:
        selftest()
    elif args.kind != 'selftest' and args.action:
        run(args.kind, args.action)
    else:
        parser.error('expected dev|test write|check or selftest')
