"""主窗早期地址的一次性敏感性复核。仅在原评分封存后运行，原分数不改写。"""
from collections import Counter, defaultdict
from pathlib import Path
import math
import re
import sys

import numpy as np

EPS = 1e-8
FIXED = ('strong', 'match', 'cross', 'row')
BASE = ('base_prose_first', 'base_table_first')
HERE = Path(__file__).resolve().parent


def pools(pool, pieces, logits, logz):
    """Pieces maps earlier span indices to token IDs. Never normalize over candidates."""
    if not pool:
        return [], []
    assert set(logits) == {pieces[k] for k in pool} and math.isfinite(logz)
    assert all(math.isfinite(z) for z in logits.values())
    high = max(logits.values())
    assert high <= logz + .003
    # exp(high-logz)-exp(z-logz), evaluated without cancellation near a tie.
    pmax = math.exp(high - logz)
    raw = [k for k in pool if high - logits[pieces[k]] <= EPS]
    prob = [k for k in pool if -pmax * math.expm1(logits[pieces[k]] - high) <= EPS]
    return raw, prob


def classify(pool, top, pieces):
    available = {pieces[k] for k in pool}
    counts = Counter(pieces[k] for k in top)
    assert set(top) <= set(pool) and bool(pool) == bool(top)
    multi = max(counts.values(), default=0) >= 2
    return dict(competitive=len(top) >= 2 and len(available) >= 2,
                tied_ids=len(counts) >= 2,
                tied_only_singletons=len(counts) >= 2 and not multi,
                multi_and_other_id=multi and len(available) >= 2,
                strict=multi and len(counts) == 1 and len(available) >= 2)


def choose(scores):
    """Integer components tie exactly, the final cosine ties within EPS. Omit address."""
    best = max(scores.values())
    legacy = max(scores, key=lambda k: (*scores[k], k))
    tied = [k for k, val in scores.items()
            if val[:-1] == best[:-1] and best[-1] - val[-1] <= EPS]
    assert legacy in tied
    return legacy, legacy if len(tied) == 1 else None


def corrected_rules(rk, s, spans, j, earlier, top, word, old):
    """Replay the four recorded lexicographic rules, then remove recency fallback."""
    scores = {key: {} for key in FIXED}
    l = spans[j][0]
    row, _, label, tab, *_ = rk.line(s, l)
    near = rk.before(s, l)
    history = [s[slice(*spans[k][:2])] for k in earlier]
    for i in top:
        a, b = spans[i][:2]
        _, _, head, st, *_ = rk.line(s, a)
        local = rk.before(s, a) + rk.after(s, b, l)
        suffix = s[b:l].split('\n', 1)[0][:115]
        window = rk.name(s[max(0, a-110):a] + ' ' + suffix[:70])
        long = len(rk.name_words(near) & rk.name_words(local))
        shared = len({w.lower() for w in near} & {w.lower() for w in local})
        lines = len(rk.name(label) & window) + len(rk.name(head) & rk.name(s[max(0, l-192):l]))
        match = rk.seqmatch(history[:earlier.index(i)], history)
        cross = int(st != tab)
        w = float(word[j, i])
        scores['strong'][i] = (long, shared, w)
        scores['match'][i] = (match, long, w)
        scores['cross'][i] = (cross, match, long, w)
        scores['row'][i] = (cross, lines, len(rk.name(row) & window), match, w)
    changed = {}
    for key, values in scores.items():
        legacy, changed[key] = choose(values)
        assert legacy == old[key], (j, key, legacy, old[key])
    return changed


def reason(border, literal, piece, prefix, proposed):
    for ok, why in ((border, 'boundary'), (literal, 'different_literal'),
                    (piece, 'piece'), (prefix, 'prefix'), (proposed, 'no_candidate')):
        if not ok:
            return why
    return 'valid'


def sample(rows, keys, text, corrected=False, *, article_ids):
    """Independent DOI macro and paired bootstrap. Excluded rows receive no hits."""
    by = defaultdict(list)
    for v in rows:
        by[v['doi']].append(v['corrected' if corrected else 'frozen'])
    articles = []
    for doi in sorted(by):
        hits = [sum(key in qs for qs in by[doi]) for key in keys]
        articles.append([article_ids[doi], len(by[doi]), *hits])
    out = dict(n=len(rows), papers=len(by), by_paper=articles, macro={}, hits={},
               best=None, vs_max=None, gap=None, meets=False)
    if not articles:
        return out
    mat = np.asarray(articles, dtype=np.int64)
    out['hits'] = dict(zip(keys, mat[:, 2:].sum(0).tolist()))
    a = {k: mat[:, col] / mat[:, 1] for col, k in enumerate(keys, 2)}
    out['macro'] = {k: float(y.mean()) for k, y in a.items()}
    best = out['best'] = max(text, key=out['macro'].get)
    out['gap'] = float((a['a12'] - a[best]).mean())
    if len(by) >= 5:
        v = np.random.default_rng(241224).integers(len(by), size=(20000, len(by)))
        delta = np.full(len(v), np.inf)
        for key in text:
            np.minimum(delta, (a['a12'] - a[key])[v].mean(1), out=delta)
        out['vs_max'] = np.quantile(delta, [.025, .975]).tolist()
        out['meets'] = len(by) >= 10 and out['vs_max'][0] > 0
    return out


def selfcheck():
    ids = {0: 1, 1: 1, 2: 2}
    z, p = pools([0, 1, 2], ids, {1: -20., 2: -21.}, 0.)
    assert z == [0, 1] and p == [0, 1, 2]
    assert classify(list(ids), z, ids)['strict'] and not classify(list(ids), p, ids)['strict']
    tied, _ = pools([1, 2], ids, {1: -2., 2: -2.}, 0.)
    flags = classify([1, 2], tied, ids)
    assert flags['competitive'] and flags['tied_only_singletons'] and not flags['strict']
    assert pools([], ids, {}, 0.) == ([], [])
    assert not classify([], [], ids)['competitive']
    assert choose({1: (2, .5), 3: (2, .5)}) == (3, None)
    assert choose({1: (2, .5), 3: (2, .5-EPS/2)}) == (1, None)
    assert choose({1: (2, .5), 3: (1, .5)}) == (1, 1)
    assert reason(True, True, True, True, False) == 'no_candidate'
    assert reason(False, True, True, True, False) == 'boundary'
    docs = {str(i): i for i in range(10)}
    rows = [dict(doi=d, frozen={'a12', 'row'}, corrected={'a12'}) for d in docs]
    keys = ['a12', 'row', 'near']
    assert sample(rows, keys, keys[1:], article_ids=docs)['vs_max'] == [0., 0.]
    assert sample(rows, keys, keys[1:], True, article_ids=docs)['meets']
    rows.append(dict(doi='0', frozen=set(), corrected=set()))
    x = sample(rows, keys, keys[1:], True, article_ids=docs)
    assert x['n'] == 11 and x['papers'] == 10 and x['macro']['a12'] == .95


def window(sc, rk, model, folder, inputs, tk, doi, group, pick, saved):
    """Read only a verified base window, rederive proposals and compare eligibility."""
    h = pick['hash']
    run = sc.ROOT/'runs_hold'/model/h
    read = sc.ROOT/'reads_hold'/model/h
    for path in (sc.file(h), run/'output.json', read/'read.json', read/'read.npz'):
        key = 'input.txt' if path == sc.file(h) else path.name
        assert sc.sha(path) == inputs[h][key]
    s = sc.file(h).read_bytes().decode()
    raw = sc.read(run/'output.json')
    spans = sc.read(read/'read.json')['spans']
    labels = {tuple(v[:2]): i for i, v in enumerate(spans)}
    ids, off = raw['ids'], raw['offsets']
    enc = tk.encode(s, add_special_tokens=False)
    assert ids == enc.ids and enc.offsets == [tuple(x) for x in off]
    proposals = [r for r in sc.read(folder/(h+'.json')) if r['mode'] == 'pre']
    trace = {r['j']: r for r in proposals}
    assert len(trace) == len(proposals)
    with np.load(read/'read.npz', allow_pickle=False) as buf:
        times = {int(v): n for n, v in enumerate(buf['T'])}
        voc = {int(v): n for n, v in enumerate(buf['vocab'])}
        z, word = buf['z'], buf['word']
    nums = [j for j, v in enumerate(spans) if v[2] == 'num']
    assert [m.span() for m in rk.PAT.finditer(s)] == [tuple(spans[j][:2]) for j in nums]
    values, starts, dots, borders = {}, {}, {}, {}
    for j in nums:
        a, b, _, c, d, _ = spans[j]
        dot = s.index('.', a, b) + 1
        starts[j], values[j] = s[a:dot], s[a:b]
        borders[j] = off[c][0] == a and off[d][1] == b
        dots[j] = next((k for k in range(c, d+1) if off[k][0] == dot and off[k][1] <= b
                        and re.fullmatch('[0-9]+', s[slice(*off[k])])), None)
    pieces = {j: ids[t] for j, t in dots.items() if t is not None}
    for edge in pick['edges']:
        i, j = (labels[tuple(edge[k])] for k in ('src', 'dst'))
        assert edge['orientation'] == group[5:]
        frozen = saved.pop((doi, group, j))
        assert (frozen['i'], frozen['h']) == (i, h)
        earlier = [k for k in nums if k < j and spans[k][4] < spans[j][3]]
        assert i in earlier
        t = dots[j]
        query = trace.get(j)
        pool = [k for k in earlier if k in pieces and starts[k] == starts[j]] if t is not None else []
        top, prob = [], []
        if pool:
            assert t > 0
            logits = {pieces[k]: float(z[times[t-1], voc[pieces[k]]]) for k in pool}
            top, prob = pools(pool, pieces, logits, raw['logz'][t-1])
        assert bool(top) == (query is not None)
        changed = {}
        if query is not None:
            assert (query['t'], query['top'], query['n']) == (t, top, len(pool))
            assert query['nids'] == len({pieces[k] for k in pool})
            assert set(query['picks']) == set(sc.ALL)
            assert all(k is None or k in top for k in query['picks'].values())
            changed = corrected_rules(rk, s, spans, j, earlier, top, word, query['picks'])
        flags = dict(boundaries=borders[i] and borders[j], literal=values[i] == values[j],
                     piece=t is not None and i in pieces and pieces[j] == pieces[i],
                     prefix=t is not None and tk.encode(s[:off[t][0]], add_special_tokens=False).ids == ids[:t])
        why = reason(*flags.values(), query is not None)
        assert why == frozen.get('why', 'valid')
        valid = why == 'valid'
        old, new = set(), set()
        if valid:
            assert i in pool and frozen['picks'] == query['picks']
            old = {k for k, v in query['picks'].items() if v == i}
            new = {k for k, v in {**query['picks'], **changed}.items() if v == i}
            assert old == {k for k in sc.ALL if frozen[k]} and new <= old
        zflags = classify(pool, top, pieces)
        pflags = classify(pool, prob, pieces)
        if valid:
            assert zflags['competitive'] == frozen['competitive']
        # Both strict pools must have identical addresses because only one winning ID survives.
        if pflags['strict'] and zflags['strict']:
            assert top == prob
        yield dict(doi=doi, why=why, valid=valid, flags=flags, empty=not top,
                   no_dot=t is None, no_match=t is not None and not pool,
                   logit=zflags, probability=pflags, different=top != prob,
                   abstain=[key for key, v in changed.items() if v is None],
                   frozen=old, corrected=new)


def summary(sc, rows, reference, article_ids):
    valid = [r for r in rows if r['valid']]
    def report(x, corrected=False):
        return sample(x, sc.ALL, sc.TEXT, corrected, article_ids=article_ids)
    def counts(x):
        out = dict(n=len(x), papers=len({r['doi'] for r in x}),
                   empty=sum(r['empty'] for r in x), no_dot=sum(r['no_dot'] for r in x),
                   no_match=sum(r['no_match'] for r in x), changed_pool=sum(r['different'] for r in x))
        for unit in ('logit', 'probability'):
            out[unit] = {k: sum(r[unit][k] for r in x) for k in classify([], [], {})}
        out['abstained'] = {k: sum(k in r['abstain'] for r in x) for k in FIXED}
        out['lost_hits'] = {k: sum(k in r['frozen'] - r['corrected'] for r in x) for k in FIXED}
        return out
    def both(x):
        return dict(counts=counts(x), original_rules=report(x), abstain_ties=report(x, True))
    def compare(v, ref):
        assert (v['n'], v['papers']) == (ref['n'], ref['papers'])
        if v['n']:
            assert v['best'] == ref['best'] and v['vs_max'] == ref['a12'].get('vs_max')
            for k in sc.ALL:
                assert v['macro'][k] == ref['macro'][k] and v['hits'][k] == ref['hits'][k]
    eligible = [r for r in rows if all(r['flags'].values())]
    assert len(eligible) == len(valid) + sum(r['why'] == 'no_candidate' for r in rows)
    groups = dict(all_scheduled=both(rows), eligible_including_empty=both(eligible), valid=both(valid),
                  original_main=both([r for r in valid if r['logit']['competitive']]),
                  strict_logit=both([r for r in valid if r['logit']['strict']]))
    compare(groups['valid']['original_rules'], reference['all'])
    compare(groups['original_main']['original_rules'], reference['competitive'])
    why = Counter(r['why'] for r in rows if not r['valid'])
    assert dict(why) == reference['excluded']
    strict = [r for r in valid if r['probability']['strict']]
    assert not any(r['different'] for r in strict), 'Strict probability pool changed, cannot reuse predictions'
    groups['strict_probability'] = both(strict)
    return dict(groups=groups, exclusions=dict(why),
                failed_checks={k: sum(not r['flags'][k] for r in rows)
                               for k in ('boundaries', 'literal', 'piece', 'prefix')},
                empty_by_reason=dict(Counter(r['why'] for r in rows if r['empty'])))


def audit(sc, rk, model, docs, article_ids, scores):
    folder = sc.verify(model)
    inputs = sc.read(folder/'start.json')['inputs']['test']
    path = sc.P/(model+'.json')
    frozen = sc.read(path)
    assert scores['score'] == sc.sha(path) and scores['summary'] == frozen['summary']
    assert frozen['source'] == sc.sha(HERE/'test_scores.py')
    assert frozen['blind'] == sc.sha(folder/'done.json') and frozen['graph'] == sc.sha(sc.P/'private.json')
    tokenfile = sc.folder_for(model)/'tokenizer.json'
    assert sc.sha(tokenfile) == sc.MODELS[model]['tokenizer']
    tk = sc.Tokenizer.from_file(str(tokenfile))
    tk.no_padding()
    tk.no_truncation()
    scheduled = [r for r in frozen['rows'] + frozen['miss'] if r['stage'] == 'pre' and r['group'] in BASE]
    saved = {(r['doi'], r['group'], r['j']): r for r in scheduled}
    assert len(saved) == len(scheduled)
    out = {}
    counts = sc.project()['counts']
    for group in BASE:
        rows = []
        for doc in docs.values():
            if group in doc['picks']:
                rows.extend(window(sc, rk, model, folder, inputs, tk, doc['doi'], group, doc['picks'][group], saved))
        assert len(rows) == counts[group+'_n']
        out[group] = summary(sc, rows, frozen['summary'][group+'_pre'], article_ids)
    assert not saved
    return dict(score=sc.sha(path), blind=frozen['blind'], groups=out)


def main(write):
    selfcheck()
    dest = HERE/'sensitivity.json'
    if write and dest.exists():
        raise FileExistsError(dest)
    import test_scores as sc
    import ranker as rk
    assert EPS == rk.EPS and sc.A == HERE
    sc.checkpins()
    sc.project()
    docs = sc.read(sc.P/'private.json')
    article_ids = {doi: i for i, doi in enumerate(sorted({d['doi'] for d in docs.values()}))}
    summary_path = sc.P/'summary.json'
    scores = sc.read(summary_path)['results']
    results = {m: audit(sc, rk, m, docs, article_ids, scores[m]) for m in sc.Q}
    data = dict(program=sc.sha(Path(__file__)), input=sc.sha(summary_path),
                pins=sc.sha(HERE/'features.json'), project=sc.sha(sc.P/'input.json'),
                by_paper_columns=['doi_index', 'targets', *sc.ALL], text=sc.TEXT,
                notes=[
                    '仅主窗早期目标。按原图全部 DOI 排序从 0 编号。每篇各法列为命中数，macro 对各篇命中率等权。',
                    'all_scheduled 将所有不合格项及空提议按未命中计。eligible_including_empty 只放回通过四项资格检查的空提议。failed_checks 可重叠。',
                    'original_main 沿用原判定。strict 要求最高词号唯一、该词至少两址且原池另有词号。multi_and_other_id 允许异词并列。',
                    'logit 为原重投影 z。probability 由 exp(z-logz) 近似，logz 来自原前向全词表。未保存所有候选的原生单精度分值，绝对容差均为 1e-8。',
                    '严格概率组只用候选池未变的封存预测。对异词并列只计数。四条规则去掉末位地址，前面整数相同且余弦距最高值不超过容差时弃权。',
                    'vs_max 为第12层减当次最优文字法，按 DOI 配对抽样 20000 次，种子 241224，百分位 2.5 和 97.5。少于 5 篇不算区间。',
                    'meets 只表示该子组达到 10 篇且区间下限大于 0。原判据看两模型正文先 original_main.original_rules。其余均为事后诊断。',
                    '该核算限预定目标，无法估计未成合法小数时的触发率。'
                ], results=results)
    if write:
        sc.put(dest, data)
    assert sc.read(dest) == data
    print(dest, sc.sha(dest), flush=True)


if __name__ == '__main__':
    assert __debug__ and sys.argv[1:] in (['write'], ['check'])
    main(sys.argv[1] == 'write')
