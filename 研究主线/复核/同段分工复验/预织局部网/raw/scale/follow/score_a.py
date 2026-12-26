"""Independent reference scoring for follow A. Import only after sealing blind proposals.

score(p, root, blind, m, write) operates on one model. No model or training code.
Rows keep every scheduled reference, with invalid predictions counted as misses.
"""
from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import json
import math
import re

import numpy as np


OLD = ('word', 'near', 'early', 'strong', 'match', 'cross', 'row', 'tree')
TEXT = OLD + ('anchor', 'native')
STATE = ('a12', 'endatt', 'tree12', 'treeend', 'native12', 'nativeend')
ALL = TEXT + STATE
MAIN = 'nativeend'
EPS = 1e-8
MODE = 'base_table_first'
NUMBER = re.compile(r'(?<![\w.−+\-])(?:[+−-])?[0-9]+\.[0-9]{2,}(?!\w|[.][0-9])')


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def tokenizer(m):
    # Match corpus.folder without acquiring all four tokenizers or importing workers.
    from tokenizers import Tokenizer
    pin = read(Path(__file__).resolve().parents[3]/'seal.json')['pins']['models'][m]
    folder = Path.home()/'.cache/huggingface/hub' if m == 'dec' else Path('D:/model/OpenO1')
    path = folder/pin['snapshot']/'tokenizer.json'
    assert sha(path) == pin['tokenizer']
    tk = Tokenizer.from_file(str(path))
    tk.no_padding()
    tk.no_truncation()
    return tk, pin['tokenizer']


def stats(units, infer=False):
    """A unit is a reference or an entire group. Equal DOI weights within each metric."""
    by = defaultdict(list)
    for u in units:
        assert set(u['hit']) == set(ALL)
        by[u['doi']].append(u['hit'])
    n = len(by)
    out = dict(n=len(units), papers=n, macro={}, hits={}, best=None, gap=None,
               vs_max=None, meets=False)
    if not n:
        return out
    a = np.array([[sum(bool(hit[k]) for hit in by[doi]) for k in ALL]
                  for doi in sorted(by)], dtype=np.int64)
    out['hits'] = dict(zip(ALL, a.sum(axis=0).tolist()))
    a = a / np.array([len(by[doi]) for doi in sorted(by)])[:, None]
    macro = out['macro'] = {k: float(a[:, j].mean()) for j, k in enumerate(ALL)}
    best = out['best'] = max(TEXT, key=macro.get)
    out['gap'] = macro[MAIN]-macro[best]
    out['best_old'] = max(OLD, key=macro.get)
    out['by_method'] = {k: dict(
        gain=sum(bool(r['hit'][MAIN] and not r['hit'][k]) for r in units),
        lost=sum(bool(r['hit'][k] and not r['hit'][MAIN]) for r in units),
        gap=macro[MAIN]-macro[k]) for k in ALL if k != MAIN}
    if not infer:
        return out
    out['by_doi'] = {doi: dict(n=len(by[doi]), macro=dict(zip(ALL, a[i].tolist())))
                     for i, doi in enumerate(sorted(by))}
    if n < 5:
        return out
    # Reuse the same paired DOI draws for every method, every rival and both maxima.
    draw = np.random.default_rng(241224).integers(n, size=(20000, n))
    boots = np.empty((len(ALL), len(draw)))
    for j in range(len(ALL)):
        boots[j] = a[:, j][draw].mean(axis=1)
    def ci(x):
        return np.quantile(x, [.025, .975]).tolist()
    def paired(key, rival):
        j, k = ALL.index(key), ALL.index(rival)
        gap = a[:, j]-a[:, k]
        return dict(gap=float(gap.mean()), win=int((gap > 0).sum()),
                    loss=int((gap < 0).sum()), tie=int((gap == 0).sum()),
                    ci=ci(boots[j]-boots[k]))
    out['paired'] = {key+'-'+rival: paired(key, rival) for key, rival in (
        ('tree12', 'tree'), ('treeend', 'tree'), ('anchor', 'tree'),
        ('native', 'anchor'), ('native12', 'native'), ('nativeend', 'native'),
        ('nativeend', 'native12'), ('nativeend', 'treeend'))}
    out['comparisons'] = {}
    for key in STATE:
        b = boots[ALL.index(key)]
        out['comparisons'][key] = dict(
            vs_old=ci(b-boots[:len(OLD)].max(axis=0)),
            vs_max=ci(b-boots[:len(TEXT)].max(axis=0)))
    out['vs_max'] = out['comparisons'][MAIN]['vs_max']
    out['meets'] = bool(n >= 20 and out['gap'] > 0 and out['vs_max'][0] > 0)
    return out


def first_reason(checks):
    return next((k for k, ok in checks.items() if not ok), None)


def native_spans(s, spans, native, tk):
    ids, off = native['ids'], native['offsets']
    enc = tk.encode(s, add_special_tokens=False)
    assert enc.ids == ids and enc.offsets == [tuple(x) for x in off]
    nums = [i for i, v in enumerate(spans) if v[2] == 'num']
    assert [v.span() for v in NUMBER.finditer(s)] == [tuple(spans[i][:2]) for i in nums]
    values, prefixes, border, dots, pieces = {}, {}, {}, {}, {}
    for i in nums:
        lo, hi, _, u, v, norm = spans[i]
        assert 0 <= u <= v < len(ids)
        values[i] = s[lo:hi]
        assert values[i].replace('−', '-') == norm
        pos = s.index('.', lo, hi)+1
        prefixes[i] = s[lo:pos]
        border[i] = off[u][0] == lo and off[v][1] == hi
        dots[i] = next((t for t in range(u, v+1) if off[t][0] == pos and off[t][1] <= hi
                        and re.fullmatch('[0-9]+', s[slice(*off[t])])), None)
        if dots[i] is not None:
            pieces[i] = ids[dots[i]]
    return nums, values, prefixes, border, dots, pieces


def top_pool(pool, pieces, t, z, times, voc):
    if not pool:
        return [], {}
    assert t is not None and t > 0
    logits = {k: float(z[times[t-1], voc[pieces[k]]]) for k in pool}
    assert all(math.isfinite(x) for x in logits.values())
    mx = max(logits.values())
    return [k for k in pool if mx-logits[k] <= EPS], logits


def validate(q, t, top, pool, variants, prior):
    if q is None:
        return
    assert top and q['t'] == t and q['top'] == top and q['prior'] == prior
    assert q['n'] == len(pool) and q['nids'] == variants
    assert set(q['picks']) == set(ALL)
    assert all(x is None or (type(x) is int and x in top) for x in q['picks'].values())
    if q['mode'] == 'pre':
        assert type(q['has_anchor']) is bool


def table_like(s, at):
    start = s.rfind('\n', 0, at)+1
    return '\t' in s[start:at] or '\t' in s[:max(0, start-1)].rsplit('\n', 1)[-1]


def evaluate(q, checks, i):
    why = first_reason(checks)
    picks = q['picks'] if q else {k: None for k in ALL}
    return dict(why=why, valid=why is None, failed=[k for k, v in checks.items() if not v],
                picks=picks, hit={k: why is None and picks[k] == i for k in ALL})


def window(name, doc, pick, s, spans, native, proposals, arrays, tk):
    """Rebuild both blind pools from the numeric scan, then join reference addresses."""
    ids, off = native['ids'], native['offsets']
    start, stop = pick['bounds']
    assert stop-start == len(s)
    nums, values, prefixes, border, dots, pieces = native_spans(s, spans, native, tk)
    labels = {tuple(spans[i][:2]): i for i in nums}
    trace = {(q['j'], q['mode']): q for q in proposals}
    assert len(trace) == len(proposals)
    times = {int(t): i for i, t in enumerate(arrays['T'])}
    voc = {int(w): i for i, w in enumerate(arrays['vocab'])}
    z = arrays['z']
    edges = sorted(pick['edges'], key=lambda e: e['dst'])
    targets = {labels[tuple(e['dst'])]: e for e in edges}
    assert len(targets) == len(edges)
    count = Counter()
    rows = []
    group_history = defaultdict(list)
    remaining = set(trace)
    for jj, j in enumerate(nums):
        a, b, _, u, v, _ = spans[j]
        t = dots[j]
        earlier = [i for i in nums[:jj] if spans[i][4] < u]
        repeats = [i for i in earlier if values[i] == values[j]]
        pool = [i for i in earlier if i in pieces and prefixes[i] == prefixes[j]] if t is not None else []
        variants = len({pieces[k] for k in pool})
        top, logits = top_pool(pool, pieces, t, z, times, voc)
        q, end = (trace.get((j, mode)) for mode in ('pre', 'end'))
        prior = earlier[-1] if earlier else None
        validate(q, t, top, pool, variants, prior)
        validate(end, v, repeats, repeats, int(bool(repeats)), prior)
        remaining.discard((j, 'pre'))
        remaining.discard((j, 'end'))
        count.update(dict(numbers=1, no_earlier=int(not earlier), no_dot=int(t is None),
                          no_pool=int(t is not None and not pool), pre_pool=int(bool(top)),
                          pre_proposed=int(q is not None), pre_missing=int(bool(top) and q is None),
                          end_pool=int(bool(repeats)), end_proposed=int(end is not None),
                          end_missing=int(bool(repeats) and end is None)))
        if j not in targets:
            continue
        e = targets[j]
        assert e['orientation'] == 'table_first' and e['kind'] == 'num'
        i = labels[tuple(e['src'])]
        assert i in earlier and spans[i][-1] == spans[j][-1] == e['key']
        prev = group_history[tuple(e['group'])]
        checks = dict(boundary=border[i] and border[j], different_literal=values[i] == values[j])
        prefix = t is not None and tk.encode(s[:off[t][0]], add_special_tokens=False).ids == ids[:t]
        pre = evaluate(q, dict(checks, piece=i in pieces and j in pieces and pieces[i] == pieces[j],
                               prefix=prefix, no_candidate=q is not None), i)
        post = evaluate(end, dict(checks,
                        end=tk.encode(s[:b], add_special_tokens=False).ids == ids[:v+1],
                        no_candidate=end is not None), i)
        post.update(t=v, top=repeats, multi=len(repeats) >= 2)
        if pre['valid']:
            assert i in pool
        if post['valid']:
            assert i in repeats
        pos = earlier.index(i)
        copy = pos > 0 and values[earlier[pos-1]] == values[earlier[-1]]
        target_table = table_like(s, a)
        opposite = table_like(s, spans[i][0]) != target_table
        layout = sum(table_like(s, spans[k][0]) != target_table for k in top)
        if q and i in top and len(top) >= 2:
            ix = top.index(i)
            assert bool(q['copied'][ix]) == copy and bool(q['cross'][ix]) == opposite
        competitive = pre['valid'] and len(top) >= 2 and variants >= 2
        if pre['why']:
            reason = pre['why']
        elif len(top) < 2:
            reason = 'single_address'
        elif variants < 2:
            reason = 'single_piece'
        else:
            reason = None
        assert competitive == (reason is None)
        addr = lambda k: [x+start for x in spans[k][:2]]
        row = dict(doc=name, doi=doc['doi'], h=pick['hash'], group=e['group'], cell=e['cell'],
                   i=i, j=j, src=e['src'], dst=e['dst'], full_src=addr(i), full_dst=addr(j),
                   value=values[j], src_value=values[i], first=not prev, order=len(prev),
                   prior_in_group=prev[-1]['j'] if prev else None,
                   same_col=prev[-1]['cell'][1] == e['cell'][1] if prev else None,
                   same_row=prev[-1]['cell'][0] == e['cell'][0] if prev else None,
                   same_piece=(pieces[j] == pieces[prev[-1]['j']] if prev and j in pieces
                               and prev[-1]['j'] in pieces else None),
                   primary=competitive, competitive=competitive, excluded=reason,
                   has_anchor=q['has_anchor'] if q else None, t=t, src_t=dots[i],
                   piece=pieces.get(j), src_piece=pieces.get(i), no_dot=t is None,
                   vocab_top=t is not None and ids[t] == native['best'][t-1],
                   true_rank=native['rank'][t-1] if t is not None else None,
                   true_logp=native['logp'][t-1] if t is not None else None,
                   pred_id=native['best'][t-1] if t is not None else None,
                   pool=pool, n=len(pool), variants=variants, top=top, best=len(top),
                   top_ids=sorted({pieces[k] for k in top}),
                   candidate_z=[logits[k] for k in pool], correct_top=i in top,
                   multi=len(repeats) >= 2, once=len(repeats) == 1, copy=copy,
                   opposite=opposite, overlap=layout, one_layout=layout == 1,
                   end=post, **pre)
        rows.append(row)
        prev.append(row)
    assert not remaining and len(rows) == len(edges)
    # Candidate ids, predictions and truth use the same address index throughout a window.
    addresses = [dict(index=i, full=[x+start for x in spans[i][:2]], tokens=spans[i][3:5],
                      value=values[i], piece=pieces.get(i)) for i in nums]
    return rows, dict(bounds=pick['bounds'], scan=dict(count), addresses=addresses)


def group_units(rows, *, complete=False, post=False):
    by = defaultdict(list)
    for r in rows:
        by[r['doi'], *r['group']].append(r)
    groups = []
    for key, seq in sorted(by.items()):
        seq.sort(key=lambda r: r['full_dst'])
        eligible = [r for r in seq if r['primary']]
        chosen = seq if complete else eligible
        if not chosen:
            continue
        assert len({r['h'] for r in seq}) == 1
        def prediction(r):
            return r['end'] if post else r
        exact = {k: all(prediction(r)['hit'][k] for r in chosen) for k in ALL}
        pieces = {r['piece'] for r in chosen if r['piece'] is not None}
        groups.append(dict(doi=key[0], doc=seq[0]['doc'], h=seq[0]['h'], group=list(key[1:]),
                           scheduled=len(seq), competitive=len(eligible), n=len(chosen),
                           members=[r['j'] for r in chosen], cells=[r['cell'] for r in chosen],
                           missing=[r['j'] for r in seq if not r['primary']],
                           first_retained=seq[0]['primary'],
                           same_col=len({r['cell'][1] for r in chosen}) == 1,
                           same_row=len({r['cell'][0] for r in chosen}) == 1,
                           different_pieces=len(pieces) > 1,
                           different_variants=any(r['variants'] >= 2 for r in chosen),
                           all_correct_top=all(r['correct_top'] for r in chosen),
                           all_vocab_top=all(r['vocab_top'] for r in chosen), hit=exact))
    return groups


def diagnostics(rows, groups):
    main = [r for r in rows if r['primary']]
    valid = [r for r in rows if r['valid']]
    multi = [g for g in groups if g['n'] >= 2]
    full = group_units(rows, complete=True)
    end = [dict(doi=r['doi'], **r['end']) for r in rows]
    points = dict(scheduled=rows, valid=valid,
                  one_address=[r for r in valid if r['best'] == 1],
                  one_piece=[r for r in valid if r['variants'] == 1],
                  valid_first=[r for r in valid if r['first']],
                  first=[r for r in main if r['first']],
                  later=[r for r in main if not r['first']],
                  correct_top=[r for r in main if r['correct_top']],
                  wrong_top=[r for r in main if not r['correct_top']],
                  vocab_top=[r for r in main if r['vocab_top']],
                  single_winning_id=[r for r in main if len(r['top_ids']) == 1],
                  tied_ids=[r for r in main if len(r['top_ids']) > 1],
                  copied=[r for r in main if r['copy']],
                  noncopy=[r for r in main if not r['copy']],
                  unique=[r for r in main if r['once']],
                  many_opp=[r for r in main if r['opposite'] and r['overlap'] >= 2],
                  hard=[r for r in main if r['opposite'] and r['overlap'] >= 2 and not r['copy']],
                  one_layout=[r for r in main if r['one_layout']],
                  anchor=[r for r in main if r['has_anchor']],
                  no_anchor=[r for r in main if not r['has_anchor']])
    for k in ('same_col', 'same_row', 'same_piece'):
        for b in (True, False):
            points[k if b else 'different_'+k[5:]] = [r for r in main if r[k] is b]
    gs = dict(single=[g for g in groups if g['n'] == 1],
              reduced_to_one=[g for g in groups if g['n'] == 1 and g['scheduled'] >= 2],
              complete_all=full, complete_multi=[g for g in full if g['n'] >= 2],
              complete_main=[g for g in full if g['competitive'] >= 2],
              all_correct_top=[g for g in multi if g['all_correct_top']],
              all_vocab_top=[g for g in multi if g['all_vocab_top']])
    for k in ('same_col', 'same_row', 'different_pieces', 'first_retained'):
        for b in (True, False):
            gs[k if b else 'not_'+k] = [g for g in multi if g[k] is b]
    post = dict(scheduled=end, valid=[r for r in end if r['valid']],
                multi=[r for r in end if r['valid'] and r['multi']],
                main=[r for r, e in zip(end, rows, strict=True) if e['primary']],
                main_group=[g for g in group_units(rows, post=True) if g['n'] >= 2])
    return dict(point={k: stats(x) for k, x in points.items()},
                group={k: stats(x) for k, x in gs.items()},
                end={k: stats(x) for k, x in post.items()},
                exclusions=dict(Counter(r['excluded'] for r in rows if not r['primary'])),
                pre_failures=dict(Counter(r['why'] for r in rows if not r['valid'])),
                end_failures=dict(Counter(r['why'] for r in end if not r['valid'])),
                failures_overlap=dict(Counter(k for r in rows for k in r['failed'])),
                abstain={k: sum(r['picks'][k] is None for r in main) for k in ALL})


def summarize(rows, windows):
    groups = group_units(rows)
    primary = [r for r in rows if r['primary']]
    joint = [g for g in groups if g['n'] >= 2]
    scan = Counter()
    for win in windows.values():
        scan.update(win['scan'])
    point = stats(primary, infer=True)
    group = stats(joint, infer=True)
    # Coverage includes the separate post-value diagnostic. Never let a post-value
    # failure change the early cohort. Control methods may abstain on individual rows.
    coverage = bool(windows and not scan['pre_missing'] and not scan['end_missing'])
    grouped = {(g['h'], j) for g in joint for j in g['members']}
    for metric, unit in ((point, primary),
                         (group, [r for r in primary if (r['h'], r['j']) in grouped])):
        metric['control_available'] = any(r['picks'][k] is not None for r in unit for k in TEXT)
        metric['meets'] = bool(metric['meets'] and metric['control_available'])
    summary = dict(point=point, group=group, scan=dict(scan), coverage=coverage,
                   diagnostic=diagnostics(rows, groups),
                   meets=bool(point['meets'] and group['meets']))
    return summary, groups


def compact(s):
    return {k: s[k] for k in ('n', 'papers', 'macro', 'hits', 'best', 'gap', 'vs_max',
                              'control_available', 'meets')}


def score(p, root, blind, m, write):
    """Score one verified blind directory. Only the caller can combine the two models."""
    if not __debug__:
        raise RuntimeError('assertions required')
    assert m in ('qwen', 'dec') and type(write) is bool
    dest = p/(m+'_a.json')
    if write and dest.exists():
        raise FileExistsError(dest)
    inv = read(p/'input.json')
    assert inv['graph'] == sha(p/'private.json')
    docs = read(p/'private.json')
    tk, token_hash = tokenizer(m)
    rows = []
    windows = {}
    for name, doc in docs.items():
        assert set(doc['picks']) <= {MODE}
        if not doc['picks']:
            continue
        pick = doc['picks'][MODE]
        h = pick['hash']
        assert h not in windows
        path = p/'text'/(h+'.txt')
        assert sha(path) == h
        text = path.read_bytes().decode()
        run = root/'runs_hold'/m/h
        directory = root/'reads_hold'/m/h
        meta = read(directory/'read.json')
        assert meta['sha'] == sha(directory/'read.npz')
        native = read(run/'output.json')
        assert len(native['ids']) == pick['tokens'][m] <= 2048
        proposed = blind/(h+'.json')
        with np.load(directory/'read.npz', allow_pickle=False) as data:
            unit, info = window(name, doc, pick, text, meta['spans'], native, read(proposed), data, tk)
        info.update(doc=name, doi=doc['doi'], blind=sha(proposed), output=sha(run/'output.json'),
                    read=sha(directory/'read.json'), npz=meta['sha'])
        windows[h] = info
        rows.extend(unit)
    assert sorted(windows) == inv['order']
    assert len(rows) == inv['counts'].get(MODE+'_n', 0)
    assert len({(r['doi'], tuple(r['full_dst'])) for r in rows}) == len(rows)
    summary, groups = summarize(rows, windows)
    result = dict(model=m, source=sha(Path(__file__)), graph=inv['graph'], input=sha(p/'input.json'),
                  tokenizer=token_hash, methods=list(ALL), controls=list(TEXT), main=MAIN,
                  units=[
                      '所有参考位置保留在 rows。src、dst 为窗内字符地址，full_src、full_dst 为全文字符地址，左闭右开。',
                      'group 为全文段号和表标识，cell 是 XML 行列号，均从 0 计。i 和 j 指 windows 中的编号，tokens 两端均含。',
                      'first 指该组窗内最早参考项。same_col、same_row、same_piece 相对于同组前一参考项，包括未收项。',
                      'primary 沿用候选最高词号容差 1e-8，最高至少两址，原池至少两词号。弃权和错误地址都不命中。',
                      'group 仅含至少两个主检项的组，要求这些项全对。complete_multi 纳入窗内所有至少两项组，'
                      '把未通过早期对齐或无候选的项计错，单一候选等有效项照常计分。',
                      'vocab_top 是全词表首选命中，correct_top 是正确地址进入候选最高集合。end 是已见整值的独立诊断。',
                      'scan 仅涵盖符合冻结正则的数字。其他未成形小数无法从既有提议推断自主触发率。',
                      '按 DOI 等权，主对照为旧八法及 anchor、native。种子 241224，配对重采样 20000 次，每次重新取最强对照。',
                      'meets 仅为当前模型的两指标结论。每项均须至少 20 篇且 95% 区间下界严格为正。'
                  ], summary=summary, meets=summary['meets'], windows=windows, rows=rows, groups=groups)
    if write:
        payload = json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode()
        with dest.open('xb') as f:
            f.write(payload)
    assert read(dest) == result
    return dict(score=sha(dest), meets=summary['meets'], point=compact(summary['point']),
                group=compact(summary['group']))
