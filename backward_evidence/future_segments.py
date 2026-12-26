"""D1 事后分层分析。仅使用标准库，流读本地原始记录，不执行原求解器或计时。

python -B future_segments.py --write  写出统计
python -B future_segments.py          从头复核统计
"""
from collections import Counter, defaultdict
from hashlib import sha256, file_digest
from itertools import zip_longest
from pathlib import Path
from statistics import median
import json
import math
import random
import sys
import tempfile
import zipfile
import zlib

ROOT = Path(__file__).resolve().parent
CACHE = Path(tempfile.gettempdir()) / 'openo1-proofext-181233-ba19'
TOKEN = (Path.home() / '.cache/huggingface/hub/models--Mapika--decider-0.8b/snapshots'
         / '1ea54127d3bd52f6d753d9257b32a6380b873907' / 'tokenizer.json')
OUT = ROOT / 'future_segments.json'
TR = ROOT / 'future_confirm_trace.jsonl'
SOURCE = CACHE / 'OWA-depth-1-meta-test.jsonl'
RESOURCES = ['future_confirm_resource.json', 'future_resume_resource1.json',
             'future_resume_resource2.json']
STAGES = ('0:1400', '1400:2200', '2200:2607')
BUCKETS = ('0', '1-4', '5-8', '9-11', '12-14')
METRICS = ('contexts', 'closure_lanes', 'closure_steps', 'all_lanes', 'all_steps')
JOINT = ['union', 'reduced', 'cone']
REPS = 2000


def load(name):
    return json.loads((ROOT / name).read_text(encoding='utf8'))


def digest(path):
    with path.open('rb') as f:
        return file_digest(f, 'sha256').hexdigest()


def docs(path):
    with path.open('rb') as f:
        for line in f:
            yield json.loads(line)


def key(doc):
    return sha256(doc['theory'].encode('utf8')).hexdigest()


def stage(line):
    return STAGES[int(line >= 1400) + int(line >= 2200)]


def group(r):
    return BUCKETS[sum(r > n for n in (0, 4, 8, 11))]


def inputs(meta, protocol):
    """检查冻结文件和排除表。分词器仅按字节计算哈希。"""
    assert meta['lock'] == digest(ROOT / 'future_confirm_lock.json')
    assert meta['lock'] == 'edb0a63394e3230f529a1ceea994a56581b9bdb0fef25034028f638f5cc3d39d'
    assert meta['trace'] == '1974471205f36e5a378c7664f2dca8d4b822579b12903b3c8d2e22dcc1d93aab'
    assert meta['recovery'] == digest(ROOT / 'future_resume.py')
    for k, v in protocol['code'].items():
        assert digest(ROOT / (k + '.py')) == v, k
    assert digest(TOKEN) == protocol['tok']
    assert (protocol['reps'], protocol['seed']) == (5, 2166607)
    assert protocol['solvers'] == ['separate'] + JOINT and protocol['raw'] == JOINT
    arc = protocol['archive']
    directory = CACHE / 'directory.bin'
    assert digest(directory) == arc['central']
    with zipfile.ZipFile(directory) as z:
        f = z.getinfo('proofwriter-dataset-V2020.12.3/' + protocol['member'])
        assert f.filename == meta['input']['path'] and f.compress_type == 8
        assert f.file_size == protocol['bytes'] == meta['input']['bytes'] == SOURCE.stat().st_size
        assert f.compress_size == protocol['compressed'] == meta['input']['compressed_size']
        assert hex(f.CRC) == protocol['crc'] == meta['input']['crc32']
        assert arc['size'] - directory.stat().st_size + f.header_offset == meta['input']['zip_offset']
    excluded = set()
    for name, h in arc['old'].items():
        assert digest(CACHE / name) == h
        excluded.update(key(x) for x in docs(CACHE / name))
    for name, h in protocol['past'].items():
        assert digest(ROOT / name) == h
        excluded.update(x['hash'] for x in docs(ROOT / name))
    assert len(excluded) == meta['prior_count']
    return excluded


def resources():
    out = {}
    for s, name, exitcode in zip(STAGES, RESOURCES, [1, 1, 0]):
        data = load(name)
        assert data['exit'] == exitcode and data['samples']
        assert data['command'] == (['future_confirm.py', 'run'] if s == STAGES[0] else ['future_resume.py'])
        minima = min(x['ram_available_mib'] for x in data['samples'])
        peak = max(x['rss_mib'] for x in data['samples'])
        assert (minima, peak) == (data['max_sampled']['min_ram_available_mib'], data['max_sampled']['rss_mib'])
        assert all('affinity' not in k for x in data['samples'] for k in x)
        out[s] = dict(file=name, sha256=digest(ROOT / name), exit=exitcode, samples=len(data['samples']),
                      duration_s=data['duration_s'], min_available_mib=minima, max_tree_rss_mib=peak,
                      cpu_pct_median=median([x['cpu_pct'] for x in data['samples']]))
    # 静态调用路径与运行期采样分开，不能推断三次运行的实际 CPU 编号。
    calls = {}
    for p, call in [('future_confirm.py', 'import confirm_fetch as prior'),
                    ('future_resume.py', 'import future_confirm as fc'),
                    ('confirm_fetch.py', 'from flipworld_audit import digest'),
                    ('flipworld_audit.py', 'P.cpu_affinity([P.cpu_affinity()[-1]])')]:
        lines = (ROOT / p).read_text(encoding='utf8').splitlines()
        calls[p] = dict(line=lines.index(call) + 1, code=call)
    return dict(resources=out, affinity_import_path=calls, recorded_cpu_ids=None)


def replay_time(z, rng, protocol, counters):
    for field, armset in [('timing', 'solvers'), ('raw', 'raw')]:
        order = protocol[armset].copy()
        for rep in range(protocol['reps']):
            rng.shuffle(order)
            counters['shuffles_replayed'] += 1
            if not rep:
                first = order.copy()
        if 'error' in z:
            counters['missing_order_error'] += 1
            continue
        run = z[field]
        ok = [arm for arm in first if arm not in run['caps']]
        assert ok == list(run['samples']) == list(run['ns']) == list(run['work'])
        assert [a for a in first if a not in ok] == list(run['caps'])
        counters['first_round_checked'] += 1
        counters['first_round_mixed_caps'] += int(bool(ok) and bool(run['caps']))
        counters['first_round_all_caps'] += int(not ok)
        for a in ok:
            sample = run['samples'][a]
            assert len(sample) == protocol['reps'] and all(type(x) is int and x > 0 for x in sample)
            assert median(sample) == run['ns'][a]
            counters[field + '_arm_medians'] += 1
            counters[field + '_samples'] += len(sample)
        for arm, reason in run['caps'].items():
            assert reason == ('dense lane cap' if arm == 'separate' else 'joint lane cap')
    if 'error' not in z:
        assert {k: v for k, v in z['timing']['caps'].items() if k in JOINT} == z['raw']['caps']
        assert not any(z['raw']['work'].values())


def check_doc(z, doc, split, protocol):
    chk = z['checker']
    n = len(z['edits'])
    assert z['id'] == chk['id'] == doc['id'] and z['split'] == chk['split'] == split
    assert chk['consistent'] and chk['n'] == n and 1 <= n <= 64
    for _, _, role, pos, tok, op in z['edits']:
        assert 0 <= pos <= len(doc['theory']) and tok >= 0
        assert role in ('fact', 'premise', 'head') and op in ('+', '-')
        if op == '-':
            assert doc['theory'][pos:pos+4] == ' not'
        else:
            assert split == 'all'
    r = chk['atoms']['free']
    assert 0 <= r <= 14 and n - r == chk['atoms']['singletons'] == z['symbolic_work']['single_forced']
    sizes = []
    for name in protocol['targets']:
        row = z['rows'][name]
        mask = row['keep']
        assert 0 <= mask < (1 << n) and all(0 < c < (1 << n) and mask & c for c in row['cuts'])
        sizes.append(mask.bit_count())
        if name in ('atoms', 'compatible', 'any'):
            record = chk[name]
            assert record['keep'] == mask and record['completions'] == 1 << record['free']
            assert record['cuts'] == len(row['cuts'])
    assert sorted(sizes) == sizes
    assert chk['given']['lower'] and chk['given']['upper'] and chk['one']['verified']
    vals = {}
    for a, w in z['timing']['work'].items():
        if a == 'separate':
            continue
        assert w['single_lanes'] == n + 1 and w['single_forced'] == n - r
        if r:
            assert w['worlds'] == 1 << r and 1 <= w['one_contexts'] <= w['contexts']
            assert w['contexts'] * (1 << r) == w['closure_lanes'] <= 300000
        else:
            assert not any(w.get(k, 0) for k in ('worlds', 'contexts', 'closure_lanes', 'closure_steps'))
        vals[a] = tuple(w.get(k, 0) for k in METRICS[:3]) + tuple(
            sum(v for k, v in w.items() if k.endswith(s)) for s in ('_lanes', '_steps'))
    return (r, z['timing']['ns'], z['raw']['ns'], vals)


def stream(meta, protocol, excluded):
    log = list(docs(ROOT / 'future_resume_log.jsonl'))
    assert [v['event'] for v in log] == ['start', 'resumed', 'start', 'resumed', 'finished']
    assert log[0]['trace'] == meta['initial_trace'] and log[2]['lines'] == meta['last_resume_rows']
    for j, n in [(0, 1400), (2, 2200)]:
        assert log[j]['lines'] == log[j+1]['rows'] == log[j+1]['line'] == n
        assert log[j]['script'] == meta['recovery']
    rng = random.Random(protocol['seed'])
    ch, sh, crc, seen = sha256(), sha256(), 0, set()
    total, replay = Counter(), Counter()
    programs = {'all': [], 'delete': []}
    by_seg = {k: {s: Counter() for s in STAGES} for k in programs}
    fail, caps, prefixes = [], [], {}
    with SOURCE.open('rb') as raw, TR.open('rb') as trace:
        for i, (src, row) in enumerate(zip_longest(raw, trace)):
            assert src and row and row.endswith(b'\n')
            ch.update(row)
            sh.update(src)
            crc = zlib.crc32(src, crc)
            doc, obj = json.loads(src), json.loads(row)
            h = key(doc)
            assert h not in seen and h not in excluded and doc['theory'] and doc['questions']
            seen.add(h)
            assert (i, h, doc['id']) == (obj['line'], obj['hash'], obj['id']) and 'error' not in obj
            scopes = obj['scopes']
            total.update(read=1, questions=len(doc['questions']))
            assert list(scopes) == [k for k in ('delete', 'all') if k in scopes]
            for k in ('delete', 'all'):
                ct = by_seg[k][stage(i)]
                ct['source'] += 1
                if k not in scopes:
                    ct['no_edits'] += 1
                    continue
                z = scopes[k]
                ct.update(eligible=1, questions=len(doc['questions']))
                replay_time(z, rng, protocol, replay)
                if 'error' in z:
                    kind, reason, tb = z['error']
                    assert k == 'all'
                    if kind == 'ValueError':
                        assert 'future_verify.py' in tb and 'in exhaustive' in tb
                        assert reason in [str(('explicit residual domain too large', 'atoms', n)) for n in (15, 16, 17)]
                        ct['oracle_r' + reason[-3:-1]] += 1
                    else:
                        assert kind == 'Limit' and reason == 'one_fact_dense_cap' and 'continuation_one.py' in tb
                        ct['one_fact_dense_cap'] += 1
                    ct['failed'] += 1
                    fail.append(dict(index=i, id=obj['id'], reason=reason))
                    continue
                if k == 'all':
                    assert [t for t in z['edits'] if t[-1] == '-'] == scopes.get('delete', {}).get('edits', [])
                r, ns, raw_ns, work = check_doc(z, doc, k, protocol)
                ct.update(finished=1, trace_edits=len(z['edits']), extra_texts=z['extra_texts'], distinct=z['distinct'],
                          timed_caps=len(z['timing']['caps']), raw_caps=len(z['raw']['caps']))
                if z['timing']['caps']:
                    caps.append(dict(index=i, id=obj['id'], residual=r, timing=z['timing']['caps'], raw=z['raw']['caps']))
                for a in protocol['solvers']:
                    ct['ok_' + a] += int(a in ns)
                    ct['cap_' + a] += int(a not in ns)
                programs[k].append((i, r, ns, raw_ns, work))
            n = i + 1
            if n in (1400, 2200, 2607):
                assert ch.hexdigest() == log[{1400: 0, 2200: 2, 2607: 4}[n]]['trace']
                if n == 1400:
                    assert trace.tell() == meta['bytes_before_failure']
                prefixes[str(n)] = dict(source_sha256=sh.hexdigest(), trace_sha256=ch.hexdigest(), bytes=trace.tell())
    assert sh.hexdigest() == meta['input']['sha256'] and hex(crc) == meta['input']['crc32']
    assert ch.hexdigest() == meta['trace'] and not meta['errors']
    assert total['read'] == meta['counts']['read'] == meta['counts']['ready'] == log[-1]['rows'] == 2607
    assert total['questions'] == meta['counts']['questions'] == meta['counts']['raw_questions']
    for k, x in by_seg.items():
        t = sum(x.values(), Counter())
        for name, value in meta['jobs'][k].items():
            if name != 'edits':
                assert value == t[name], (name, t[name], value)
        t['unrecorded_edits_by_difference'] = meta['jobs'][k]['edits'] - t['trace_edits']
        x['total'] = t
    return programs, dict(prefixes=prefixes, source=total, excluded=len(excluded), replay=replay, counts=by_seg,
                          failures=fail, cap_docs=caps, log_sha256=digest(ROOT / 'future_resume_log.jsonl'))


def quant(vals, p):
    x = sorted(vals)
    pos = p * (len(x)-1)
    i = int(pos)
    return round(x[i] + (pos-i)*(x[math.ceil(pos)]-x[i]), 6)


def bootstrap(rows, fields, seed, stratified=True):
    """同篇的两条或四条计时始终同时抽取。分层时固定各运行段和规模组篇数。"""
    strata = defaultdict(list)
    for row in rows:
        cell = (stage(row[0]), group(row[1])) if stratified else 0
        strata[cell].append(tuple(row[f][a] for f in fields for a in ('union', 'reduced')))
    rng = random.Random(seed)
    ratios = {i: [] for i in fields}
    for _ in range(REPS):
        totals = [0] * (2 * len(fields))
        for records in strata.values():
            sample = rng.choices(records, k=len(records))
            for i, vals in enumerate(zip(*sample)):
                totals[i] += sum(vals)
        for i, f in enumerate(fields):
            ratios[f].append(totals[2*i+1] / totals[2*i])
    return {f: [quant(ratios[f], p) for p in (.025, .975)] for f in fields}


def stats(rows, arm, field):
    values = [x[field][arm] for x in rows if arm in x[field]]
    return dict(n=len(values), sum_ns=sum(values), p50=quant(values, .5), p95=quant(values,.95),
                p99=quant(values,.99))


def compare(rows, f):
    u, v = zip(*[(x[f]['union'], x[f]['reduced']) for x in rows])
    ratio = sum(v)/sum(u)
    return dict(n=len(rows), union_ns=sum(u), reduced_ns=sum(v), saved_ns=sum(u)-sum(v),
                ratio=ratio, saving_pct=(1-ratio)*100, wins=sum(b<a for a,b in zip(u,v)),
                ties=sum(b==a for a,b in zip(u,v)), median_ratio=median([b/a for a,b in zip(u,v)]))


def overview(rows, seed=None):
    data = dict(n=len(rows), solver=compare(rows, 2), raw=compare(rows, 3))
    data['work'] = {a: dict(zip(METRICS, map(sum, zip(*(x[4][a] for x in rows))))) for a in JOINT}
    if seed is not None:
        ci = bootstrap(rows, [2, 3], seed)
        for i, name in [(2, 'solver'), (3, 'raw')]:
            data[name]['stratified_ratio_ci'] = ci[i]
    return data


def summarize(rows, summary, seed, full):
    common = [x for x in rows if 'union' in x[2]]
    assert all(set(r[2]) == set(JOINT + ['separate']) and set(r[3]) == set(JOINT) for r in common)
    base = overview(common, seed)
    for i, name, original in [(2, 'solver', 'precompiled'), (3, 'raw', 'raw')]:
        ref = summary[original]
        assert {a: stats(rows, a, i) for a in ref['arms']} == ref['arms']
        p = ref['paired']['reduced_vs_union']
        y = base[name]
        for key, k in [('n', 'n'), ('a_ns', 'reduced_ns'), ('b_ns', 'union_ns'),
                       ('wins', 'wins'), ('ratio', 'ratio')]:
            assert p[key] == y[k]
        base[name]['all_arms_common'] = {a: stats(common, a, i) for a in ref['arms']}
    ci = bootstrap(common, [2,3], seed, stratified=False)
    for i, name, original in [(2, 'solver', 'precompiled'), (3, 'raw', 'raw')]:
        assert ci[i] == summary[original]['paired']['reduced_vs_union']['ratio_ci']
        base[name]['frozen_ratio_ci'] = ci[i]
    out = dict(common=base, segments={s: overview([r for r in common if stage(r[0]) == s], seed)
                                     for s in STAGES})
    if not full:
        return out
    out['residual_groups'] = {g: overview([x for x in common if group(x[1]) == g], seed) for g in BUCKETS}
    out['residual_exact'] = {str(n): overview([x for x in common if x[1] == n])
                             for n in sorted(set(x[1] for x in common))}
    out['r_ge_9'] = overview([x for x in common if x[1] >= 9], seed)
    out['r_below_9'] = overview([x for x in common if x[1] < 9], seed)
    out['sensitivity'] = {}
    for f, field in ((2,'solver'), (3,'raw')):
        for pct in [1, 5]:
            ordered = sorted(common, key=lambda x: (-x[f]['union'], x[0]))
            m = math.ceil(len(ordered) * pct / 100)
            top, rest = ordered[:m], sorted(ordered[m:], key=lambda x: x[0])
            by = field + '_top_' + str(pct)
            a = overview(top)
            b = overview(rest)
            b[field]['stratified_ratio_ci'] = bootstrap(rest, [f], seed)[f]
            out['sensitivity'][by] = dict(excluded=a, remaining=b,
                excluded_indices=[x[0] for x in top],
                union_time_share=a[field]['union_ns']/base[field]['union_ns'],
                saving_share=a[field]['saved_ns']/base[field]['saved_ns'],
                cutoff_ns=top[-1][f]['union'], next_ns=ordered[m][f]['union'])
        # 对称地按两臂之和选择慢篇，检查仅按基线筛选的影响。
        ordered = sorted(common, key=lambda x: (-(x[f]['union']+x[f]['reduced']), x[0]))
        out['sensitivity'][field + '_combined_top_5'] = compare(ordered[math.ceil(len(ordered)*.05):], f)
    return out


def main():
    if not __debug__:
        raise RuntimeError('请启用 Python 断言')
    meta = load('future_confirm_results.json')
    protocol = load('future_confirm_lock.json')['protocol']
    summary = load('future_confirm_summary.json')
    assert summary['lock'] == meta['lock'] and summary['trace'] == meta['trace']
    assert summary['result'] == digest(ROOT / 'future_confirm_results.json')
    excluded = inputs(meta, protocol)
    rows, audit = stream(meta, protocol, excluded)
    del excluded
    result = dict(lock=meta['lock'], trace=meta['trace'], summary=digest(ROOT / 'future_confirm_summary.json'),
                  source_sha256=meta['input']['sha256'], code=digest(Path(__file__)), audit=audit,
                  checks=resources(), bootstrap=dict(reps=REPS, seed=protocol['seed'],
                  strata='运行段 × 残余位点组，整篇有放回抽取，裁剪后固定保留集合。区间为耗时比的 2.5% 和 97.5% 分位数。'))
    for split in ('delete', 'all'):
        result[split] = summarize(rows[split], summary['by_scope'][split], protocol['seed'], split == 'all')
    if sys.argv[1:] == ['--write']:
        OUT.write_text(json.dumps(result, ensure_ascii=False, indent=1, allow_nan=False) + '\n', encoding='utf8')
    elif sys.argv[1:]:
        raise ValueError('仅支持 --write 或无参核验')
    else:
        assert result == load(OUT)
    print('通过', audit['source'], audit['replay'], '交集', result['all']['common']['n'])


if __name__ == '__main__':
    main()
