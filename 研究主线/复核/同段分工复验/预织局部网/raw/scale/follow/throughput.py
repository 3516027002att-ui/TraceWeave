"""Post-seal A throughput. Only the two local window streams and frozen CPU records."""
import sys
import json
import hashlib
from pathlib import Path
import re
from collections import Counter, defaultdict

X = Path(__file__).resolve().parent
PREFIX = re.compile(r'(?<![\w.−+\-])[+−-]?[0-9]+\.')
NUM = re.compile(r'(?<![\w.−+\-])[+−-]?[0-9]+\.[0-9]{2,}(?!\w|\.[0-9])')
BUCKETS = ('edge', 'invalid', 'zero', 'unique', 'multiple')
STAGES = ('prefix', 'aligned', 'pool', 'projection', 'reference', 'valid', 'primary')
PICK_COLUMNS = ('no_proposal', 'abstain', 'address', 'value', 'unique_address',
                'multiple_value', 'ref_address', 'ref_scored', 'ref_strict', 'primary_hit')


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def verify(p, part, model, receipt, lock, hashes):
    folder = p/part/model
    mark = read(folder/'seal.json')
    assert mark['tag'].isalnum()
    work = folder/mark['tag']
    assert sha(work/'done.json') == receipt == mark['receipt']
    end = read(work/'done.json')
    assert end['rc'] == 0 and not end['stop']
    assert sha(work/'run.log') == end['log'] and sha(work/'start.json') == end['start']
    begin = read(work/'start.json')
    assert begin['pin'] == dict(lock=lock, observations=sha(p/'complete.json'), model=model)
    assert set(end['outputs']) == {h+'.json' for h in hashes} | ({'train.json'} if part == 'blind' else set())
    for f, h in end['outputs'].items():
        assert sha(work/f) == h
    return work, {k:v for k,v in begin['inputs'].items() if k.startswith('test/')}


def ratio(n, d):
    return dict(hit=n, n=d, rate=n/d if d else None)


def category(n):
    return 'zero' if n == 0 else 'unique' if n == 1 else 'multiple'


def terminal(text, cut, end):
    # A trailing point after two fraction digits could itself be followed by a digit.
    if end is not None:
        return text[end:] in ('', '.')
    return bool(re.fullmatch('[0-9]*', text[cut:]))


def window(s, h, w, records, proposals, refs, methods):
    """Reconstruct characters, exact earlier addresses, graph hits and primary inclusion."""
    assert h == records['hash']
    rows = records['rows']
    clean = [{k:v for k,v in row.items() if k != 'post'} for row in rows]
    payload = json.dumps(clean, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(',', ':'))
    assert hashlib.sha256(payload.encode()).hexdigest() == records['prefix_sha']
    start, stop = w['bounds']
    assert len(s) == stop-start
    spans = {v['index']: v for v in w['addresses']}
    nums = {tuple(x-start for x in v['full']): k for k,v in spans.items()}
    assert len(nums) == len(spans) == w['scan']['numbers']
    assert list(nums) == [m.span() for m in NUM.finditer(s)]
    literals = {k:s[a:b] for (a,b), k in nums.items()}
    assert all(literals[k] == v['value'] for k,v in spans.items())
    loc = {a:(b,i) for (a,b),i in nums.items()}
    pre = {r['j']:r for r in proposals if r['mode'] == 'pre'}
    ends = {r['j']:r for r in proposals if r['mode'] == 'end'}
    assert len(pre) == w['scan']['pre_proposed'] == records['counts']['legacy']
    assert len(ends) == w['scan']['end_proposed'] and len(ends)+len(pre) == len(proposals)
    hist = defaultdict(list)
    earlier = []
    tally = Counter()
    for m, raw in zip(PREFIX.finditer(s), rows, strict=True):
        a, cut = m.span()
        assert (a,cut) == (raw['a'],raw['cut'])
        post = raw['post']
        b,j = loc.get(a, (None,None))
        legal = j is not None
        assert (j,b,legal) == (post['j'], post['end'], post['legal'])
        aligned = raw['q'] is not None
        pool = [nums[l,r] for l,r,t in raw['pool']]
        assert aligned == (raw['status'] != 'unaligned')
        assert bool(pool) == (raw['status'] == 'pool')
        if aligned:
            compatible = [i for i in earlier if literals[i].split('.')[0]+'.' == m[0]]
            assert raw['prior'] == len(earlier) and raw['same'] == len(compatible)
            assert pool == [i for i in compatible if spans[i]['piece'] is not None]
            assert all(spans[i]['piece'] == v[2] for i,v in zip(pool, raw['pool']))
            assert raw['native_in_pool'] == any(spans[i]['piece'] == raw['native'] for i in pool)
        repeats = list(hist[s[a:b]]) if legal else []
        if pool:
            assert all(i in pool for i in repeats)
        if legal:
            end = ends.pop(j,None)
            assert (end is not None) == bool(repeats)
            if end:
                assert end['top'] == repeats
            hist[s[a:b]].append(j)
            earlier.append(j)
        edge = terminal(s,cut,b)
        bucket = 'edge' if edge else 'invalid' if not legal else category(len(repeats))
        ref = refs.pop(j, None)
        proposal = pre.pop(j,None)
        top = post['legacy_top']
        assert bool(proposal) == post['legacy'] == bool(top)
        projected = bool(post['projection'])
        if pool:
            assert post['pool_repeat'] == (bool(repeats) if legal else None)
            assert projected == bool(proposal)
        if proposal:
            assert post['same_pool_and_cut'] and proposal['top'] == top
            assert proposal['t'] == raw['q']+1 and proposal['n'] == len(pool)
            assert proposal['nids'] == len({x[2] for x in raw['pool']})
            assert set(proposal['picks']) == set(methods) and set(top) <= set(pool)
            assert all(k in top or k is None for k in proposal['picks'].values())
        valid, primary = False, False
        if ref:
            assert ref['doc'] == w['doc'] and ref['doi'] == w['doi'] and ref['h'] == h
            assert ref['dst'] == [a,b] and ref['full_dst'] == [a+start,b+start]
            i = ref['i']
            assert nums[tuple(ref['src'])] == i and ref['full_src'] == spans[i]['full']
            assert ref['src_value'] == literals[i] and ref['value'] == literals[j]
            assert ref['once'] == (len(repeats) == 1) and ref['multi'] == (len(repeats) >= 2)
            if proposal:
                assert ref['picks'] == proposal['picks'] and ref['top'] == top and ref['pool'] == pool
            valid = ref['valid']
            primary = valid and len(top) >= 2 and len({t for _,_,t in raw['pool']}) >= 2
            assert primary == ref['primary'] and valid == (not ref['failed'])
            if valid:
                assert proposal and i in repeats
            assert ref['hit'] == {k:valid and v == i for k,v in ref['picks'].items()}
        tally['prefixes'] += 1
        tally[raw['status']] += 1
        tally['aligned'] += aligned
        tally['projection_missing'] += bool(pool) and not projected
        tally['pool_invalid'] += bool(pool) and not legal
        tally['legal'] += legal
        tally['invalid'] += not legal
        tally['pool_legal_no_repeat'] += bool(pool) and legal and not repeats
        tally['native_in_pool'] += raw['native_in_pool']
        tally['legacy'] += bool(proposal)
        yield dict(a=a, cut=cut, end=b, j=j, status=raw['status'], bucket=bucket, legal=legal,
                   pool=bool(pool), aligned=aligned, projection=projected, reference=bool(ref),
                   valid=valid, primary=primary, ref=ref['i'] if ref else None,
                   repeat=repeats, picks=proposal['picks'] if proposal else {}, excluded=ref['excluded'] if ref else None)
    assert not refs and not pre and not ends
    assert all(records['counts'][k] == v for k,v in tally.items())


def stage_counts(rows):
    counts = {}
    for stage in STAGES:
        chosen = [r for r in rows if stage=='prefix' or r[stage]]
        counts[stage] = dict(n=len(chosen), legal=sum(r['legal'] for r in chosen),
                             buckets={b:sum(r['bucket']==b for r in chosen) for b in BUCKETS},
                             in_pool=sum(r['pool'] for r in chosen),
                             no_projection=sum(r['pool'] and not r['projection'] for r in chosen))
    return counts


def method(rows, key):
    tally = Counter(dict.fromkeys(PICK_COLUMNS,0))
    for r in rows:
        if not r['pool']:
            continue
        if not r['projection']:
            tally['no_proposal'] += 1
            continue
        pick = r['picks'][key]
        if pick is None:
            tally['abstain'] += 1
            continue
        tally['address'] += 1
        exact = r['bucket'] in ('unique','multiple') and pick in r['repeat']
        tally['value'] += exact
        tally['unique_address'] += exact and r['bucket']=='unique'
        tally['multiple_value'] += exact and r['bucket']=='multiple'
        right = r['reference'] and pick == r['ref']
        tally['ref_address'] += right
        tally['ref_scored'] += right and r['valid']
        tally['ref_strict'] += right and r['valid'] and exact
        tally['primary_hit'] += right and r['primary']
    n = sum(r['pool'] for r in rows)
    unique = sum(r['pool'] and r['bucket']=='unique' for r in rows)
    multi = sum(r['pool'] and r['bucket']=='multiple' for r in rows)
    assert tally['no_proposal'] + tally['abstain'] + tally['address'] == n
    assert tally['value'] == tally['unique_address'] + tally['multiple_value']
    assert tally['ref_strict'] <= tally['ref_scored'] <= tally['ref_address']
    return dict(counts=dict(tally), value_all=ratio(tally['value'],n),
                unique_address=ratio(tally['unique_address'],unique),
                multiple_value=ratio(tally['multiple_value'],multi),
                graph_address_all=ratio(tally['ref_address'],n),
                sealed_hit_all=ratio(tally['ref_scored'],n),
                verified_lower_bound=ratio(tally['ref_strict'],n),
                primary_hit_all=ratio(tally['primary_hit'],n))


def audit(p, model):
    summary = read(p/'summary_a.json')
    triggers = read(p/'triggers.json')
    info = read(p/'input.json')
    score_file = p/(model+'_a.json')
    score_hash = sha(score_file)
    assert score_hash == summary['results'][model]['score']
    score = read(score_file)
    assert score['input'] == sha(p/'input.json') and score['graph'] == info['graph'] == summary['graph']
    assert score['model'] == model and score['source'] == sha(X/'score_a.py')
    assert sorted(score['windows']) == info['order']
    methods = score['methods']
    dirs = {}
    manifest = None
    for part, index in [('blind',summary), ('triggers',triggers)]:
        dirs[part], pinned = verify(p,part,model,index['receipts'][model],index['lock'],info['order'])
        if manifest is not None:
            assert pinned == manifest
        manifest = pinned
    references = defaultdict(dict)
    for r in score['rows']:
        assert r['j'] not in references[r['h']]
        references[r['h']][r['j']] = r
    assert len(score['rows']) == info['counts']['base_table_first_n']
    rows, windows, counts = [], {}, Counter()
    for h in info['order']:
        w = score['windows'][h]
        name = h+'.json'
        assert sha(dirs['blind']/name) == w['blind']
        assert {f:manifest['test/'+h+'/'+f] for f in ('input.txt','output.json','read.json','read.npz')} == {
            'input.txt':h, 'output.json':w['output'], 'read.json':w['read'], 'read.npz':w['npz']}
        file = p/'text'/(h+'.txt')
        assert sha(file) == h
        s = file.read_bytes().decode()
        record = read(dirs['triggers']/name)
        proposals = read(dirs['blind']/name)
        counts.update(record['counts'])
        events = list(window(s,h,w,record,proposals,references.pop(h),methods))
        rows.extend(events)
        # Reconstruct any per-position numerator from its selected and matching addresses.
        ledger = [[v['a'],v['cut'],v['end'],v['j'],v['status'],v['bucket'],v['repeat'],
                   v['ref'],v['excluded'],v['valid'],v['primary'],v['projection'],
                   [v['picks'][k] for k in methods] if v['picks'] else []] for v in events]
        windows[h] = dict(doc=w['doc'], doi=w['doi'], bounds=w['bounds'], events=ledger)
    assert not references and dict(counts) == triggers['counts'][model]
    stages = stage_counts(rows)
    assert stages['primary']['n'] == score['summary']['point']['n']
    assert stages['reference']['n'] == len(score['rows'])
    assert stages['prefix']['n'] == counts['prefixes'] and stages['pool']['n'] == counts['pool']
    dist = {k:method(rows,k) for k in methods}
    for k in methods:
        assert dist[k]['counts']['primary_hit'] == score['summary']['point']['hits'][k]
        assert dist[k]['counts']['ref_scored'] == score['summary']['diagnostic']['point']['scheduled']['hits'][k]
    return dict(score=score_hash, blind=summary['receipts'][model], triggers=triggers['receipts'][model],
                order=methods, windows=windows, stages=stages, methods=dist,
                status=dict(Counter(r['status'] for r in rows)),
                excluded=dict(Counter(r['excluded'] for r in rows if r['reference'] and not r['primary'])))


def both(models):
    def marks(data):
        return {(h,e[0]):e for h,v in data['windows'].items() for e in v['events']}
    a,b = (marks(models[m]) for m in ('qwen','dec'))
    assert a.keys()==b.keys()
    # The native winner can change the exclusion reason and primary membership.
    assert all(a[k][:8] == b[k][:8] and a[k][9] == b[k][9] for k in a)
    return dict(primary_both=sum(a[k][10] and b[k][10] for k in a),
                primary_only_qwen=sum(a[k][10] and not b[k][10] for k in a),
                primary_only_dec=sum(not a[k][10] and b[k][10] for k in a))


def main(write):
    target = X/'throughput.json'
    if write and target.exists():
        raise FileExistsError(target)
    data = dict(program=sha(Path(__file__)), ledger=['a','cut','end','j','status','bucket','repeat',
                'ref','excluded','valid','primary','projection','picks_in_method_order'], waves={})
    for wave, p in [('main',X/'numeric'),('extra',X/'extra/numeric')]:
        models = {m:audit(p,m) for m in ('qwen','dec')}
        data['waves'][wave] = dict(files={f:sha(p/f) for f in ('summary_a.json','input.json','triggers.json','complete.json')},
                                   models=models, overlap=both(models))
        print(wave, data['waves'][wave]['overlap'])
        for m,z in models.items():
            print(m, z['stages']['pool'], z['stages']['reference'],z['stages']['primary'])
            print({k:[v['counts'][f] for f in ('value','unique_address','ref_address','ref_scored','ref_strict','primary_hit')]
                   for k,v in z['methods'].items() if k in ('nativeend','native','tree','near')})
    if write:
        with target.open('x',encoding='utf8',newline='\n') as f:
            json.dump(data,f,ensure_ascii=False,allow_nan=False,separators=(',',':'))
    assert read(target)==data
    print(sha(target))


if __name__ == '__main__':
    assert __debug__ and sys.argv[1:] in (['write'],['check'])
    main(sys.argv[1]=='write')
