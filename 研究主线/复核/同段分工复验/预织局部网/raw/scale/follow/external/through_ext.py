"""After both tasks are scored, verify the sealed external A stream and DOI totals."""
from pathlib import Path
from collections import Counter, defaultdict
import json
import math
import sys

E = Path(__file__).resolve().parent
sys.path.insert(0, str(E.parent))
import throughput as base
from throughput import sha, read

ENGINE = '2fc869b18a3f765cb836f4e6ca7fa044751d9f9a95df8692ad238a39fa1b6723'
LEDGER = ['a','cut','end','j','status','bucket','repeat','ref','excluded',
          'valid','primary','projection','picks_in_method_order']
MODELS = ('qwen','dec')
RATES = ('value_all','unique_address','multiple_value','graph_address_all',
         'sealed_hit_all','verified_lower_bound','primary_hit_all')


def as_row(entry, methods):
    a,cut,end,j,status,bucket,repeat,ref,reason,valid,primary,projection,picks = entry
    assert bool(picks) == projection
    return dict(a=a, cut=cut, end=end, j=j, status=status, bucket=bucket, repeat=repeat, ref=ref,
                excluded=reason, valid=valid, primary=primary, projection=projection,
                pool=status=='pool', aligned=status!='unaligned', reference=ref is not None,
                legal=j is not None, picks=dict(zip(methods,picks,strict=True)) if picks else {})


def paper_totals(model, point):
    """Aggregate the ledger from scratch, compare each DOI with the primary score."""
    articles = defaultdict(list)
    methods = model['order']
    keys = set()
    for h, win in sorted(model['windows'].items()):
        doi = win['doi']
        assert doi and isinstance(doi,str)
        article = articles[doi]
        for item in win['events']:
            r = as_row(item,methods)
            if r['reference']:
                key = (doi, win['bounds'][0]+r['a'])
                assert key not in keys
                keys.add(key)
            article.append(r)
    summary = {}
    counts = {m:Counter(dict.fromkeys(base.PICK_COLUMNS,0)) for m in methods}
    ref_dois = set()
    for doi, rows in sorted(articles.items()):
        stages = base.stage_counts(rows)
        n = stages['primary']['n']
        if n:
            ref_dois.add(doi)
            assert point['by_doi'][doi]['n'] == n
        values = {}
        for name in methods:
            u = base.method(rows,name)
            counts[name].update(u['counts'])
            if n:
                assert u['counts']['primary_hit']/n == point['by_doi'][doi]['macro'][name]
            values[name] = u
        summary[doi] = dict(stages=stages,methods=values)
    assert ref_dois == set(point.get('by_doi',{})) and len(ref_dois) == point['papers']
    for name, tally in counts.items():
        assert dict(tally) == model['methods'][name]['counts']
    for stage, totals in model['stages'].items():
        for field in ('n','legal','in_pool','no_projection'):
            assert sum(x['stages'][stage][field] for x in summary.values()) == totals[field]
        for bucket, n in totals['buckets'].items():
            assert sum(x['stages'][stage]['buckets'][bucket] for x in summary.values()) == n
    macro = {}
    for name in methods:
        macro[name] = {}
        for key in RATES:
            cells = [v['methods'][name][key] for v in summary.values()]
            ratios = [v['rate'] for v in cells if v['n']]
            assert sum(v['hit'] for v in cells) == model['methods'][name][key]['hit']
            assert sum(v['n'] for v in cells) == model['methods'][name][key]['n']
            macro[name][key] = dict(papers=len(ratios), rate=math.fsum(ratios)/len(ratios) if ratios else None)
    return dict(papers=len(articles), primary_papers=len(ref_dois), macro=macro, by_doi=summary)


def edge_details(model):
    """Separate terminal unknowns from both non-decimals and completed repetitions."""
    details = []
    for h, win in model['windows'].items():
        for e in win['events']:
            if e[5] == 'edge':
                details.append(dict(h=h,doi=win['doi'],a=e[0],cut=e[1],end=e[2],j=e[3],
                                    in_pool=e[4]=='pool',input_legal=e[3] is not None,
                                    projection=e[11],reference=e[7] is not None,primary=e[10]))
    assert len(details) == model['stages']['prefix']['buckets']['edge']
    assert sum(v['in_pool'] for v in details) == model['stages']['pool']['buckets']['edge']
    return details


def overlap(models):
    a,b = [m['doi']['by_doi'] for m in models.values()]
    assert set(a) == set(b)
    def paper_set(c):
        return {k for k,v in c.items() if v['stages']['primary']['n']}
    x,y = paper_set(a),paper_set(b)
    return dict(**base.both(models), primary_dois_both=sorted(x&y),
                primary_dois_only_qwen=sorted(x-y), primary_dois_only_dec=sorted(y-x))


def populated(p,model):
    result = base.audit(p,model)
    point = read(p/(model+'_a.json'))['summary']['point']
    result['doi'] = paper_totals(result,point)
    result['terminal'] = edge_details(result)
    return result


def empty(p,model,summary,triggers):
    """An explicitly empty release has no training run, proposals or denominators."""
    score_path = p/(model+'_a.json')
    score = read(score_path)
    assert score['model']==model and score['source']==sha(base.X/'score_a.py')
    assert score['graph']==summary['graph']==read(p/'input.json')['graph']
    assert score['input']==sha(p/'input.json') and sha(score_path)==summary['results'][model]['score']
    assert score['windows']=={} and not score['rows'] and not score['groups']
    assert not any(triggers['counts'][model].values())
    assert score['summary']['point']['n']==0
    for kind,report in [('blind',summary),('triggers',triggers)]:
        folder = p/kind/model
        mark = read(folder/'seal.json')
        assert mark['tag'].isalnum()
        work = folder/mark['tag']
        assert sha(work/'done.json')==mark['receipt']==report['receipts'][model]
        end = read(work/'done.json')
        start = read(work/'start.json')
        assert start['empty'] and end['empty'] and not end['rc'] and not end['stop']
        assert end['outputs']=={} and end['start']==sha(work/'start.json')
        assert end['log']==sha(work/'run.log')
        assert start['pin']==dict(lock=report['lock'],observations=sha(p/'complete.json'),model=model)
        assert not any(k.startswith(('test/','train/')) for k in start['inputs'])
    methods = score['methods']
    result = dict(score=sha(score_path),blind=summary['receipts'][model],triggers=triggers['receipts'][model],
                  order=methods,windows={},stages=base.stage_counts([]),
                  methods={k:base.method([],k) for k in methods}, status={},excluded={},terminal=[])
    result['doi'] = paper_totals(result,score['summary']['point'])
    return result


def inspect():
    assert sha(Path(base.__file__)) == ENGINE
    p = E/'numeric'
    lock = sha(E/'method_lock.json')
    summary = read(p/'summary_a.json')
    joint = read(E/'joint/summary_b.json')
    triggers = read(p/'triggers.json')
    assert lock == summary['lock'] == joint['lock'] == triggers['lock']
    inv = read(p/'input.json')
    assert inv['graph']==summary['graph']
    if inv['order']:
        models = {m:populated(p,m) for m in MODELS}
    else:
        assert not inv['counts'].get('base_table_first_n',0)
        models = {m:empty(p,m,summary,triggers) for m in MODELS}
    assert models['qwen']['order']==models['dec']['order']
    files = {name:sha(E/name) for name in (
        'method_lock.json','blind_lock.json','joint/summary_b.json','numeric/summary_a.json',
        'numeric/triggers.json','numeric/input.json','numeric/complete.json')}
    return dict(program=sha(Path(__file__)),engine=ENGINE,files=files,ledger=LEDGER,
                models=models,overlap=overlap(models),notes=[
                    '仅外刊 A 已封存窗口。两任务评分摘要及整数点触发摘要核对同一方法锁。所有步骤只读已有记录。',
                    'methods 按位置计数。doi.by_doi 归并同篇全部窗口，macro 对分母非零的 DOI 等权，空分母为 null。主检逐篇分子和分母与原评分核对。',
                    'edge 为窗末未知，terminal 保留位置。未知仍在可续池分母内，不计为完整复现。重复同值不代表作者引用。无投影按未提议另列。',
                    'value_all 衡量选中同印字的比例，unique_address 限此前恰有一个完整相同印字。verified_lower_bound 对全部可续触发仅收有参考、原评分判对且完整印字可确认的项。',
                    'ledger 的 a、cut、end 是窗内字符偏移，区间右端不含。j、repeat、ref 和方法选择使用原评分的窗内地址号。'
                ])


def main(write):
    target = E/'through_ext.json'
    if write and target.exists():
        raise FileExistsError(target)
    data = inspect()
    if write:
        with target.open('x',encoding='utf8',newline='\n') as f:
            json.dump(data,f,ensure_ascii=False,allow_nan=False,separators=(',',':'))
    assert read(target)==data
    for key,v in data['models'].items():
        print(key, v['doi']['papers'],v['stages']['pool'],v['stages']['reference']['n'],v['stages']['primary']['n'])
    print(sha(target))


if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in (['write'],['check'])
    main(sys.argv[1]=='write')
