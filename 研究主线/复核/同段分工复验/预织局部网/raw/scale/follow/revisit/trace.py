"""Join sealed long-window JSON only. No model, tokenizer, XML, TXT or NPZ reads."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','RAYON_NUM_THREADS'):
    os.environ[key] = '1'
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys
import psutil

HERE = Path(__file__).resolve().parent
L = HERE.parents[1]/'long'
ROOT = Path('D:/OpenO1-research/20261224/long')
MODELS = ('qwen','dec')
STAGES = ('pre','name','end')
TEXT = ('near','first','unseen','following','word','idf','tri','mixed')
STATE = tuple(x+t for t in ('12','end') for x in ('body','peak','name','cos'))
EPS = 1e-8


def guard():
    if psutil.virtual_memory().available < 2400*2**20:
        raise MemoryError('available RAM below 2400 MiB')


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def read(path, expected=None):
    assert path.suffix=='.json'
    raw = path.read_bytes()
    if expected is not None:
        assert hashlib.sha256(raw).hexdigest()==expected, path
    return json.loads(raw)


def manifest(kind, model, seal, pin):
    cache = ROOT/kind/'main'/model
    snap = seal['out'][model]
    stored = {}
    for name, fingerprint in snap['observations'].items():
        job = read(cache/name,fingerprint)
        assert job['kind']==kind and job['mode']=='main' and job['model']==model and job['chunk']==384
        assert job['manifest']==seal['input'] and job['reader']==pin['reader.py'] and job['source']==pin['run.py']
        assert job['init']==sha(cache/name.replace('.done.json','.start.json'))
        for h, receipt in job['receipts'].items():
            assert h not in stored
            stored[h] = (receipt,job['pin']['tokenizer'])
    logs = {}
    verified = {}
    for end in sorted((L/kind/'reads'/model).glob('*.done.json')):
        done = read(end)
        logs[end.name] = sha(end)
        start = read(end.with_name(end.name.replace('.done.json','.start.json')),done['start'])
        assert start['logs']==snap['observations'] and start['methods']==seal['pin']
        assert start['worker']==pin['propose.py'] and (start['kind'],start['model'])==(kind,model)
        for h, value in done['results'].items():
            assert h in stored and h not in verified and value==snap['readout'][h]
            assert stored[h][1]==start['tokenizer']
            verified[h] = dict(receipt=stored[h][0],readout=value,
                               native=start['inputs'][h]['output.json'],tokenizer=start['tokenizer'])
    assert set(verified)==set(stored)==set(snap['readout'])
    return cache,verified,logs


def address(meta,item):
    x = item['label']
    base = meta['bounds'][0]
    assert item['block'][0] <= x[0] < x[1] <= item['block'][1]
    assert x[1]-x[0]==len(item['raw'])
    return dict(p=item['p'],code=item['code'],raw=item['raw'],
                trim_span=[v-item['block'][0] for v in x],window_span=x,
                full_span=[v+base for v in x],block=item['block'])


def choice(pool, values, origin, old_rank, old_hit, visible=True):
    assert len(pool)==len(values) and all(math.isfinite(s) for s in values)
    rank = None
    if origin in pool:
        target = values[pool.index(origin)]
        rank = sum(v>=target-EPS for v in values)
    best = max(values, default=None)
    tied = [i for i,v in zip(pool,values) if best-v<=EPS]
    winner = tied[0] if len(tied)==1 else None
    hit = bool(visible and winner==origin)
    assert rank == old_rank and hit == old_hit, (origin,rank,old_rank,hit,old_hit)
    return dict(pick=winner if visible else None,hit=hit,rank=rank,ties=tied if len(tied)>1 else [])


def native_cut(native, t):
    if t < 0 or native is None:
        return None
    return dict(t=t,cut=native['offsets'][t][1],best=native['best'][t],
                top_p=math.exp(native['maxlogit'][t]-native['logz'][t]))


def token_steps(span, native, ref, digit):
    lo,hi = span['label']
    result = []
    recorded = {r['t']:r for r in span.get('next',[])}
    for t in range(*span['name']):
        prior = recorded.get(t)
        if t == 0 or (prior is None and native is None):
            result.append(dict(t=t,missing=True))
            continue
        piece = None
        if native is not None:
            a,b = native['offsets'][t]
            assert a < hi and b > lo
            actual = dict(t=t,token=native['ids'][t],top=native['best'][t-1],
                          rank=native['rank'][t-1],logp=native['logp'][t-1])
            assert prior is None or prior==actual
            assert abs(actual['logp']-(native['true_logit'][t-1]-native['logz'][t-1]))<1e-8
            piece = ref['raw'][a-lo:b-lo] if lo<=a<b<=hi else None
            loc = [a,b]
        else:
            actual,loc = dict(prior),None
        assert actual['rank']>=1 and math.isfinite(actual['logp'])
        if digit['reason']=='ok' and digit['t']==t:
            assert (actual['token'],actual['top'],actual['rank'])==(digit['true_id'],digit['top_id'],digit['rank'])
            assert piece is None or piece==digit['piece']
            piece = digit['piece']
        result.append(dict(**actual,span=loc,piece=piece,p=math.exp(actual['logp']),
                           top_hit=actual['token']==actual['top']))
    return result


def inspect_one(meta, item, j, origin, spans, native, old, late, history, best_text, counts):
    s = spans[j]
    code = item['code']
    assert j==old['index'] and old['origin']==origin and old['code']==code==s['code']
    assert old['doi']==meta['doi'] and item['label']==s['label']==old['position'] and item['p']==old['p']
    assert all(late[k]==v for k,v in old.items())
    pool = s['pool']
    assert pool==late['pool_ids'] and old['pool']==len(pool)
    assert (pool.index(origin) if origin in pool else None)==old['answer']
    seen_before = [i for i in range(origin+1,j) if spans[i]['code']==code]
    first = not history[code]
    assert first==old['first']==item['first'] and bool(seen_before)==old['repeat']
    assert item['alone']==old['alone']
    history[code].append(j)
    visible = [b and c for b,c in zip(s['border'],s['causal'],strict=True)]
    assert visible==old['visible'] and s['border']==late['border'] and s['causal']==late['causal']
    assert old['primary']==(first and item['alone'] and len(pool)>=2 and visible[0])
    def pick(name,values,ok=True):
        return choice(pool,values,origin,old['ranks'][name],old['hit'][name],ok)
    text = {k:pick(k,[v[k] for v in s.get('text',[])]) for k in TEXT}
    literal = pick('literal',s.get('copy',[]),visible[1])
    stages = {}
    for z,stage in enumerate(STAGES):
        t = s['stops'][z]
        vals = {k:pick(stage+'_'+k,s['trace'][z][k] if pool else [],visible[z]) for k in STATE}
        available = native_cut(native,t)
        if available is not None:
            cut = available['cut']
            assert s['border'][z]==(cut<=s['label'][0] if z==0 else cut==(s['label'][1] if z==1 else s['sentence']))
        stages[stage] = dict(stop=t,visible=visible[z],border=s['border'][z],causal=s['causal'][z],
                             native=available,body12=vals['body12'],bodyend=vals['bodyend'])
        counts[stage+'_visible'] += visible[z]
    steps = token_steps(s,native,item,late['digit'])
    counts.update(refs=1,primary=int(old['primary']),first=int(first),repeat=int(bool(seen_before)),
                  complete_native=int(native is not None),tokens=len(steps),
                  missing_tokens=sum(1 for v in steps if v.get('missing')),
                  crossing_or_unknown=sum('piece' in v and v['piece'] is None for v in steps),
                  digit_ok=int(late['digit']['reason']=='ok'),empty_pool=int(not pool),
                  answer_absent=int(origin not in pool),line_diff=int(item['block']!=s['line']))
    return dict(j=j,origin=origin,available=origin in pool,pool=pool,first=first,occurrence=len(history[code]),
                repeat=bool(seen_before),earlier_mentions=seen_before,primary=old['primary'],alone=old['alone'],
                line=s['line'],sentence=s['sentence'],stages=stages,steps=steps,digit=late['digit'],
                text=text,strong=best_text,literal=literal)


def origins(meta, spans, index):
    actual = {index[tuple(r['label'])]:code for code,r in meta['defs'].items()}
    out = {}
    for i,r in enumerate(spans):
        if i in actual or 'body' in r:
            code = actual.get(i)
            if code is not None:
                assert code==r['code']
            out[str(i)] = dict(code=r['code'],window_span=r['label'],body=r.get('body'),
                               definition=address(meta,meta['defs'][code]) if code is not None else None)
    return out


def index_by_ref(rows):
    out = {(r['doc'],r['p'],r['code'],tuple(r['position'])):r for r in rows}
    assert len(out)==len(rows)
    return out


def inspect(kind):
    guard()
    base = L/kind
    files = {f:sha(base/f) for f in ('input.json','private.json','complete.json','score.json','late_diag.json')}
    seal = read(base/'complete.json')
    pin = read(L/'methods.json',seal['pin'])['files']
    spec = read(base/'input.json',seal['input'])
    graph = read(base/'private.json',spec['graph'])
    score = read(base/'score.json')
    late = read(base/'late_diag.json')
    for table in (score,late):
        assert table['graph']==spec['graph'] and table['traces']==files['complete.json'] and table['method']==seal['pin']
    assert late['kind']==kind
    docs, missing, reports = {}, [], {}
    keys = set()
    for name,meta in graph.items():
        if 'hash' not in meta:
            continue
        rows = []
        for ref in meta['refs']:
            cell = address(meta,ref)
            key = meta['doi'],cell['p'],cell['code'],tuple(cell['trim_span'])
            assert key not in keys
            keys.add(key)
            rows.append(dict(**cell,models={}))
        docs[name] = dict(doi=meta['doi'],hash=meta['hash'],bounds=meta['bounds'],
                          raw_source_sha=meta['source'],rows=rows,models={})
    assert len(keys)==spec['refs'] and len(docs)==len(spec['order'])
    for m in MODELS:
        cache,verified,logs = manifest(kind,m,seal,pin)
        assert sorted(verified)==spec['order']
        scores = score['results'][m]
        old_rows = index_by_ref(scores['rows'])
        late_rows = index_by_ref(late['scores'][m]['rows'])
        best = scores['report']['primary']['text']
        assert best in TEXT
        stats = Counter()
        checked_hits = Counter()
        for name,doc in docs.items():
            guard()
            meta = graph[name]
            h = meta['hash']
            proofs = verified[h]
            raw = read(base/'reads'/m/(h+'.json'),proofs['readout'])
            assert (raw['hash'],raw['tokenizer'],raw['n'])==(h,proofs['tokenizer'],meta['n'])
            path = cache/h
            native = None
            try:
                receipt = read(path/'receipt.json',proofs['receipt'])
                assert receipt['sha']==h and receipt['model']==m and receipt['files']['output.json']==proofs['native']
                native = read(path/'output.json',proofs['native'])
                assert len(native['ids'])==len(native['offsets'])==len(native['best'])==meta['n']
            except FileNotFoundError as e:
                missing.append(dict(doc=name,model=m,missing=Path(e.filename).name))
            spans = raw['spans']
            index = {tuple(v['label']):i for i,v in enumerate(spans)}
            assert len(spans)==len(index)
            sources = origins(meta,spans,index)
            doc['models'][m] = dict(receipts=proofs,sources=sources)
            seen = defaultdict(list)
            for cell,ref in zip(doc['rows'],meta['refs'],strict=True):
                code = ref['code']
                k = (name,ref['p'],code,tuple(ref['label']))
                old = old_rows.pop(k)
                check = late_rows.pop(k)
                j = index[k[-1]]
                origin = index[tuple(meta['defs'][code]['label'])]
                assert all(str(i) in sources for i in spans[j]['pool'])
                rec = inspect_one(meta,ref,j,origin,spans,native,old,check,seen,best,stats)
                cell['models'][m] = rec
                if rec['primary']:
                    checked_hits.update(old['hit'])
            del native,raw
        assert not old_rows and not late_rows
        primary = scores['report']['primary']
        assert stats['refs']==spec['refs'] and stats['primary']==primary['n']
        assert dict(checked_hits)==primary['hits']
        reports[m] = dict(stats=dict(stats),best_text=best,primary_hits=dict(checked_hits),read_logs=logs)
    return dict(files=files,method=seal['pin'],models=reports,docs=docs,missing=missing,
                excluded=dict(Counter(t['reason'] for t in graph.values() if 'hash' not in t)))


def main(write):
    guard()
    dest = HERE/'trace.json'
    if write and dest.exists():
        raise FileExistsError(dest)
    out = dict(program=sha(Path(__file__)),notes=[
        '按 sets[分批].docs[文号].rows 查。每项以 doi、XML body p 从零、code 和 trim_span 联合定位。坐标为 Unicode 字符，左闭右开。trim_span 在旧 text(p).strip() 内，原段未裁空白的跨度仅凭旧 JSON 无法核实。window_span 和 full_span 分别为窗口和展开全文位置。',
        'rows[].models[模型] 包含 j、定义参考 origin、候选 pool。以字符串地址号查 docs[文号].models[模型].sources。definition 为空表示旧扫描将其看作段首候选，参考网没有同地址定义。编号重复时按地址对比。',
        'first 和 occurrence 只计本窗参考清单中的使用。repeat 表示扫描在定义与当前位置之间发现过同号，包含其他段首。primary 复用旧首次、段中此前无其他 H、池至少两处、读号前可见条件。',
        'pre、name、end 依次为读号前、号末、旧句末，沿用既有前缀重切结果，另核原生偏移。native.best 是该切口下一词片首选 ID。steps 中 t 处的真实词概率和秩来自 t-1，token 和 top 为词号，p 为真词概率。digit 仅为既存首个数字词片读法，不等于整号预测。',
        'body12、bodyend 为定义正文的平均注意力。text 列八种文字法，strong 标出旧主检篇均最高者。pick 为唯一最高地址，ties 非空表示并列弃权。不可见时 pick 为空。hit 逐项与旧评分核对。仅复核 JSON 哈希、可见性记录、原生输出、旧分，不加载权重、原文、分词器或状态数组。'
    ],sets={k:inspect(k) for k in ('dev','test')})
    for kind,key in [('dev','o75'),('dev','l40_prose_first'),('test','c30')]:
        d = out['sets'][kind]['docs'][key]
        assert d['rows'] and all(set(v['models'])==set(MODELS) for v in d['rows'])
        print(key,d['doi'],len(d['rows']))
    guard()
    if write:
        with dest.open('x',encoding='utf8',newline='\n') as f:
            json.dump(out,f,allow_nan=False,ensure_ascii=False,separators=(',',':'))
    assert read(dest)==out
    print('report',sha(dest),dest.stat().st_size)
    for kind,section in out['sets'].items():
        print(kind,len(section['docs']),len(section['missing']),{k:v['stats'] for k,v in section['models'].items()})
    print('peak MiB',psutil.Process().memory_info().peak_wset/2**20)


if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in (['write'],['check'])
    main(sys.argv[1]=='write')
