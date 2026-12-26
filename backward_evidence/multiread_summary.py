"""Paired descriptive resampling and coverage. No selection on dev."""
from collections import Counter,defaultdict
import random,math,json
from statistics import median
import multiread_main as m
from multiread_verify import CHECK
d=m.data
OUT=d.ROOT/'multiread_summary.json'
def qtile(v,p):return sorted(v)[max(0,math.ceil(p*len(v))-1)]
def bootstrap(x,y,seed=81238):
    r=random.Random(seed)
    n=len(x)
    ratios=[]
    diffs=[]
    pairs=list(zip(x,y,strict=True))
    for _ in range(2000):
        a=b=0
        for xx,yy in r.choices(pairs,k=n):a+=xx;b+=yy
        if b:ratios.append(a/b)
        diffs.append((a-b)/n)
    def interval(arr):
        return [qtile(arr,.025),qtile(arr,.975)] if arr else None
    return dict(docs=n,sum_a=sum(x),sum_b=sum(y),ratio=sum(x)/sum(y) if sum(y) else None,
                diff=(sum(x)-sum(y))/n,ratio_interval=interval(ratios),diff_interval=interval(diffs),
                lower=sum(u<v for u,v in pairs),higher=sum(u>v for u,v in pairs),
                p50_a=median(x),p50_b=median(y),p95_a=qtile(x,.95),p95_b=qtile(y,.95))
def metrics(records,k):
    stats=Counter()
    recall=precision=0.
    for z in records:
        selected=z['rank'][:k]
        gold=set(z['gold'])
        hit=len(gold.intersection(selected))
        recall+=hit/len(gold)
        precision+=hit/len(selected)
        stats.update(q=1,hit=hit,gold=len(gold),returned=len(selected),covered=hit==len(gold),
                     any_hit=hit>0,too_many=len(gold)>len(selected))
    stats.update(recall_sum=recall,precision_sum=precision)
    return stats
def quality(samples):
    out={}
    for k in (1,2,3,5,8,100000):
        docs=[]
        stats=Counter()
        for rows in samples:
            if not rows:continue
            s=metrics(rows,k)
            stats.update(s)
            docs.append([s['covered']/s['q'],s['recall_sum']/s['q'],s['precision_sum']/s['q']])
        n=stats['q']
        if not n:continue
        out['all' if k==100000 else str(k)]=dict(counts=stats,annotation_recall=stats['recall_sum']/n,
            precision=stats['precision_sum']/n,joint=stats['covered']/n,
            article_macro=[sum(x)/len(x) for x in zip(*docs)],articles=len(docs))
    return out
def downstream(samples):
    scores={}
    for source in ('all','selected','empty','annotation'):
        t=Counter()
        exact=[]
        for records in samples:
            if not records:continue
            n=0
            for z in records:
                a=z['answers'];b=z['pred'][source]
                for truth,guess in zip(a,b,strict=True):
                    t.update(options=1,tp=truth and guess,fp=guess and not truth,fn=truth and not guess,
                             correct=truth==guess)
                t.update(questions=1,exact=a==b)
                n+=a==b
            exact.append(n/len(records))
        scores[source]=dict(counts=t,f1=2*t['tp']/max(1,2*t['tp']+t['fp']+t['fn']),
            accuracy=t['correct']/t['options'],exact=t['exact']/t['questions'],article_exact=sum(exact)/len(exact))
    return scores
def aggregate(docs,method):
    totals=defaultdict(lambda:defaultdict(Counter))
    compared={}
    rows=[z['methods'][method] for z in docs]
    for z in rows:
        for arm,a in z['arms'].items():
            totals[arm]['work'].update(a['work'])
            totals[arm]['time'].update(a['ns'])
            totals[arm]['other'].update(first=a['prefix_ns'][0],zlib=a['zlib'],packet_zlib=a['packet_zlib'])
    for arm in m.ARMS:
        if arm=='lazy':continue
        for key in ('total','first','article_encode','receive','bytes'):
            def extract(a):
                if key=='first':return a['prefix_ns'][0]
                if key=='bytes':return a['work']['bytes']
                return a['ns'][key]
            x=[extract(z['arms']['lazy']) for z in rows]
            y=[extract(z['arms'][arm]) for z in rows]
            compared[arm+'_'+key]=bootstrap(x,y)
    values=[r['records'] for r in rows]
    all_q=quality(values)
    multi=quality([[q for q in rec if q['multi']] for rec in values])
    labels=downstream(values)
    shared=Counter()
    for doc,z in zip(docs,rows,strict=True):
        selects=Counter(i for q in z['records'] for i in q['rank'][:m.K])
        seen=set()
        for j,q in enumerate(z['records']):
            old=len(seen)
            seen.update(q['rank'][:m.K])
            shared.update(no_new=old==len(seen),after_first=j>0)
        shared.update(unique_selected=len(selects),full_size=doc['sentences'],
                  touched_all=len(selects)==doc['sentences'],repeated_slots=sum(v for v in selects.values() if v>1),
                  unique_repeated=sum(v>1 for v in selects.values()))
    prefixes={}
    for width in (1,2,4,8,12,16):
        subset=[(doc,z) for doc,z in zip(docs,rows) if doc['queries']>=width]
        if not subset:continue
        n=sum(doc['sentences'] for doc,z in subset)
        seen=sum(len({i for q in z['records'][:width] for i in q['rank'][:m.K]}) for doc,z in subset)
        comp=bootstrap([z['arms']['lazy']['prefix_ns'][width-1] for doc,z in subset],
                       [z['arms']['eager']['prefix_ns'][width-1] for doc,z in subset])
        prefixes[width]=dict(docs=len(subset),seen=seen,all=n,ratio=seen/n,lazy_eager=comp)
    def exact(rec,source):
        return sum(z['pred'][source]==z['answers'] for z in rec)/len(rec)
    compare_answer=bootstrap([exact(q,'selected') for q in values],[exact(q,'all') for q in values])
    return dict(totals=totals,compared=compared,shared=shared,quality=all_q,multi=multi,
        downstream=labels,exact_compare=compare_answer,prefixes=prefixes)
def run():
    print('guard',m.gate(light=True))
    m.P.nice(m.psutil.BELOW_NORMAL_PRIORITY_CLASS)
    saved=json.loads(m.OUT.read_text(encoding='utf8'))
    audited=json.loads(CHECK.read_text(encoding='utf8'))
    assert saved['lock']==d.digest(m.LOCK) and d.digest(m.OUT)==audited['results']
    assert json.loads(m.LOCK.read_text(encoding='utf8'))['protocol']==m.config()
    assert audited['trace']==saved['trace']==d.digest(m.TRACE) and audited['lock']==d.digest(m.LOCK)
    assert audited['counts']['docs']==saved['counts']['docs']
    with m.TRACE.open(encoding='utf8') as file:docs=[json.loads(line) for line in file]
    assert len(docs)==saved['counts']['docs']
    results=dict(check=d.digest(CHECK),trace=d.digest(m.TRACE),script=d.digest(__file__),lock=saved['lock'],
       details='Paired 2,000 draws of original documents with replacement, fixed seed. Method A is lazy; method B appears in the key. Timing is sum of document-level medians in ns. Article macro = full annotation, recall, precision. No formal semantic guarantee or independent questions assumed.')
    for method in m.METHODS:
        result=aggregate(docs,method)
        results[method]=result
        print(method,result['shared'],result['quality']['3'],flush=True)
        print('times', {k:round(v['time']['total']/1e6,3) for k,v in result['totals'].items()},'bytes',
              {k:v['work']['bytes'] for k,v in result['totals'].items()})
        print('bootstrap',result['compared']['eager_total'])
        print('answers', {k:[round(v['f1'],4),round(v['exact'],4)] for k,v in result['downstream'].items()})
    def docfull(z,method):
        rec=z['methods'][method]['records']
        return sum(set(x['gold']).issubset(x['rank'][:m.K]) for x in rec)/len(rec)
    results['coverage_vs_bm25']={a:bootstrap([docfull(z,a) for z in docs],[docfull(z,'bm25') for z in docs])
                                for a in ('ridge','jaccard')}
    m.dump(OUT,results)
if __name__=='__main__':run()
