"""MultiRC v2 original passages, all original questions. Freeze before dev acquisition."""
import os
for name in ('RAYON_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
from pathlib import Path
from collections import Counter,defaultdict
from statistics import median
import sys,json,random,psutil,time,datetime,platform,gc
import multiread_data as data
import multiread_rank as rank
import multiread_wire as wire
from probe import DEFAULT
import tokenizers
from time import perf_counter_ns as now
P=psutil.Process()
ALLOWED=P.cpu_affinity()
ROOT=data.ROOT
TOKEN=DEFAULT/'tokenizer.json'
MODEL=ROOT/'multiread_model.json'
LOCK=ROOT/'multiread_lock.json'
TRACE=ROOT/'multiread_trace.jsonl'
OUT=ROOT/'multiread_results.json'
SEED=461209
ARMS=['separate','index','lazy','eager','full']
METHODS=['bm25','jaccard','ridge']
REPS=5
K=3

def dump(path,d):
    path.write_text(json.dumps(d,ensure_ascii=False,indent=1)+'\n',encoding='utf8')
def memory():
    m=P.memory_info()
    return dict(rss=m.rss,peak=getattr(m,'peak_wset',m.rss),available=psutil.virtual_memory().available)
def gate(timing=False,light=False):
    # Prior measured peaks: <55 MiB during training, <250 MiB during tokenizer load.
    # Keep 300 MiB of headroom, with an additional allowance for the next phase.
    need=300+(65 if light else 270)
    for i in range(120):
        m=memory()
        if m['rss']>=390*2**20:raise MemoryError(m)
        if m['available']>=need*2**20:
            levels=psutil.cpu_percent(.35 if timing else .15,percpu=True)
            if not timing or (sum(levels)/len(levels)<45 and min(levels[x] for x in ALLOWED)<40):
                core=min(ALLOWED,key=lambda x:levels[x])
                P.cpu_affinity([core])
                return [core,round(sum(levels)/len(levels),2),m]
        if i%10==0:print('waiting for system load',m,flush=True)
        time.sleep(3)
    raise MemoryError('Host busy')
def config():
    return dict(code={p:data.digest(ROOT/p) for p in ['multiread_data.py','multiread_rank.py','multiread_wire.py',
             'multiread_main.py','multiread_verify.py','multiread_summary.py','resource_run.py','probe.py']},
        url=data.URL,directory=data.CDHASH,archive_size=data.SIZE,etag=data.ETAG,members=data.catalog(),
        train=data.sha(data.payload('train')),tokenizer=data.digest(TOKEN),tokenizers=tokenizers.__version__,
        weights=data.digest(MODEL),python=sys.version,platform=platform.platform(),seed=SEED,repeats=REPS,
        scope='First use of official MultiRC v2 dev in this experiment. All dev docs and questions in file order, including one-question and non-multisent cases. No synthetic pools, regrouping, recoding labels or tuning on dev. Compare decoded source SHA to train and earlier dev rows, exclude exact article duplicates only. Source ID repeated separately as an opaque title substitute; actual numbered source strings include any title-like sentence. Never use answer keys, evidence or multisent to rank, train only on original train.',
        extraction='Full official source string with <b>Sent N: </b> display markers. Keep exact content through next <br>, verify monotone 1-based display; evidence indices are 0-based. Unicode character offsets relative to raw string. Independent regex and indexed parser. Failure counts and denominators mandatory.',
        retrieval=METHODS,k=K,quality='Fixed top 3 for timing, precision and sentence coverage also at k=1,2,3,5,8,all. All questions and multisent=True separately. Macro by article and pooled questions; annotated-set coverage, not logical necessity. Secondary independent 14-feature ridge head trained on full train answers predicts option truth at 0.5 using visible strings only. Compare selected, no text, all, and annotation-only diagnostic access (offline). No thresholds tuned on dev. This is not an LLM benchmark.',
        arms=ARMS,primary='BM25 top3. Compare lazy shared article index+on-demand sentence encoding to full upfront per-sentence native tokenization+send only newly needed selected fields (eager). Per-document median of 5 shuffled complete pipelines; same receiver output and exact same lazy/eager payload. Separate per question rebuilds source; index reuses static lexical index only and resends source ID and selected sentences per question; full sends the full table once with exact same mappings for output. Additional rankers also timed. Receiver needs only protocol and common tokenizer. IDs, questions, all answer options, source ID, offsets, sentence indices and mappings count. No claims of information-theoretic lower bounds.',
        timing='Warm tokenizer, end-to-end from raw article and incremental questions to matched materialized answers (retrieved sentences and inputs for downstream head). Exclude file I/O, JSON, OS network, training, answer head and offline audit. Time source splitting,index,ranking,article encoding,title and question+options encoding,serialization,receiving,first query and full stream. No future queries read. Native tokenizer per semantic field without special tokens, batch API across sentence fields for eager. Compare actual unsigned LEB128 bytes; also report zlib per stream and per packet, equivalent raw UTF-8 controls. Offline reference rerank, independent wire encoder. Single affinity, no loaded language model. Performance gates before blocks. Paired 2000 article bootstrap ratio, descriptive not independent across repeated questions. No omitted failures.')
def train():
    print('train gate',gate(light=True))
    P.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    start=now()
    d=data.iter_docs('train')
    model=rank.train(d)
    model.update(train_sha=data.sha(data.payload('train')),code=data.digest(ROOT/'multiread_rank.py'))
    dump(MODEL,model)
    print(model['counts'],model['train_docs'],memory(),(now()-start)/1e9)
def assess(row,method,model,k=K):
    p=row['paragraph']
    texts=[s for _,_,s in rank.split(p['text'])]
    idx=rank.Index(rank.split(p['text']),method)
    records=[]
    for z in p['questions']:
        key,q,options=rank.raw_query(z)
        order=idx.rank(q,options,method,model)
        gold=sorted(set(z['sentences_used']))
        assert len(gold)==len(z['sentences_used']) and gold and min(gold)>=0 and max(gold)<len(texts)
        chosen=sorted(order[:k])
        expected=[bool(a['isAnswer']) for a in z['answers']]
        assert len(expected)>0
        options_by_type={'selected':chosen,'empty':[],'annotation':gold,'all':list(range(len(texts)))}
        preds={name:rank.answer([texts[i] for i in inds],q,options,model) for name,inds in options_by_type.items()}
        records.append(dict(key=key,rank=order,gold=gold,multi=bool(z['multisent']),pred=preds,answers=expected))
    return records

def measure(title,source,queries,model,tok,method,rng,rec,rows):
    import zlib
    samples={a:defaultdict(list) for a in ARMS}
    prefix={a:defaultdict(list) for a in ARMS}
    saved={}
    work={}
    names=ARMS.copy()
    expected=[(title,key,q,opts,tuple((i,*rows[i]) for i in sorted(r['rank'][:K])))
                 for (key,q,opts),r in zip(queries,rec,strict=True)]
    for _ in range(REPS):
        rng.shuffle(names)
        for arm in names:
            out,packets,w,phases,cuts=wire.deliver(title,source,iter(queries),model,tok,method,arm,K)
            assert out==expected,(title,method,arm)
            if arm in saved:
                assert packets==saved[arm] and w==work[arm]
            else:saved[arm]=packets;work[arm]=w
            for name,dt in phases.items():samples[arm][name].append(dt)
            for j,(dt,*_) in enumerate(cuts,1):prefix[arm][j].append(dt)
    assert saved['lazy']==saved['eager'] and saved['separate']==saved['index']
    out={}
    for arm,packets in saved.items():
        raw=b''.join(packets)
        w=work[arm]
        assert w['bytes']==len(raw)==sum(w[k] for k in ('static_bytes','query_bytes','evidence_bytes','mapping_bytes'))
        out[arm]=dict(sha=data.sha(raw),work=w,ns={k:median(v) for k,v in samples[arm].items()},
               prefix_ns=[median(v) for v in prefix[arm].values()],packet_sizes=[len(b) for b in packets],
               zlib=len(zlib.compress(raw)),packet_zlib=sum(len(zlib.compress(b)) for b in packets))
    return out

def one(doc,tok,model,rng):
    title=doc['id']
    source=doc['paragraph']['text']
    rows=rank.split(source)
    queries=[rank.raw_query(q) for q in doc['paragraph']['questions']]
    assert queries and len(rows)>=1
    report=dict(id=title,source=data.sha(source.encode('utf8')),sentences=len(rows),raw_chars=len(source),
                queries=len(queries),options=sum(len(z[2]) for z in queries),methods={})
    methods=METHODS.copy()
    rng.shuffle(methods)
    for method in methods:
        rec=assess(doc,method,model)
        report['methods'][method]=dict(records=rec,arms=measure(title,source,queries,model,tok,method,rng,rec,rows))
    return report

def run():
    assert json.loads(LOCK.read_text(encoding='utf8'))['protocol']==config()
    initial=gate(True)
    print('startup',initial)
    train_hashes={data.sha(x['paragraph']['text'].encode('utf8')) for x in data.iter_docs('train')}
    model=json.loads(MODEL.read_text())
    start=now()
    tok=tokenizers.Tokenizer.from_file(str(TOKEN))
    warm=now()-start
    print('tokenizer',warm,memory())
    raw=data.payload('dev')
    print('dev sha',data.sha(raw))
    docs=data.iter_docs('dev')
    counts=Counter()
    notices=[]
    seen=set()
    gates=[]
    rng=random.Random(SEED)
    with TRACE.open('w',encoding='utf8',newline='\n') as sink:
        for i,doc in enumerate(docs):
            if i%10==0:
                state=gate(True,light=True)
                gates.append([i,*state])
                print(i,counts,state,flush=True)
            p=doc['paragraph']
            h=data.sha(p['text'].encode('utf8'))
            counts.update(raw_docs=1,raw_queries=len(p['questions']))
            if h in train_hashes or h in seen:
                counts['train_overlap' if h in train_hashes else 'duplicate']+=1
                notices.append([i,doc['id'],'duplicate'])
                continue
            seen.add(h)
            try:row=one(doc,tok,model,rng)
            except (AssertionError,TypeError,ValueError,IndexError,KeyError) as why:
                import traceback
                counts['failed']+=1
                notices.append([i,doc['id'],type(why).__name__,str(why)[:130],traceback.format_exc()[-340:]])
                continue
            sink.write(json.dumps(row,separators=(',',':'))+'\n')
            counts.update(docs=1,questions=row['queries'],sentences=row['sentences'],options=row['options'],
                single=int(row['queries']==1),multi=sum(t['multi'] for t in row['methods']['bm25']['records']))
    out=dict(lock=data.digest(LOCK),trace=data.digest(TRACE),dev_sha=data.sha(raw),counts=counts,notices=notices,
        gates=gates,initial=initial,tokenizer_load_ns=warm,memory=memory(),wall=(now()-start)/1e9)
    dump(OUT,out)
    print(counts,notices[:2],out['memory'])

if __name__=='__main__':
    if sys.argv[1]=='train':train()
    elif sys.argv[1]=='freeze':
        assert not LOCK.exists() and not (data.CACHE/'dev.json').exists()
        dump(LOCK,dict(frozen_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),protocol=config()))
        print(data.digest(LOCK))
    elif sys.argv[1]=='run':run()
    else:raise ValueError()
