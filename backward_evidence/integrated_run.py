"""Pre-registered end-to-end replay for OWA/depth-3. No model forward pass."""
from pathlib import Path
import argparse, hashlib, json, platform, random, statistics, tracemalloc
from time import perf_counter_ns as ns
from collections import Counter,defaultdict
from integrated_logic import LEVELS,METHODS,batch,spans
from integrated_check import audit,fingerprints,overlap,challenge
from proofext_fetch import CACHE,fetch
from seam_core import tokenizer,SHA
from tokenizers import __version__

BASE=Path(__file__).resolve().parent
LOCK=BASE/'integrated_lock.json'
FILES=['integrated_logic.py','integrated_run.py','integrated_check.py','seam_core.py',
       'temporal_logic.py','proofext_logic.py','proofext_audit.py','proofext_fetch.py',
       'temporal_eval.py','probe.py','evidence_units.py']
SEED=700193
KS=[1,4,8,16]
REPS=7
def sha(b):return hashlib.sha256(b).hexdigest()
def protocol():
    return dict(files={x:sha((BASE/x).read_bytes()) for x in FILES},
        task='Controlled OWA/depth-3 only. Document in memory up to last request. A query has visible source ordinal t and raw text. Batch may inspect all deadlines. No future fact may be active at t.',
        contract='answer: two signed status slots. proof: earliest ordinal and a reproducible first-witness DAG per supported sign, no minimum depth promise. history: first proof and ALL singleton + inclusion-minimal double source absence intervals through that deadline, end t+1 for still open. Proof and history include all referenced sentence ID lists, byte-level tokenizer IDs and absolute Unicode character offsets including sentence-initial space. No absolute ID rank. Copy bytes to each consumer.',
        setting='No knowledge of gold. Input above excludes official metadata. Positive signed Horn fixed point. Main load takes k random questions without replacement before wrap, one full deadline then uniform on second half of the text, nested k. K=1 also equals one private document per reader. No assertion of concurrent OS throughput.',
        methods=list(METHODS),levels=list(LEVELS),ks=KS,seed=SEED,
        additional='At K=8 compare final-only and repeated-identical final question on the same source. No sharing across documents except pure words / sentence encoding in respective dictionary controls. Bounded 4096 entries, initially empty for each corpus pass. cold words resets per document. Timing excludes model inference, dataset I/O, tokenizer initialization, correctness checks and profiling. Include segmentation, query and theory parsing, derivation, evidence tokenization, source mapping, serialization. Main timing on uniform seeded subset of at most 192 documents, repeats shuffled, use medians plus paired time ratio per repetition. Profile independent CPython memory excluding Rust. Full counts and byte comparisons all documents.',
        tests='Require all final questions against official representations and labels, independent transversals of minimal supports on every attainable signed atom at every change, all queries again at a random prefix, all source tokens against native full encodings. Every returned DAG replayed on official clauses. Five adversarial cases. Primary failure criterion: any byte mismatch or proof invalid. No performance target. Keep all failed costs and negative effects. Report depth-5 overlaps.',
        count_rule='No dropping examples; time only is sampled. Eager encodes full document only if at least one source is requested. Structural proxy metrics not FLOPs. Cache hits include Python dictionaries only, not the native tokenizer internal cache.',
        repeats=REPS,tokenizer=SHA,tokenizers=__version__,dev='37954755dd4048a38f242cad183f32668e11ed1d69bff4aedbb9fad1dd9eca46')
def save(path,z):
    path.write_text(json.dumps(z,ensure_ascii=False,indent=1)+'\n',encoding='utf8')
def source(stage):
    path,meta=fetch('OWA/depth-3/meta-'+stage+'.jsonl')
    if stage=='dev':assert meta['sha256']==protocol()['dev']
    return path,meta
def sample(text,qs,rng):
    n=text.count('.')
    rng.shuffle(qs)
    return [(n if j==0 else rng.randint((n+1)//2,n),qs[j%len(qs)]) for j in range(max(KS))]
def prepare(stage,tk):
    path,meta=source(stage)
    docs=[]
    now=[]
    c=Counter()
    memo=defaultdict(dict)
    rng=random.Random(SEED)
    rng2=random.Random(SEED+2)
    for i,l in enumerate(path.open(encoding='utf8')):
        d=json.loads(l)
        audit(d,tk,rng,c,memo)
        now.append(fingerprints(d))
        text=d['theory']
        qs=[q['question'] for q in d['questions'].values()]
        docs.append((text,sample(text,qs,rng2)))
        if i%200==199:print('audit',i+1,c['byte_comparisons'],flush=True)
    return docs,dict(source=meta,counts=c,overlap=overlap(now,stage),challenges=challenge(tk))
def extract(docs,k,style):
    for text,queries in docs:
        n=text.count('.')
        v=queries[:k]
        if style=='final':v=[(n,q) for t,q in v]
        if style=='repeat':v=[queries[0]]*k
        yield text,v
def counters(docs,k,style,level,methods,tk):
    totals={m:Counter() for m in methods}
    mem={m:{} for m in methods}
    output=hashlib.sha256()
    common=Counter()
    for text,queries in extract(docs,k,style):
        q=queries
        common.update(visible_sources=sum(t for t,_ in q),distinct_deadlines=len({t for t,_ in q}),
                      distinct_queries=len(set(q)),distinct_forms=len({v for _,v in q}))
        baseline=None
        for m in methods:
            rows=batch(text,q,level,m,tk,totals[m],mem[m])
            if baseline is None:
                baseline=rows
                for b in rows:
                    output.update(len(b).to_bytes(4,'little'))
                    output.update(b)
            assert baseline==rows,(k,style,level,m)
    for m in methods:totals[m].update(dict_entries=len(mem[m]))
    return dict(common=common,counts=totals,byte_sha256=output.hexdigest())
def timed(batchset,level,methods,tk,rng,reps):
    order=list(methods)
    out={m:[] for m in order}
    for r in range(reps):
        rng.shuffle(order)
        for m in order:
            memo={}
            t0=ns()
            for text,queries in batchset:batch(text,queries,level,m,tk,None,memo)
            out[m].append(round((ns()-t0)*1e-6,4))
    ans={}
    for m,samples in out.items():
        base=out['shared']
        rel=[a/b for a,b in zip(samples,base)]
        ans[m]=dict(ms=round(statistics.median(samples),4),samples=samples,
                    ratio_shared=round(statistics.median(rel),5),wins_shared=sum(z<1 for z in rel))
    return ans
def profile(small,tk):
    out={}
    for level in LEVELS:
        out[level]={}
        for m in METHODS:
            tracemalloc.start()
            cache={}
            for text,q in small:batch(text,q,level,m,tk,None,cache)
            current,peak=tracemalloc.get_traced_memory()
            tracemalloc.stop()
            out[level][m]=dict(python_peak_bytes=peak,retained_bytes=current,entry_count=len(cache))
    return out
def main(stage):
    assert __debug__, 'Run without -O'
    p=protocol()
    if stage=='freeze':
        assert not (CACHE/'OWA-depth-3-meta-test.jsonl').is_file()
        assert not (CACHE/'OWA-depth-3-meta-test.jsonl.raw').is_file()
        assert not LOCK.exists()
        assert json.loads((BASE/'integrated_dev.json').read_text(encoding='utf8'))['protocol']==p
        save(LOCK,p)
        print(sha(LOCK.read_bytes()))
        return
    if stage=='test':
        assert json.loads(LOCK.read_bytes())==p
        print('frozen protocol',sha(LOCK.read_bytes()),flush=True)
    elif stage!='dev':raise ValueError(stage)
    t0=ns()
    tk=tokenizer()
    docs,verified=prepare(stage,tk)
    rng=random.Random(SEED+5)
    sample_ids=sorted(rng.sample(range(len(docs)),min(192,len(docs))))
    small=[docs[j] for j in sample_ids]
    print('validated',verified,flush=True)
    result=dict(stage=stage,protocol=p,verified=verified,
          python=platform.python_version(),sample=sample_ids,
          conditions={},lock_sha=sha(LOCK.read_bytes()) if stage=='test' else None)
    for k,style in [(k,'mixed') for k in KS]+[(8,'final'),(8,'repeat')]:
        batchset=list(extract(small,k,style))
        for level in LEVELS:
            name=f'{style}.{k}.{level}'
            methods=METHODS if level!='answer' else ('private','versions','shared','cone')
            v=counters(docs,k,style,level,methods,tk)
            v['timing']=timed(batchset,level,methods,tk,rng,REPS)
            result['conditions'][name]=v
            print(name,'ms',[(m,round(s['ms'],1)) for m,s in v['timing'].items()],flush=True)
    result['profile']=profile(list(extract(small[:48],16,'mixed')),tk)
    result['duration_s']=round((ns()-t0)*1e-9,2)
    save(BASE/f'integrated_{stage}.json',result)
    print('finished',stage,result['duration_s'],flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['dev','freeze','test'])
    main(parser.parse_args().stage)
