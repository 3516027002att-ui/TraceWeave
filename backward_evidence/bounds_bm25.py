"""Exact historical BM25 top-8 on frozen natural_ref input. Python 3.12, CPU only.

python -B resource_run.py resource_bounds_bm25.json bounds_bm25.py

The output ranks by descending (score, history index). The query text is masked.
No labels in any scorer. Builds use only terms already observed in this law.
"""
from collections import Counter, defaultdict
import gc
from heapq import nlargest
from pathlib import Path
import json
import math
import platform
import random
import re
import statistics
import struct
import sys
from time import perf_counter_ns as now
import psutil
import natural_ref as nr

BASE=Path(__file__).resolve().parent
K=8
SCALE=64
LANE=20
MASK=(1<<LANE)-1
REPS=7
EPS=1e-8

class Index:
    def __init__(self):
        self.tf=[]
        self.dl=[]
        self.total=0
        self.post=defaultdict(list)
        self.packed={}
        self.maxf={}
        self.payload_writes=0
        self.entries=0

    def put(self, tf):
        i=len(self.tf)
        self.tf.append(tf)
        length=sum(tf.values())
        self.dl.append(length)
        self.total+=length
        for x,f in tf.items():
            self.post[x].append((i,f))

    def extra(self, tf, bucketed):
        i=len(self.tf)-1
        shift=i*LANE
        for x,f in tf.items():
            b=0 if not bucketed or f==1 else 1 if f<4 else 2
            key=(x,b) if bucketed else x
            self.maxf[key]=max(f,self.maxf.get(key,0))
            self.packed[key]=self.packed.get(key,0)|(1<<shift)
            self.payload_writes+=(shift//30+1)*4
            self.entries+=1

    def stats(self):
        return dict(docs=len(self.dl), terms=len(self.post), postings=sum(map(len,self.post.values())),
            planes=len(self.packed), plane_limbs_bytes=sum(4*((a.bit_length()+29)//30) for a in self.packed.values()),
            packed_update_written_limb_bytes=self.payload_writes,
            extra_python_bytes_approx=sys.getsizeof(self.packed)+sys.getsizeof(self.maxf)+sum(sys.getsizeof(v) for v in self.packed.values())
              +sum(sys.getsizeof(k) for k in self.packed if isinstance(k,tuple))*2)

def prepare(index,msg):
    n=len(index.dl)
    avg=index.total/n or 1
    q=sorted((x for x in nr.terms(msg) if x in index.post),key=lambda x:(len(index.post[x]),x))
    pairs=[(x,math.log1p((n-len(index.post[x])+.5)/(len(index.post[x])+.5))) for x in q]
    return pairs,n,avg

def direct(tf,dl,avg,pairs):
    norm=1.2*(.25+.75*dl/avg)
    return sum(idf*tf[x]*2.2/(tf[x]+norm) for x,idf in pairs if x in tf)

def full(ix,p):
    pairs,n,avg=p
    return nlargest(K,((direct(ix.tf[i],ix.dl[i],avg,pairs),i) for i in range(n)))

def posting(ix,p):
    """Strong exact term-at-a-time baseline. Python 3.12 sum is compensated."""
    pairs,n,avg=p
    partial=[None]*n
    norms=[None]*n
    for x,idf in pairs:
        for i,f in ix.post[x]:
            if partial[i] is None:
                partial[i]=[]
                norms[i]=1.2*(.25+.75*ix.dl[i]/avg)
            partial[i].append(idf*f*2.2/(f+norms[i]))
    return nlargest(K,((sum(y) if y else 0,i) for i,y in enumerate(partial)))

def posting_fast(ix,p):
    """Strong raw += baseline. Report ranks and floating-point departures separately."""
    pairs,n,avg=p
    scores=[0.]*n
    norms=[1.2*(.25+.75*d/avg) for d in ix.dl]
    for x,idf in pairs:
        for i,f in ix.post[x]:
            scores[i]+=idf*f*2.2/(f+norms[i])
    return nlargest(K,((v,i) for i,v in enumerate(scores)))

def plain_bounds(ix,p):
    pairs,n,avg=p
    arr=[0]*n
    for x,w in pairs:
        upper=math.ceil(w*2.2*SCALE)
        for i,_ in ix.post[x]:
            arr[i]+=upper
    return arr

def planes(ix,p,bucketed,stats=False):
    pairs,n,avg=p
    acc=0
    maxtotal=0
    read=0
    planes=0
    for x,w in pairs:
        maximum=0
        keys=((x,0),(x,1),(x,2)) if bucketed else (x,)
        for key in keys:
            plane=ix.packed.get(key)
            if not plane:
                continue
            f=ix.maxf[key]
            upper=math.ceil((w*f*2.2/(f+.3))*SCALE)
            maximum=max(maximum,upper)
            acc+=plane*upper
            if stats:
                planes+=1
                read+=4*((plane.bit_length()+29)//30)
        maxtotal+=maximum
    if maxtotal>MASK:
        raise OverflowError('Increase LANE or use exact postings')
    # Two 20-bit lanes in each group of five bytes. No term mixing or carries.
    buf=acc.to_bytes((n+1)//2*5,'little')
    out=[]
    for a,b in struct.iter_unpack('<IB',buf):
        out.append(a&MASK)
        out.append((a>>LANE)+(b<<12))
    if n&1:
        out.pop()
    if stats:
        return out,planes,read,maxtotal
    return out

def rerank(ix,p,ub,stats=False):
    pairs,n,avg=p
    ranked=sorted(range(n-1,-1,-1),key=ub.__getitem__,reverse=True)
    best=[]
    evaluated=0
    nz=0
    for i in ranked:
        if len(best)==K and ub[i]/SCALE+EPS < best[-1][0]:
            break
        if not ub[i]:
            if len(best)==K:
                break
            best.append((0,i))
            continue
        score=direct(ix.tf[i],ix.dl[i],avg,pairs)
        evaluated+=1
        if stats:
            nz+=sum(x in ix.tf[i] for x,_ in pairs)
        if len(best)<K or (score,i)>best[-1]:
            best.append((score,i))
            best.sort(reverse=True)
            if len(best)>K:
                best.pop()
    if stats:
        return best,evaluated,nz
    return best

def bounds_plain(ix,p):
    return rerank(ix,p,plain_bounds(ix,p))

def bounds_one(ix,p):
    return rerank(ix,p,planes(ix,p,False))

def bounds_three(ix,p):
    return rerank(ix,p,planes(ix,p,True))

METHODS={'full':full,'postings':posting,'postings_fast':posting_fast,'plain':bounds_plain,
         'packed_one':bounds_one,'packed_three':bounds_three}

def capture(method,fun,ix,p,target,ref,c,flags):
    pairs,n,avg=p
    m=c[method]
    m['queries']+=1
    df=sum(len(ix.post[x]) for x,_ in pairs)
    if method in ('plain','packed_one','packed_three'):
        if method=='plain':
            ub=plain_bounds(ix,p)
            m['postings_read']+=df
        else:
            ub,used,read,maxtotal=planes(ix,p,method=='packed_three',True)
            m['packed_planes_read']+=used
            m['plane_payload_bytes']+=read
            m['max_lane_budget']=max(m['max_lane_budget'],maxtotal)
        truth=[direct(ix.tf[i],ix.dl[i],avg,pairs) for i in range(n)]
        assert all(v/SCALE+EPS>=s for v,s in zip(ub,truth))
        answer,b,nonzero=rerank(ix,p,ub,True)
        m['upper_bounds']+=n
        m['exact_docs']+=b
        m['forward_checks']+=b*len(pairs)
        m['exact_term_contributions']+=nonzero
        m['positive_ub']+=sum(v>0 for v in ub)
        assert answer==fun(ix,p)
    else:
        answer=fun(ix,p)
        m['exact_term_contributions']+=df
        if method=='full':
            m['forward_checks']+=n*len(pairs)
            m['exact_docs']+=n
        else:
            m['postings_read']+=df
            m['exact_docs']+=sum(bool(v) for v in (any(x in t for x,_ in pairs) for t in ix.tf))
    actual=[i for s,i in answer]
    correct=actual==[i for s,i in ref]
    m['exact_rank_matches']+=int(correct)
    m['exact_score_matches']+=int(ref==answer)
    m['target_hits']+=int(target in actual)
    if method!='postings_fast':
        assert ref==answer, (method,answer,ref)
    if not correct:
        flags.append((method,p[1],actual,[i for s,i in ref]))
    return answer

def summary(samples):
    order=sorted(samples)
    return dict(count=len(order),sum_ms=round(sum(order)/1e6,4),
        avg_us=round(statistics.mean(order)/1e3,3),p50_us=round(statistics.median(order)/1e3,3),
        p90_us=round(order[math.ceil(.9*len(order))-1]/1e3,3))

def verify_edge():
    rng=random.Random(911)
    passed=0
    for n in (1,3,7,8,9,17,31,32,33,99):
        for pfx in ('','甲乙','甲乙甲丙','甲乙甲丙丙丁甲丙','法国','量子'):
            docs=[('甲乙' if n%2 else '甲乙'*rng.randint(1,15)) if j%5 else '甲乙甲丙丙丁'*3 for j in range(n)]
            if pfx=='量子':
                docs=['']*n
            for mode in (False,True):
                ix=Index()
                for text in docs:
                    f=nr.terms(text)
                    ix.put(f)
                    ix.extra(f,mode)
                p=prepare(ix,pfx)
                ref=full(ix,p)
                assert ref==posting(ix,p)==bounds_plain(ix,p)
                assert ref==(bounds_three if mode else bounds_one)(ix,p)
            passed+=1
    return passed

def prepare_corpus():
    manifest=json.loads((BASE/'natural_ref_sources.json').read_text(encoding='utf8'))
    original=json.loads((BASE/'natural_ref_rows.json').read_text(encoding='utf8'))
    saved=json.loads((BASE/'resource_natural_ref.json').read_text(encoding='utf8'))
    assert manifest['script_sha256']==nr.sha((BASE/'natural_ref.py').read_bytes())
    for f,h in saved['hashes'].items():
        assert nr.sha((BASE/f).read_bytes())==h
    lookup=defaultdict(list)
    for row in original['rows']:
        lookup[row['doc'],row['src']].append(row)
    return manifest,lookup

def get_cases(did,label,text,lookup):
    for row in lookup[did,label]:
        start=row['offset']+len(row['literal'])
        assert text[row['offset']:start]==row['literal']
        stop=re.search('[。！？\n]',text[start:])
        stop=start+stop.end() if stop else len(text)
        for phase,cut in (('at_reference',start),('sentence_end',stop)):
            msg=nr.mask(text[:cut])
            assert row[phase]['query_signature']==nr.sha(msg.encode())
            yield row,phase,msg

def main():
    if sys.version_info< (3,12):
        raise SystemExit('Use CPython >= 3.12 to replicate compensated sum.')
    t0=now()
    manifest,lookup=prepare_corpus()
    source_ns=now()-t0
    results={'code_sha256':nr.sha(Path(__file__).read_bytes()),'corpus_code_sha256':manifest['script_sha256'],
        'language':'CPython '+platform.python_version(),'k':K,'seed':487,'repetitions':REPS,
        'precision_guard':EPS,'lanes':LANE,'scale':SCALE,
        'edge_cases':verify_edge(),'timing_scope':'First call and warm queries use prepared terms, IDFs and average length. Excludes parsing, source reads, index build, term preparation, verification and diagnostics. Seven interleaved repeats per historical query, query-level median. Warm means repeated identical input, not hardware-cache eviction.',
        'score_accounting':'Postings stores (doc,tf) pairs. Fast += not assumed bit-exact. Counts of exact docs exclude implicit zeros in postings and bounds. Packets are Python integers. Payload bytes = 4 per 30-bit limb, not CPU bus traffic. Packed update counts omit temporary allocation, read traffic and dict overhead. Forward checks include misses. No inference server.'}
    counters={k:defaultdict(Counter) for k in nr.TIMES}
    querycounts={k:Counter() for k in nr.TIMES}
    times={k:defaultdict(list) for k in nr.TIMES}
    warm={k:defaultdict(list) for k in nr.TIMES}
    prep={k:[] for k in nr.TIMES}
    flags=[]
    rows=[]
    metadata=[]
    rng=random.Random(487)
    build=Counter()
    for did,src in enumerate(manifest['sources']):
        tic=now()
        raw=nr.getraw(src['url'],src['cache_name'])
        d=nr.parse(raw)
        assert nr.body_hash(d)==src['text_sha256']
        source_ns+=now()-tic
        ix=Index()
        # Only packed auxiliary data differ. Share the ordinary posting and forward index.
        aux=Index()
        aux.tf=ix.tf
        aux.dl=ix.dl
        aux.post=ix.post
        oracle=nr.Index()
        for label,text in d.items():
            for row,phase,msg in get_cases(did,label,text,lookup):
                counts=querycounts[phase]
                target=oracle.labels[row['gold']]
                assert len(ix.tf)==row['history']
                mark=now()
                p=prepare(ix,msg)
                prep[phase].append(now()-mark)
                pairs,n,avg=p
                counts['queries']+=1
                counts['docs']+=n
                counts['max_N']=max(counts['max_N'],n)
                counts['max_tf']=max(counts['max_tf'],max((ix.maxf[x] for x,_ in pairs),default=0))
                counts['max_query_terms']=max(counts['max_query_terms'],len(pairs))
                counts['query_terms']+=len(pairs)
                if not pairs:
                    counts['no_overlap']+=1
                names=list(METHODS)
                rng.shuffle(names)
                selected={}
                for name in names:
                    index=aux if name=='packed_three' else ix
                    fun=METHODS[name]
                    t=now()
                    ans=fun(index,p)
                    elapsed=now()-t
                    times[phase][name].append(elapsed)
                    selected[name]=ans
                run={name:[] for name in names}
                for _ in range(REPS):
                    rng.shuffle(names)
                    for name in names:
                        index=aux if name=='packed_three' else ix
                        fun=METHODS[name]
                        t=now()
                        fun(index,p)
                        run[name].append(now()-t)
                for name in names:
                    warm[phase][name].append(statistics.median(run[name]))
                orders,_,scores,_=oracle.rank(msg)
                reference=[(scores[i],i) for i in orders['bm25_scan'][:K]]
                assert (target in [i for s,i in reference])==bool(row[phase]['methods']['bm25_scan'][2][0])
                if len(scores)>K:
                    z=sorted(scores.values(),reverse=True)
                    counts['tied_cutoff']+=int(z[K-1]==z[K])
                    counts['positive_tied_cutoff']+=int(z[K-1]==z[K] and z[K]>0)
                for name,fun in METHODS.items():
                    index=aux if name=='packed_three' else ix
                    ans=capture(name,fun,index,p,target,reference,counters[phase],flags)
                    assert ans==selected[name]
                rows.append(dict(doc=did,source=label,offset=row['offset'],phase=phase,
                   top8=[i for s,i in reference],fast_score_matches=reference==selected['postings_fast'],
                   fast_rank_matches=[i for s,i in reference]==[i for s,i in selected['postings_fast']],
                   gold_index=target,query_sig=nr.sha(msg.encode())))
            t=now()
            f=nr.terms(nr.mask(text))
            build['terms_ns']+=now()-t
            t=now()
            ix.put(f)
            build['base_ns']+=now()-t
            t=now()
            ix.extra(f,False)
            build['one_ns']+=now()-t
            t=now()
            aux.extra(f,True)
            build['three_ns']+=now()-t
            oracle.put(label,text)
        metadata.append(dict(doc=did,title=src['title'],one=ix.stats(),three=aux.stats()))
    results['source_verify_parse_ms']=source_ns/1e6
    results['build_ms']={k[:-3]:round(v/1e6,3) for k,v in build.items()}
    results['phases']={}
    for phase in nr.TIMES:
        methods={}
        for name in METHODS:
            summary_counts=dict(counters[phase][name])
            methods[name]={**summary_counts,'first_query':summary(times[phase][name]),'warm':summary(warm[phase][name])}
        results['phases'][phase]={'counts':dict(querycounts[phase]),'prepare':summary(prep[phase]),'methods':methods}
        print(phase,dict(querycounts[phase]),flush=True)
        for k,m in methods.items():
            print(k,m['exact_rank_matches'],m['exact_score_matches'],m['exact_docs'],m['exact_term_contributions'],
                m['first_query']['sum_ms'],m['warm']['sum_ms'],flush=True)
    results['index']={}
    for name in ['one','three']:
        results['index'][name]={k:{'sum':sum(x[name][k] for x in metadata),'max':max(x[name][k] for x in metadata)}
            for k in metadata[0][name]}
    results['index_by_law']=metadata
    results['rank_discrepancies']=flags
    results['wall_s']=(now()-t0)*1e-9
    results['peak_process_mib']=getattr(psutil.Process().memory_info(),'peak_wset',0)/1048576
    print(results['build_ms'],results['peak_process_mib'],results['wall_s'],flush=True)
    nr.dump(BASE/'bounds_results.json',results)
    nr.dump(BASE/'bounds_checks.json',{'history_doc_ids':'zero-based rank within the already completed history','rows':rows})
if __name__=='__main__':
    main()
