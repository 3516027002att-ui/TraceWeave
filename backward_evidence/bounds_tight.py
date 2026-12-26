"""Length-aware quantized upper bounds and sum-order controls for frozen BM25.

python -B resource_run.py resource_bounds_tight.json bounds_tight.py
"""
import gc
import json
import math
import random
import statistics
import sys
from collections import Counter, defaultdict
from heapq import nlargest
from pathlib import Path
import psutil
from time import perf_counter_ns as now
import bounds_bm25 as first
import natural_ref as nr

BASE=Path(__file__).resolve().parent
K=first.K
REP=9
ANCHOR=80
QF=16
MAX_QI=16
LIMIT=65535
MAX_F=math.ceil(2.2*QF)
assert sys.byteorder=='little' and sys.int_info.bits_per_digit==30

class Packed:
    def __init__(self):
        self.b={}
        self.entries=0
        self.updates=0
        self.maxlen=0

    def update(self,i,tf):
        shift=i*16
        dl=sum(tf.values())
        self.maxlen=max(self.maxlen,dl)
        norm=.3+.9*dl/ANCHOR
        assert i<4096 and dl<=4096
        for x,f in tf.items():
            coeff=math.ceil(f*2.2*QF/(f+norm))
            self.b[x]=self.b.get(x,0)|(coeff<<shift)
            self.entries+=1
            self.updates+=4*((shift+coeff.bit_length()+29)//30)

    def summary(self):
        return {'terms':len(self.b),'entry_writes':self.entries,'limb_write_approx':self.updates,
            'payload_bytes':4*sum((v.bit_length()+29)//30 for v in self.b.values()),
            'extra_python_bytes':sys.getsizeof(self.b)+sum(sys.getsizeof(v) for v in self.b.values())}

def makebounds(pack,p,measure=False):
    pairs,n,avg=p
    if not pairs:
        return [0]*n,1,0
    # The separate sum of integer weights is checked against the lane budget exactly.
    maxqi=int((LIMIT//MAX_F-len(pairs))/sum(w for _,w in pairs))
    qi=min(MAX_QI,maxqi)
    if qi<1:
        return None,0,0
    value=0
    budget=0
    while True:
        value=0
        budget=0
        for x,w in pairs:
            wij=math.ceil(w*qi)
            budget+=wij*MAX_F
            value+=pack.b[x]*wij
        if budget<=LIMIT:
            break
        qi-=1
        if qi<1:
            return None,0,0
    # Exact real-arithmetic inequality g(avg)/g(anchor) <= max(1,avg/anchor).
    correction=max(1.,avg/ANCHOR)
    return memoryview(value.to_bytes(2*n,'little')).cast('H'),correction/(QF*qi),qi

def quantized(ix,pack,p,measure=False):
    pairs,n,avg=p
    if not pairs:
        result=[(0,i) for i in range(n-1,max(-1,n-1-K),-1)]
        return (result,Counter()) if measure else result
    acc,sc,qi=makebounds(pack,p)
    if acc is None:
        result=first.posting(ix,p)
        return (result,Counter(fallback=1)) if measure else result
    ids=sorted(range(n-1,-1,-1),key=acc.__getitem__,reverse=True)
    top=[]
    nd=0
    for i in ids:
        if len(top)==K and acc[i]*sc+first.EPS<top[-1][0]:
            break
        if not acc[i]:
            if len(top)==K:
                break
            top.append((0,i))
            continue
        score=first.direct(ix.tf[i],ix.dl[i],avg,pairs)
        nd+=1
        if len(top)<K or (score,i)>top[-1]:
            top.append((score,i))
            top.sort(reverse=True)
            if len(top)>K:
                top.pop()
    if not measure:
        return top
    for i,value in enumerate(acc):
        assert value*sc+first.EPS>=first.direct(ix.tf[i],ix.dl[i],avg,pairs)
    counts=Counter(index_planes=len(pairs),upper_bounds=n,exact_docs=nd,forward_checks=nd*len(pairs),
        exact_terms=sum(x in ix.tf[i] for i in ids[:nd] for x,_ in pairs),
        plane_payload_bytes=sum(4*((pack.b[x].bit_length()+29)//30) for x,w in pairs))
    counts['qi_'+str(qi)]=1
    return top,counts

def repair(ix,pack,p,measure=False):
    pairs,n,avg=p
    s=[0.]*n
    norms=[1.2*(.25+.75*d/avg) for d in ix.dl]
    for x,w in pairs:
        for i,f in ix.post[x]:
            s[i]+=w*f*2.2/(f+norms[i])
    if n<K:
        ids=list(range(n))
    else:
        cutoff=nlargest(K,s)[-1]-2*first.EPS
        ids=[i for i,v in enumerate(s) if v>=cutoff]
    ans=nlargest(K,((first.direct(ix.tf[i],ix.dl[i],avg,pairs) if s[i]>0 else 0,i) for i in ids))
    if not measure:
        return ans
    assert all(abs(v-first.direct(ix.tf[i],ix.dl[i],avg,pairs))<=first.EPS for i,v in enumerate(s))
    pos=[i for i in ids if s[i]>0]
    return ans,Counter(postings_read=sum(len(ix.post[x]) for x,_ in pairs),recomputed_docs=len(pos),
           forward_checks=len(pos)*len(pairs),recomputed_terms=sum(x in ix.tf[i] for i in pos for x,_ in pairs))

def run_posting(ix,pack,p):
    return first.posting(ix,p)
def run_fast(ix,pack,p):
    return first.posting_fast(ix,p)
def run_full(ix,pack,p):
    return first.full(ix,p)
def compact(ix,pack,p):
    """Avoid allocating a norm per article if the common term list is short."""
    pairs,n,avg=p
    partial=[None]*n
    norms=[1.2*(.25+.75*d/avg) for d in ix.dl]
    for x,w in pairs:
        for i,f in ix.post[x]:
            v=w*f*2.2/(f+norms[i])
            if partial[i] is None:
                partial[i]=[v]
            else:
                partial[i].append(v)
    return nlargest(K,((sum(v) if v else 0,i) for i,v in enumerate(partial)))
METHODS={'postings':run_posting,'postings_fast':run_fast,'quantized':quantized,
         'repaired':repair,'compact_postings':compact,'full':run_full}

def stress():
    rng=random.Random(414)
    t=0
    for n in [1,2,7,8,9,12,17,31,33,64,127]:
        ix=first.Index()
        pk=Packed()
        for i in range(n):
            text='甲乙'*rng.randint(1,700) if n%2 else '甲乙'
            if i%3==0:
                text+='丙丁'
            f=nr.terms(text)
            ix.put(f)
            pk.update(i,f)
        for q in ['甲乙','丙丁','甲乙丙丁','没有','']:
            p=first.prepare(ix,q)
            ref=first.full(ix,p)
            assert quantized(ix,pk,p,True)[0]==repair(ix,pk,p,True)[0]==ref
            t+=1
    return t

def main():
    begin=now()
    manifest,lookup=first.prepare_corpus()
    stress_n=stress()
    results={'script_sha256':nr.sha(Path(__file__).read_bytes()),'dependency_sha256':nr.sha(Path(first.__file__).read_bytes()),
          'anchor':ANCHOR,'tf_scale':QF,'max_idf_scale':MAX_QI,'epsilon':first.EPS,
          'rank_tie':'larger historical index wins. Naive += untrusted, reported separately.',
          'timing':'CPU only. Queries run online on each growing historical index. Soft first-touch timing = first call after query IDF preparation in randomized method order. Warm = median of 9 repeated identical inputs per query in random method order. Stages exclude one another. Cold wall includes previously cached HTML, body validation and all timings and checks.',
          'stress_cases':stress_n,'phases':{}}
    built=Counter()
    metrics={phase:defaultdict(Counter) for phase in nr.TIMES}
    timings={phase:defaultdict(list) for phase in nr.TIMES}
    cold={phase:defaultdict(list) for phase in nr.TIMES}
    prep={phase:[] for phase in nr.TIMES}
    indexcost=[]
    rng=random.Random(712)
    for di,src in enumerate(manifest['sources']):
        tick=now()
        doc=nr.parse(nr.getraw(src['url'],src['cache_name']))
        assert nr.body_hash(doc)==src['text_sha256']
        built['source']+=now()-tick
        ix=first.Index()
        pk=Packed()
        labels={}
        for label,text in doc.items():
            for row,phase,msg in first.get_cases(di,label,text,lookup):
                tick=now()
                p=first.prepare(ix,msg)
                prep[phase].append(now()-tick)
                seq=list(METHODS)
                rng.shuffle(seq)
                spec={}
                for tag in seq:
                    f=METHODS[tag]
                    tick=now()
                    ans=f(ix,pk,p)
                    elapsed=now()-tick
                    cold[phase][tag].append(elapsed)
                    spec[tag]=ans
                values={z:[] for z in METHODS}
                for rep in range(REP):
                    rng.shuffle(seq)
                    for tag in seq:
                        f=METHODS[tag]
                        tick=now()
                        f(ix,pk,p)
                        values[tag].append(now()-tick)
                ref=spec['full']
                true=labels[row['gold']]
                assert int(true in [i for u,i in ref])==row[phase]['methods']['bm25_scan'][2][0]
                for tag in seq:
                    m=metrics[phase][tag]
                    timings[phase][tag].append(statistics.median(values[tag]))
                    m['queries']+=1
                    m['equal_scores']+=int(ref==spec[tag])
                    m['equal_order']+=int([v[1] for v in ref]==[v[1] for v in spec[tag]])
                    if tag!='postings_fast':
                        assert ref==spec[tag]
                for tag in ('repaired','quantized'):
                    ans,measures=METHODS[tag](ix,pk,p,True)
                    assert ans==ref
                    metrics[phase][tag].update(measures)
            labels[label]=len(labels)
            tick=now()
            tf=nr.terms(nr.mask(text))
            built['terms']+=now()-tick
            tick=now()
            ix.put(tf)
            built['base']+=now()-tick
            tick=now()
            pk.update(len(labels)-1,tf)
            built['auxiliary']+=now()-tick
        indexcost.append(pk.summary())
    results['build_ms']={tag:v/1e6 for tag,v in built.items()}
    results['index']={k:{'sum':sum(d[k] for d in indexcost),'max':max(d[k] for d in indexcost)} for k in indexcost[0]}
    for phase in nr.TIMES:
        stats={}
        for tag in METHODS:
            stats[tag]=dict(**metrics[phase][tag],first=first.summary(cold[phase][tag]),warm=first.summary(timings[phase][tag]))
            v=stats[tag]
            print(phase,tag,v['first']['sum_ms'],v['warm']['sum_ms'],v['warm']['p50_us'],v['warm']['p90_us'],v['equal_scores'],flush=True)
        results['phases'][phase]={'prepare':first.summary(prep[phase]),'methods':stats}
    results['wall_s']=(now()-begin)/1e9
    results['peak_process_mib']=getattr(psutil.Process().memory_info(),'peak_wset',0)/1048576
    nr.dump(BASE/'bounds_tight_results.json',results)
    print(results['build_ms'],results['index'],results['wall_s'],results['peak_process_mib'],flush=True)
if __name__=='__main__':
    main()
