"""On-demand packed BM25 bounds, compared with unmodified strict posting scans.
python -B resource_run.py resource_bounds_lazy.json bounds_lazy.py
"""
import math
import random
import json
import sys
from collections import Counter,defaultdict
from pathlib import Path
import psutil
from time import perf_counter_ns as now
import statistics
import natural_ref as nr
import bounds_bm25 as base
import bounds_tight as tight

class Lazy:
    def __init__(self):
        self.b={}
        self.read={}
        self.access=0
        self.writes=0
        self.limb_write=0
    def extend(self,ix,p):
        for x,w in p[0]:
            post=ix.post[x]
            start=self.read.get(x,0)
            stop=len(post)
            if start==stop:
                continue
            self.read[x]=stop
            self.access+=stop-start
            self.writes+=1
            z=self.b.get(x,0)
            for j in range(start,stop):
                i,f=post[j]
                coeff=math.ceil(f*2.2*tight.QF/(f+(.3+.9*ix.dl[i]/tight.ANCHOR)))
                z|=coeff<<(i*16)
            self.b[x]=z
            self.limb_write+=4*((z.bit_length()+29)//30)
    def size(self):
        return sys.getsizeof(self.b)+sys.getsizeof(self.read)+sum(sys.getsizeof(v) for v in self.b.values())

def run():
    start=now()
    manifest,lookup=base.prepare_corpus()
    rng=random.Random(102)
    res={'hashes':{f:nr.sha((nr.BASE/f).read_bytes()) for f in ['bounds_bm25.py','bounds_tight.py','bounds_lazy.py']},
         'scope':'Each time point has its own cache reset per law. No reuse across time points. Counts include only historical postings advanced on demand. Cold contains first-use updates. Warm includes cache version checks. Single process. All 243 × 2 compared to full row scores.',
         'phases':{}}
    info={key:Counter() for key in nr.TIMES}
    xs={key:defaultdict(list) for key in nr.TIMES}
    for di,src in enumerate(manifest['sources']):
        d=nr.parse(nr.getraw(src['url'],src['cache_name']))
        assert nr.body_hash(d)==src['text_sha256']
        ix=base.Index()
        caches={key:Lazy() for key in nr.TIMES}
        for label,txt in d.items():
            for row,phase,msg in base.get_cases(di,label,txt,lookup):
                p=base.prepare(ix,msg)
                cache=caches[phase]
                counters=info[phase]
                counters['queries']+=1
                seen=xs[phase]
                for first in range(2):
                    if first==0:
                        eager=rng.random()<.5
                        if eager:
                            t=now()
                            ref=base.posting(ix,p)
                            seen['first_postings'].append(now()-t)
                        t=now()
                        cache.extend(ix,p)
                        m=now()
                        actual=tight.quantized(ix,cache,p)
                        e=now()
                        seen['first_lazy_update'].append(m-t)
                        seen['first_lazy_total'].append(e-t)
                        if not eager:
                            t=now()
                            ref=base.posting(ix,p)
                            seen['first_postings'].append(now()-t)
                    else:
                        warm={'lazy':[],'postings':[]}
                        for _ in range(7):
                            seq=['lazy','postings']
                            rng.shuffle(seq)
                            for k in seq:
                                if k=='lazy':
                                    t=now()
                                    cache.extend(ix,p)
                                    tight.quantized(ix,cache,p)
                                    warm[k].append(now()-t)
                                else:
                                    t=now()
                                    base.posting(ix,p)
                                    warm[k].append(now()-t)
                        for k,v in warm.items():
                            seen['warm_'+k].append(statistics.median(v))
                assert actual==ref==base.full(ix,p)
                counters['verified']+=1
            ix.put(nr.terms(nr.mask(txt)))
        for phase,cache in caches.items():
            stats=info[phase]
            stats['used_terms']+=len(cache.b)
            stats['postings_advanced']+=cache.access
            stats['updated_term_batches']+=cache.writes
            stats['max_extra_python_bytes']=max(stats['max_extra_python_bytes'],cache.size())
            stats['batch_final_limb_bytes']+=cache.limb_write
    for phase in nr.TIMES:
        ans=res['phases'][phase]={'counts':dict(info[phase]),'times':{k:base.summary(v) for k,v in xs[phase].items()}}
        print(phase,ans)
    res['wall_s']=(now()-start)*1e-9
    res['peak_process_mib']=getattr(psutil.Process().memory_info(),'peak_wset',0)/1048576
    nr.dump(nr.BASE/'bounds_lazy_results.json',res)
if __name__=='__main__':
    run()
