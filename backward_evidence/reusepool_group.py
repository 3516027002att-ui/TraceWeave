"""Schedules see question text only. Greedy group assignment uses inverted lists."""
from collections import defaultdict
from time import perf_counter_ns
from statistics import median
from math import log,sqrt
import hashlib,json,random
from openhop_light import compact,STOP

K=(1,2,4,8)
SEED=228391
SHUFFLES=24
WINDOW=64

def groups(n,k,permutation=None):
    seq=list(range(n)) if permutation is None else permutation
    return [seq[i:i+k] for i in range(0,n,k)]

def schedule(raw,k,window=None):
    # Disjoint windows; no question outside current window affects weights.
    assert window is None or window%k==0
    window=window or len(raw)
    allocations=[]
    comparisons=postings=positive=visited=total_terms=0
    for lo in range(0,len(raw),window):
        high=min(lo+window,len(raw))
        sequences=[sorted(set(compact(q))-STOP) for q in raw[lo:high]]
        inverted=defaultdict(list)
        for i,seq in enumerate(sequences):
            for word in seq:inverted[word].append(i)
        total_terms+=sum(map(len,sequences))
        weights={w:(1+log((1+len(sequences))/(1+len(js))))**2 for w,js in inverted.items()}
        lengths=[sqrt(sum(weights[w] for w in seq)) or 1. for seq in sequences]
        taken=set()
        fallback=0
        for i,seq in enumerate(sequences):
            if i in taken:continue
            taken.add(i)
            row=[i]
            scores=defaultdict(float)
            for word in seq:
                incidence=inverted[word]
                postings+=len(incidence)
                for j in incidence:
                    if j not in taken:
                        scores[j]+=weights[word]
                        visited+=1
            comparisons+=len(scores)
            neighbors=sorted(scores,key=lambda j:(-scores[j]/(lengths[i]*lengths[j]),j))
            take=neighbors[:k-1]
            positive+=len(take)
            row.extend(take)
            taken.update(take)
            while len(row)<k and len(taken)<len(sequences):
                while fallback in taken:fallback+=1
                taken.add(fallback)
                row.append(fallback)
            allocations.append([lo+j for j in row])
    return allocations,dict(seed_groups=len(allocations),term_incidences=total_terms,inverted_visits=postings,
                              additions=visited,positive_comparisons=comparisons,selected_positive=positive)

def derive(raw,benchmark=True):
    n=len(raw)
    out={'natural':{},'random':{},'lexical':{},'window64':{}}
    operations={}
    for k in K:
        out['natural'][k]=groups(n,k)
        out['random'][k]=[]
        for rep in range(SHUFFLES):
            s=list(range(n))
            random.Random(SEED+rep).shuffle(s)
            out['random'][k].append(groups(n,k,s))
        for name,size in [('lexical',None),('window64',WINDOW)]:
            if k==1:
                out[name][k]=out['natural'][k]
                continue
            sched,ops=schedule(raw,k,size)
            out[name][k]=sched
            assert sorted(x for batch in sched for x in batch)==list(range(n))
            if benchmark:
                ms=[]
                for trial in range(5):
                    now=perf_counter_ns()
                    check,again=schedule(raw,k,size)
                    ms.append((perf_counter_ns()-now)/1e6)
                    assert check==sched and again==ops
                ops.update(median_ms=median(ms),samples_ms=ms)
            operations[name+'.'+str(k)]=ops
    # Exploratory after inspection of the first results. Keep question pairs
    # together while doubling the group size so that coarsening is monotone.
    paired=[i for pair in out['lexical'][2] for i in pair]
    out['paired']={k:groups(n,k,paired) for k in K}
    out['ceiling']={WINDOW:groups(n,WINDOW)}
    sig=hashlib.sha256(json.dumps(out,separators=(',',':')).encode()).hexdigest()
    return out,operations,sig
