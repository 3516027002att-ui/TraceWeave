"""Exploratory analysis of synchronization-free work, using frozen rankings only.
No model fitting, no retuning, no measurement of wall-clock speed in parallel.
"""
import multiread_main as m
from multiread_verify import parse, CHECK
from math import comb
from fractions import Fraction as F
from collections import Counter,defaultdict
from functools import lru_cache
from itertools import combinations
import json
d=m.data
OUT=d.ROOT/'multiread_overlap.json'
M=(1,2,4,8,12,16)
@lru_cache(None)
def unchecked(n,c,h):
    """Probability a random history of length h has not touched a position."""
    return F(comb(n-c,h),comb(n,h))

@lru_cache(None)
def work(n,c,h,b):
    """Uncoordinated and coalesced first uses in a group of b after h completed."""
    p0=unchecked(n,c,h)
    independent=p0*F(b*c,n-h)
    shared=p0-unchecked(n,c,h+b)
    assert 0<=shared<=independent
    return independent,shared

def selftest():
    tests=0
    for n in range(1,9):
        for c in range(n+1):
            hit=set(range(c))
            for h in range(n):
                for b in range(1,n-h+1):
                    combinations_count=i=u=0
                    for history in combinations(range(n),h):
                        for group in combinations(sorted(set(range(n))-set(history)),b):
                            k=0 if hit.intersection(history) else len(hit.intersection(group))
                            i+=k
                            u+=int(k>0)
                            combinations_count+=1
                    assert (F(i,combinations_count),F(u,combinations_count))==work(n,c,h,b)
                    tests+=1
    return tests

def form(row,method,L,w,events):
    n=row['queries']
    a=row['methods'][method]
    t=a['arms']['lazy']['work']
    first=min(w,n)
    qs=[set(z['rank'][:m.K]) for z in a['records']]
    counts=Counter(p for s in qs for p in s)
    total=sum(L[p] for p in counts)
    baseline=sum(L[p]*k for p,k in counts.items())
    assert total==t['article_ids']
    assert baseline==a['arms']['index']['work']['article_ids']
    assert sum(L)==a['arms']['eager']['work']['article_ids']
    observed=0
    seen=set()
    for start in range(0,n,w):
        group=qs[start:start+w]
        observed+=sum(L[p] for s in group for p in s-seen)
        seen.update(*group)
    cold=Counter()
    complete=Counter()
    for j,c in counts.items():
        for h in range(0,n,w):
            b=min(w,n-h)
            raw,new=work(n,c,h,b)
            if h==0:
                cold.update(snapshot=raw*L[j],coalesced=new*L[j],
                            snapshot_fields=raw,coalesced_fields=new)
            complete.update(snapshot=raw*L[j],coalesced=new*L[j])
    assert complete['coalesced']==total and total<=complete['snapshot']<=baseline
    assert total<=observed<=baseline
    assert cold['snapshot_fields']==m.K*first
    if w==1:assert observed==total==complete['snapshot']
    if w>=n:assert observed==baseline==complete['snapshot']
    q=t['query_ids'];title=t['title_ids']
    complete.update(observed_snapshot=observed,questions=q,title=title,docs=1,requests=n,
                    separate=baseline,full=sum(L),common=q+title)
    cold.update(docs=1,requests=first,full=sum(L),common=F(first*q,n)+title)
    events['stream'][w].update(complete)
    if n>=w:
        events['cold'][w].update(cold)
        if n>=8 and w<=8:events['cold_matched8'][w].update(cold)
        if n>=16:events['cold_matched16'][w].update(cold)

def summarize(z):
    p,q,c=z['snapshot'],z['coalesced'],z['common']
    return {**{k:float(x) if isinstance(x,F) else x for k,x in z.items()},
            'saved_article':float(1-q/p),'saved_all_ids':float(1-(q+c)/(p+c)),
            'saved_vs_full_article':float(1-q/z['full'])}

def main():
    assert json.loads(m.LOCK.read_text(encoding='utf8'))['protocol']==m.config()
    report=json.loads(CHECK.read_text(encoding='utf8'))
    assert report['trace']==d.digest(m.TRACE) and report['results']==d.digest(m.OUT)
    assert report['lock']==d.digest(m.LOCK) and report['first_run_errors']==[]
    assert json.loads(m.OUT.read_text(encoding='utf8'))['dev_sha']==d.sha(d.payload('dev'))
    print(m.gate())
    m.P.nice(m.psutil.BELOW_NORMAL_PRIORITY_CLASS)
    tests=selftest()
    tk=m.tokenizers.Tokenizer.from_file(str(m.TOKEN))
    tables={name:defaultdict(lambda:defaultdict(Counter)) for name in m.METHODS}
    with m.TRACE.open(encoding='utf8') as src:
        for doc,line in zip(d.iter_docs('dev'),src,strict=True):
            r=json.loads(line)
            text=doc['paragraph']['text']
            assert r['source']==d.sha(text.encode('utf8')) and doc['id']==r['id']
            L=[len(tk.encode(s,add_special_tokens=False).ids) for _,_,s in parse(text)]
            for method in m.METHODS:
                for w in M:form(r,method,L,w,tables[method])
    out=dict(design='Post hoc exact expectations under random order, no replacement within a source. Completed groups update cache. Within each group, snapshot workers see only earlier groups, coalesced workers share current article positions. Common cost includes all query and option tokens, source ID once. No timing, wire or semantic gains inferred.',
        script=d.digest(__file__),trace=d.digest(m.TRACE),frozen=d.digest(m.LOCK),selftests=tests,
        memory=m.memory())
    for method,events in tables.items():
        out[method]={table:{k:summarize(v) for k,v in data.items()} for table,data in events.items()}
    m.dump(OUT,out)
    print(tests,out['memory'])
    for table in ('cold_matched8','stream'):
        for w,z in out['bm25'][table].items():
            print(table,w,z['docs'],z['requests'],*[round(z[k],5) for k in ('snapshot','coalesced','saved_article','saved_all_ids')],z.get('observed_snapshot'))
if __name__=='__main__':main()
