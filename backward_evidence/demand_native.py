"""Cold replay of *the same* sparse attribution responses on real Chinese sources.

Output contract per sentence-end request: ordered top eight, then all and only
positive single-mask units (body-relative Unicode offsets, ID tuple, score loss).
No absolute token ordinal is promised, since obtaining it needs prefix counts.
The entire historical text is scanned even when BPE is omitted. No neural model.
"""
from __future__ import annotations
import json, re, regex, platform, statistics, random, unicodedata, math, sys
from pathlib import Path
from collections import Counter, defaultdict
from types import SimpleNamespace
from time import perf_counter_ns as ns
from bisect import bisect_right
import psutil
from evidence_units import (BASE, nr, TOKENIZER, Tokenizer, load, tokenize, aligned, norm,
    starts, cuts, weights, exact_scores, top, delta, fingerprints)
from token_attribution import direct

cfg = json.loads(TOKENIZER.read_text(encoding="utf8"))
spec = cfg['pre_tokenizer']['pretokenizers']
assert cfg['normalizer']=={'type':'NFC'} and spec[0]['behavior']=='Isolated'
assert cfg['model']['type']=='BPE' and not spec[1]['add_prefix_space'] and not spec[1]['use_regex']
RX = regex.compile(spec[0]['pattern']['Regex'])
ADDED = re.compile('|'.join(re.escape(v["content"]) for v in cfg['added_tokens']))
del cfg
def regions(s):
    # This split is specific to the pinned tokenizer. Other inputs: fall back to full.
    if s!=unicodedata.normalize("NFC",s) or ADDED.search(s):
        return [(0,len(s))]
    intervals = [m.span() for m in RX.finditer(s)]
    assert sum(b-a for a,b in intervals)==len(s)
    return intervals

def verify_split(tk, corpus):
    counts = Counter()
    for _,d,_ in corpus:
        for s in d.values():
            full = tokenize(tk,s)
            ids = []
            aligned_units = []
            for a,b in regions(s):
                unit = tokenize(tk,s[a:b])
                k = len(ids)
                ids+=unit.ids
                aligned_units.extend((i+a,j+a,z+k,y+k) for i,j,z,y in unit.spans)
                counts["pieces"]+=1
                counts["max_chars"]=max(counts["max_chars"],b-a)
            assert full.ids==ids and full.spans==aligned_units
            counts.update(articles=1,ids=len(ids),units=len(aligned_units))
    return dict(counts)

class Split:
    __slots__ = ("spans","owner","bounds","populated","data","starts")
    def __init__(self,text):
        self.bounds=regions(text)
        self.starts=[a for a,b in self.bounds]
        self.populated=set()
        self.spans=[]
        self.data=[]
        self.owner=[-1]*len(text)

def pack_result(values,u):
    if isinstance(u,Split):
        return tuple(sorted((*u.data[k],loss) for k,loss in values.items()))
    answer = []
    for j,z in values.items():
        a,b,s,t=u.spans[j]
        answer.append((a,b,tuple(u.ids[s:t]),z))
    return tuple(sorted(answer))

def inflate(tk, state, s, pos, q, counts, pool, measure):
    if state is None:
        state=Split(s)
        if measure: counts['segments_considered']+=len(state.bounds)
    need = set()
    for term in q:
        if term not in pos: continue
        for p in pos[term]:
            if state.owner[p] == -1: need.add(bisect_right(state.starts,p)-1)
            if state.owner[p+1] == -1: need.add(bisect_right(state.starts,p+1)-1)
    for r in sorted(need):
        a,b=state.bounds[r]
        part = s[a:b]
        u=pool.get(part) if pool is not None else None
        if u is None:
            u=tokenize(tk,part)
            if pool is not None: pool[part]=u
            if measure: counts.update(calls=1,encoded_chars=len(part),ids=len(u.ids))
        elif measure: counts['identical_piece_reuses']+=1
        if measure: counts.update(logical_units=len(u.spans),logical_ids=len(u.ids),filled_pieces=1)
        shift = len(state.data)
        state.data.extend((a+i,a+j,tuple(u.ids[p:q0])) for i,j,p,q0 in u.spans)
        state.owner[a:b] = [shift+j for j in u.owner]
        state.populated.add(r)
    return state

def replay(tk, corpus, method, measure=False, repeat=1):
    eager = method.startswith("eager")
    use_direct = method.endswith("linear")
    split = method.startswith("split")
    store_positions = method.endswith("allpos")
    stats = Counter()
    outputs=[]
    clock=Counter()
    for di,articles,requests in corpus:
        # No information from later articles. Historical ranking state resets per law.
        ix = SimpleNamespace(tf=[],post=defaultdict(list),total=0,dl=[])
        text,units,loc,clean = [],[],[],[]
        pool = {} if method.startswith("split_unique") else None
        for label,body in articles.items():
            for cut,repeats in requests.get(label,()):
                if measure: t0=ns()
                q=weights(ix,nr.terms(nr.mask(body[:cut])))
                scores=exact_scores(ix,q)
                winners=top(ix,scores)
                avg=ix.total/len(ix.tf) or 1.
                if measure:
                    clock['ranking']+=ns()-t0
                    stats.update(requests=1,emitted_requests=repeats)
                payload=[]
                for i in winners:
                    if measure: t0=ns()
                    s=text[i]
                    u=units[i]
                    if loc[i] is None and not use_direct:
                        loc[i]=starts(clean[i])
                        if measure: stats.update(position_scans=len(s),pos_records=1)
                    if split:
                        u=units[i]=inflate(tk,u,s,loc[i],q,stats,pool,measure)
                    elif u is None:
                        u=units[i]=tokenize(tk,s)
                        if measure:
                            stats.update(calls=1,encoded_chars=len(s),ids=len(u.ids),
                                logical_ids=len(u.ids),logical_units=len(u.spans))
                    if measure:
                        clock['materialize']+=ns()-t0
                        t0=ns()
                    c=norm(ix.dl[i],avg)
                    if use_direct:
                        loss=direct(clean[i],u,q,ix.tf[i],c)
                    else:
                        loss=delta(loc[i],u,q,c)
                    assert -1 not in loss
                    record=pack_result(loss,u)
                    payload.append((i,record))
                    if measure:
                        clock['attribute_and_emit']+=ns()-t0
                        stats.update(selected=1,emitted_positive_units=len(record)*repeats,
                            calculated_positive_units=len(record))
                outputs.extend([tuple(payload)]*repeats)
            if measure: t0=ns()
            i=len(text)
            s=aligned(body)
            if store_positions:
                pos=starts(s)
                f={x:len(v) for x,v in pos.items()}
                if measure: stats.update(position_scans=len(s),pos_records=1)
            else:
                pos=None
                f=nr.terms(s)
            ell=sum(f.values())
            ix.total+=ell
            ix.dl.append(ell)
            ix.tf.append(f)
            for term in f:
                ix.post[term].append(i)
            clean.append(s)
            text.append(body)
            loc.append(pos)
            units.append(None)
            if measure:
                clock['index']+=ns()-t0
                stats.update(read_chars=len(body),articles=1,postings=len(f),occurrences=ell)
            if eager:
                if measure: t0=ns()
                u=units[i]=tokenize(tk,body)
                if measure:
                    clock['materialize']+=ns()-t0
                    stats.update(calls=1,encoded_chars=len(body),ids=len(u.ids),
                                 logical_ids=len(u.ids),logical_units=len(u.spans))
        if measure:
            stats['records_materialized']+=sum(u is not None for u in units)
            stats['max_materialized_per_law']=max(stats['max_materialized_per_law'],sum(u is not None for u in units))
    return outputs,dict(stats),{k:x/1e6 for k,x in clock.items()}

def compare(x,y):
    assert len(x)==len(y)
    worst=0.
    total=0
    for la,lb in zip(x,y):
        assert len(la)==len(lb)==8
        for (i,a),(j,b) in zip(la,lb):
            assert i==j and len(a)==len(b)
            for r,s in zip(a,b):
                assert r[:3]==s[:3]
                worst=max(worst,abs(r[3]-s[3]))
                total+=1
    assert worst<1.e-10
    return worst,total

def main():
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--reps",type=int,default=5)
    args=p.parse_args()
    t0=ns()
    tk=Tokenizer.from_file(str(TOKENIZER))
    cpu0=ns()
    corpus=[]
    for j,meta,d,refs in load():
        groups={}
        for lab,rs in refs.items():
            groups[lab]=sorted(Counter(cuts(d[lab],r)[1] for r in rs).items())
        corpus.append((j,d,groups))
    calibration=verify_split(tk,corpus)
    print("boundary audit",calibration,flush=True)
    oracle=json.loads((BASE/"token_attribution_rows.json").read_text(encoding="utf8"))
    methods=['eager_allpos','eager_linear','article_linear','article_lazypos','article_allpos',
             'split_allpos','split_unique_allpos','split_unique_lazypos']
    results={k:dict(samples_ms=[],cpu_ms=[]) for k in methods}
    base=None
    for method in methods:
        value,c,ms=replay(tk,corpus,method,True)
        if base is None:
            base=value
            assert len(value)==len(oracle)==243
            for records,ref in zip(value,oracle):
                names=list(corpus[ref['doc']][1])
                for (idx,sp),obj in zip(records,ref['k8']):
                    assert names[idx]==obj['article'] and len(sp)==obj['positive']
                    if sp:
                        best=max(sp,key=lambda u:u[-1])
                        assert abs(best[-1]-obj['best']['loss'])<1e-10
        err,cnt=compare(base,value)
        assert cnt==c["emitted_positive_units"]==49320
        results[method].update(counter=c,sampled_phases_ms=ms,max_abs_error=err)
        print(method,c['ids'],c['calls'],sum(ms.values()),flush=True)
        del value
    import time
    rng=random.Random(2042)
    for i in range(args.reps):
        rng.shuffle(methods)
        for method in methods:
            cpu=time.process_time_ns()
            begin=ns()
            v,_,_=replay(tk,corpus,method)
            wall=(ns()-begin)/1e6
            results[method]["cpu_ms"].append((time.process_time_ns()-cpu)/1e6)
            results[method]["samples_ms"].append(wall)
            compare(base,v)
            del v
    for k,v in results.items():
        v["median_ms"]=statistics.median(v["samples_ms"])
        v['median_cpu_ms']=statistics.median(v['cpu_ms'])
        print(k,v['median_ms'],v["median_cpu_ms"])
    out={"status":"Exploratory, fixed 36 Chinese laws and 243 citations, 230 distinct sentence-end queries. Exact identity required for each article, positive unit's offset and ID tuple. Loss tolerance 1e-10. No neural inference.",
        "contract":"The input stream consists of pre-parsed article bodies and externally signalled query end offsets, never the target. Output is body-relative code-point offset pairs and all positive BM25 loss IDs, not absolute token ordinals. The mask never affects the tokenizer input. All historical text has to be read even if it is never tokenized.",
        "methods":"eager = full article BPE on insertion. article = on first top-8 selection. split = only original pre-tokenizer segments touched by matches. unique = reuse identical segments within law. linear = no positions, adjacent bigram scan. lazypos = rescan selected text to build positions. allpos = store positions during initial scan.",
        "timings":"Application-cold, tokenizer and inputs resident. Includes masking, indexing, text tokenization for candidates, ranking, native attribution and response tuple construction. Excludes HTML parsing, request generation, tokenizer loading, correctness checks, resource monitoring. Each method measured once with counters, then shuffled per repeat with no counters and empty application caches. Instrumented phases not additive with uninstrumented medians.",
        "boundary_limits":"Each successful split verified on this pinned corpus, all pretoken segments and per-article sequences. No theorem for other tokenizer/normalizer versions or arbitrary Unicode input; special strings/NFC changes take whole-article path.",
        "tokenizer_load_ms":(cpu0-t0)/1e6,"tokenizer_sha":nr.sha(TOKENIZER.read_bytes()),"python":platform.python_version(),
        "script_hashes":fingerprints('token_attribution.py','natural_ref.py','evidence_units.py',Path(__file__).name,
                  'natural_ref_sources.json','natural_ref_rows.json','token_attribution_rows.json'),
        "boundary_audit":calibration,"measurement":results,
        "peak_wset_mib":getattr(psutil.Process().memory_info(),"peak_wset",0)/2**20,"elapsed_s":(ns()-t0)/1e9}
    nr.dump(BASE/'demand_native_results.json',out)
if __name__=="__main__": main()
