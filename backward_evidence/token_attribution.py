"""Exact leave-one-unit-out retrieval attribution and controls for natural_ref.
Usage: python -B -u resource_run.py resource_token.json token_attribution.py
Input is the frozen timeline of 243 pointers. Top 8 never chosen with gold.
"""
from __future__ import annotations
import argparse, gc, math, random, json, platform, statistics as st, time
from collections import Counter, defaultdict
from pathlib import Path
import tokenizers, psutil
from evidence_units import (BASE, TOKENIZER, REV, ROWS, Tokenizer, nr, weights, load, cuts, starts,
    term_cuts, tokenize, aligned, redact, local, norm, delta, union_delta, ns, fingerprints,
    exact_scores, top, index_bytes)

def direct(clean, units, q, tf, c):
    """Strong O(|text|) control: only incident adjacent pairs, no positions index."""
    ret = {}
    for j,(a,b,_,_) in enumerate(units.spans):
        hist = {}
        for k in range(max(0,a-1),min(b,len(clean)-1)):
            t = clean[k:k+2]
            if t in q:
                hist[t] = hist.get(t,0)+1
        if hist:
            z = 0.
            for t,r in hist.items():
                f = tf[t]
                z += q[t]*2.2*c*r/((f+c)*(f-r+c))
            ret[j] = z
    return ret

def bruteforce(clean, units, q, ell, avg, probes):
    """Independent rescoring, complete string masking. No positional dictionary."""
    def value(f, length):
        z = 1.2*(.25+.75*length/avg)
        return sum(w*f[t]*2.2/(f[t]+z) for t,w in q.items() if t in f)
    base = nr.terms(clean)
    assert sum(base.values()) == ell
    score = value(base,ell)
    loss = []
    dyn = []
    for a,b,_,_ in units.spans:
        masked = clean[:a] + ' '*(b-a) + clean[b:]
        tf = nr.terms(masked)
        loss.append(score-value(tf,ell))
        dyn.append(score-value(tf,sum(tf.values())))
    groups = [score-value(nr.terms(redact(clean,units,chosen)),ell) for chosen in probes]
    return score,loss,dyn,groups

def elementary():
    # Coverage includes overlapping repeated bigrams and split byte fallback.
    from evidence_units import Units
    import itertools
    stats = Counter()
    for n in range(2,7):
        for chars in itertools.product('甲乙',repeat=n):
            s = ''.join(chars)
            pos = starts(s)
            q = {t:(1.+j/10) for j,t in enumerate(sorted(pos))}
            for split in itertools.product([0,1],repeat=n-1):
                ends = [0]+[j for j in range(1,n) if split[j-1]]+[n]
                spans = [(a,b,j,j+1) for j,(a,b) in enumerate(zip(ends,ends[1:]))]
                u = Units(spans,list(range(len(spans))),[j for j,(a,b,_,_) in enumerate(spans) for _ in range(a,b)])
                c = norm(n-1,5)
                one = delta(pos,u,q,c)
                def val(text):
                    f = nr.terms(text)
                    return sum(q[t]*x*2.2/(x+c) for t,x in f.items())
                base = val(s)
                for mask in range(1<<len(spans)):
                    g = {j for j in range(len(spans)) if (mask>>j)&1}
                    exact = base-val(redact(s,u,g))
                    assert abs(sum(union_delta(pos,u,q,c,g).values())-exact)<1e-11
                    if len(g)==1:
                        assert abs(one[next(iter(g))]-exact)<1e-11
                    stats['subsets']+=1
                stats['partitions']+=1
    return dict(stats)

def small_record(text,u,pos,q,c,loss,dyn,groups,predictions,tf):
    freq = {t:len(pos[t]) for t in q if t in pos}
    indices = sorted(loss, key=lambda j:(-loss[j],j))
    ex = []
    for j in indices:
        a,b,_,_=u.spans[j]
        touched = [t for t in freq if any(a-1<=k<b for k in pos[t])]
        ex.append({**u.describe(text,j),"loss":loss[j],"touched":touched,"resized_loss":dyn[j]})
    spans = [(j,u.describe(text,j)) for j,(a,b,_,_) in enumerate(u.spans) if '不得' in text[a:b]]
    return {"length":len(text),"tokens":len(u.ids),"units":len(u.spans),
        "matched_freq":freq,"contributions":ex,
        "negations":[{**d,"loss":loss.get(j,0.),"resized_loss":dyn[j]} for j,d in spans],
        "group_examples":[{"indices":sorted(g),"sum_of_singles":sum(loss[j] for j in g),
            "joint_loss":z} for g,z in zip(groups,predictions)]}

def main():
    cfg = argparse.ArgumentParser()
    cfg.add_argument("--reps",type=int,default=7)
    opt = cfg.parse_args()
    assert opt.reps>=1
    t0 = ns()
    process = psutil.Process()
    tk = Tokenizer.from_file(str(TOKENIZER))
    toy = elementary()
    times = Counter()
    sums = Counter()
    maxerr = defaultdict(float)
    logs = []
    samples = []
    rng = random.Random(328127)
    dur = dict(indexed=[0]*(opt.reps+1),linear=[0]*(opt.reps+1))
    for doc,meta,d,refs in load():
        ix = nr.Index()
        ps,us,cs = [],[],[]
        labels = list(d)
        for label,text in d.items():
            for row in refs.get(label,[]):
                a,b = cuts(text,row)
                query = nr.mask(text[:b])
                q = weights(ix,nr.terms(query))
                avg = ix.total/len(ix.tf) or 1.
                scores = exact_scores(ix,q)
                selected = top(ix,scores)
                full = ix.rank(query)
                assert full[0]['bm25_scan'][:8] == selected and len(selected)==8
                gold = ix.labels[row["gold"]]
                rank = sorted(full[2],key=lambda i:(full[2][i],i),reverse=True).index(gold)+1
                assert int(gold in selected)==row['sentence_end']['methods']['bm25_scan'][2][0]
                sums.update(queries=1,retained_gold=int(gold in selected),
                            all_history_units=sum(len(u.spans) for u in us),
                            all_history_ids=sum(len(u.ids) for u in us),
                            all_history_pos=sum(ix.dl),initial_term_postings=sum(len(ix.post[x]) for x in q))
                item = {"doc":doc,"source":label,"offset":row['offset'],"target":row["gold"],"target_rank":rank,
                    "k8":[]}
                for i in selected:
                    u,pos,clean,s = us[i],ps[i],cs[i],ix.body[i]
                    c = norm(ix.dl[i],avg)
                    # Interleaved, same precomputed tokenizer & TF; tracing, rank, construction separate.
                    for rep in range(opt.reps+1):
                        order = [0,1] if rng.getrandbits(1) else [1,0]
                        for v in order:
                            if v==0:
                                t = ns()
                                pred = delta(pos,u,q,c)
                                dur['indexed'][rep]+=ns()-t
                            else:
                                t = ns()
                                linear = direct(clean,u,q,ix.tf[i],c)
                                dur['linear'][rep]+=ns()-t
                    assert set(pred)==set(linear)
                    indices = sorted(pred,key=lambda j:(-pred[j],j))
                    pairs = [{indices[0],indices[1]}] if len(indices)>=2 else []
                    if len(indices)>=3:
                        pairs.append(set(indices[:3]))
                    if len(indices)>=4:
                        pairs.append(set(indices))
                    t = ns()
                    val,ex,dyn,groups = bruteforce(clean,u,q,ix.dl[i],avg,pairs)
                    times['brute_two_norms_plus_groups']+=ns()-t
                    assert math.isclose(val,full[2][i],abs_tol=1e-11)
                    m = max((abs(pred.get(j,0.)-z) for j,z in enumerate(ex)), default=0.)
                    maxerr["single"] = max(maxerr["single"], m)
                    assert m < 1e-10
                    positive = {j for j,z in enumerate(ex) if z>1e-10}
                    assert positive == pred.keys()
                    err = max((abs(linear[j]-pred[j]) for j in pred),default=0.)
                    assert err < 1e-10
                    maxerr['linear'] = max(maxerr['linear'],err)
                    for g,z in zip(pairs,groups):
                        true = sum(union_delta(pos,u,q,c,g).values())
                        assert abs(z-true)<1e-10
                        diff = sum(pred[j] for j in g)-true
                        maxerr["union"] = max(maxerr["union"],abs(z-true))
                        sums['unions']+=1
                        sums['union_nonadditive']+=int(abs(diff)>1e-10)
                        if len(g)==2:
                            sums.update(pairs=1,sum_overstates=int(diff>1e-10),sum_understates=int(diff< -1e-10))
                        if len(g)==len(indices):
                            assert abs(z-val)<1e-10
                    # Can a single deletion remove a top-k candidate? Other scores are frozen.
                    cutoff = full[0]["bm25_scan"][8] if len(ix.tf)>8 else None
                    evict = 0
                    if cutoff is not None:
                        for j in indices:
                            if abs((val-pred[j])-full[2][cutoff])<1e-10:
                                f = nr.terms(redact(clean,u,{j}))
                                rem = sum(w*f[x]*2.2/(f[x]+c) for x,w in q.items() if x in f)
                            else:
                                rem = val-pred[j]
                            evict += (rem,i)<(full[2][cutoff],cutoff)
                    sums.update(articles=1,native_units=len(u.spans),raw_ids=len(u.ids),
                        mask_chars=sum(len(clean) for _ in u.spans),fixed_term_tests=len(u.spans)*len(q),
                        linear_incident_windows=sum(min(b1,len(clean)-1)-max(0,a1-1) for a1,b1,_,_ in u.spans),
                        query_term_dict_lookups=len(q),unique_matching_terms=len(q.keys() & pos.keys()),
                        matched_occurrences=sum(len(pos[t]) for t in q if t in pos),
                        touched_term_unit_pairs=sum(len(v) for _,v in term_cuts(pos,u.owner,q)),
                        positive=len(pred),evicts=evict,no_pos=int(not pred),evictable=int(evict>0),
                        shorter_increases=sum(z< -1e-10 for z in dyn),
                        gain_on_nonmatch=sum(z< -1e-10 and j not in pred for j,z in enumerate(dyn)),
                        gain_on_match=sum(z< -1e-10 and j in pred for j,z in enumerate(dyn)))
                    if i==gold:
                        sums.update(gold_units=len(u.spans),gold_positive=len(pred),gold_evictions=evict,
                            gold_evictable=int(evict>0),gold_zero=int(not pred))
                    report = {"article":labels[i],"score":val,"units":len(u.spans),"positive":len(pred),
                            "evicts":evict,"best":None if not indices else
                            {**u.describe(s,indices[0]),"loss":pred[indices[0]]}}
                    if (meta['title'].endswith('反不正当竞争法') and label=='第二十三条'
                            and row['offset']<10 and i==gold):
                        samples.append({"url":meta['url'],"title":meta['title'],"source":label,
                            "query":query,"candidate":labels[i],"body":s,"score":val,"evicts":evict,
                            **small_record(s,u,pos,q,c,pred,dyn,pairs,groups,ix.tf[i])})
                    item['k8'].append(report)
                logs.append(item)
            t = ns()
            ix.put(label,text)
            times['base_index_incl_sentences']+=ns()-t
            t = ns()
            u = tokenize(tk,text)
            times['tokenize_and_align']+=ns()-t
            t = ns()
            clean = aligned(text)
            p = starts(clean)
            times['mask_and_positions']+=ns()-t
            assert {x:len(z) for x,z in p.items()} == ix.tf[-1]
            sums.update(corpus_units=len(u.spans),corpus_ids=len(u.ids),corpus_articles=1,
               char_with_lf=len(text),raw_overlaps=len(u.ids)-len(u.spans),
               articles_with_overlap=int(len(u.ids)>len(u.spans)),occurrences=ix.dl[-1],
               term_article_pairs=len(p),max_len_unused=0)
            us.append(u)
            ps.append(p)
            cs.append(clean)
    assert (sums["queries"],sums["articles"],sums["retained_gold"]) == (243,1944,152)
    assert len(samples)==1
    timing = {k:{"median_ms":st.median(ns0[1:])/1e6,"samples_ms":[a/1e6 for a in ns0[1:]]}
              for k,ns0 in dur.items()}
    sums.pop("max_len_unused",None)
    out = {"status":"Exploratory. Candidate sets frozen by earlier prefix-only BM25, not target conditioned.",
        "mask":"Whitespace gap on original normalized offsets after reference mask. Do not retokenize after occlusion. Fixed IDF, document length, corpus avg. Also evaluate changing only local length.",
        "union":"For each candidate take the two and three largest individual losses when available, and all positives when at least four. Never sum losses to infer joint effect.",
        "timing":"Single CPU process. Indexed and linear interleaved per candidate, one warmup each. Both return sparse positive losses on top eight only. No model. Excludes retrieval and construction; timings of construction are separate. Brute time includes controls and is not used for a speedup headline.",
        "citation_control":"The first reference of Anti-Unfair Competition Law art 23. Chosen post hoc. Scores measure literal retrieval sensitivity only.",
        "tokenizer":{"checkpoint":"Mapika/decider-0.8b","revision":REV,"sha256":nr.sha(TOKENIZER.read_bytes()),
                    "version":tokenizers.__version__},
        "hashes":fingerprints("evidence_units.py",Path(__file__).name,nr.MANIFEST.name,ROWS.name,"natural_ref.py"),
        "python":platform.python_version(),"toy_checks":toy,"counts":dict(sums),
        "illustrative_payload_bytes_u32":index_bytes(sums,{"occurrences":4,"char_with_lf":4,
                "corpus_ids":4,"term_article_pairs":4,"corpus_units":8}),
        "times_ms":{k:v/1e6 for k,v in times.items()},"attribution":timing,"max_abs_error":dict(maxerr),
        "example":samples[0],"elapsed_s":(ns()-t0)/1e9,
        "peak_wset_mib":getattr(process.memory_info(),"peak_wset",0)/2**20}
    nr.dump(BASE/'token_attribution_rows.json',logs)
    nr.dump(BASE/'token_attribution_results.json',out)
    print(json.dumps({k:v for k,v in out.items() if k not in ('example','hashes')},ensure_ascii=False),flush=True)
    print('negation control',samples[0]['negations'])
if __name__=='__main__':
    main()
