"""Causal citation masking and positive-only exact top-k maintenance.

One increasing historical source per article. A request opens at a matched
literal (the literal's content is withheld) and closes at the next sentence
boundary. Overlapping requests for the same source share all rank updates.
A second output contract needs only sentence-final rankings.
"""
from __future__ import annotations
import heapq, math, json, platform, random, re, statistics as st
from collections import Counter, defaultdict
from pathlib import Path
import psutil, tokenizers, regex
from evidence_units import (nr, REV, BASE, TOKENIZER, Tokenizer, cuts, load, tokenize, weights, ns,
                          aligned, local, norm, fingerprints, desc_rank)

# A proper prefix of a mask may not emit any features before it is resolved.
digits = frozenset('零〇一二三四五六七八九十百千两0123456789')
types = frozenset('条款项目章节编')
assert set(nr.NUM[1:-2].replace("0-9","0123456789")) == digits

class Causal:
    """After a full article number, handle optional 之+number without seeing ahead."""
    __slots__ = ("buf","state","prev","seen","new","operations")
    def __init__(self):
        self.buf = []
        self.state = 0
        self.prev = ''
        self.seen = set()
        self.new = []
        self.operations = 0
    def emit(self, c):
        if not '\u4e00'<=c<='\u9fff':
            self.prev = ''
            return
        if self.prev:
            term = self.prev+c
            if term not in nr.COMMON and term not in self.seen:
                self.seen.add(term)
                self.new.append(term)
        self.prev = c
    def feed(self, c):
        # state 1: 本, 2: 本法, 3: 第, 4: 第+digits, 5/6: opening parenthesis/digits
        # 7: numbered unit finished, 8: 之 pending, 9: extension digits
        while True:
            self.operations += 1
            s = self.state
            if not s:
                if c=='本': self.state=1
                elif c=='第': self.state=3
                elif c in '（(': self.state=5
                else:
                    self.emit(c)
                    break
                self.buf.append(c)
                break
            if s==1 and c=='法': self.state=2
            elif s==2 and c=='第': self.state=3
            elif s in (3,4) and c in digits: self.state=4
            elif s in (5,6) and c in digits: self.state=6
            elif (s==4 and c in types) or (s==6 and c in '）)'):
                self.prev=''
                self.buf.clear()
                self.state=7 if s==4 else 0
                break
            elif s==7 and c=='之': self.state=8
            elif s in (8,9) and c in digits:
                self.state=9
                self.buf.clear()
                break
            else:
                for char in self.buf: self.emit(char)
                self.buf.clear()
                self.state=0
                continue
            self.buf.append(c)
            break
    def read(self, text, last=False):
        self.new=[]
        for c in text:
            self.feed(c)
        if last:
            for c in self.buf: self.emit(c)
            self.buf.clear()
            self.state=0
        return tuple(self.new)

# Independent offline audit: remove only suffixes still compatible with becoming
# a mask. Complete 之N extensions remain inside their masks. No suffix at EOF.
RX = regex.compile(nr.MASK.pattern)
def reference_mask(text,last=False):
    if last: return nr.mask(text)
    chunks = []
    at = 0
    for m in RX.finditer(text,partial=True):
        chunks.append(text[at:m.start()])
        chunks.append(' ')
        at = m.end()
        if not m.partial and m[0][-1] in types and text[at:]=='之':
            at+=1
            break
    chunks.append(text[at:])
    return ''.join(chunks)

def selftest():
    rng = random.Random(100210)
    alphabet = '本法第零一三八章X款（四）项之2(六)条的例外'
    samples = ['先本法第二条之一生效','本第二三条之三或本法第九条之情形','A第（4）条案例',
        '第一条之一之二','第十二条之','甲本法第七','乙（六）丙','本法规定','甲本法第九条（六）失效']
    samples += [''.join(rng.choices(alphabet,k=rng.randrange(1,36))) for _ in range(700)]
    checks = 0
    for s in samples:
        live = Causal()
        for j,c in enumerate(s,1):
            live.read(c)
            assert live.seen == set(nr.terms(reference_mask(s[:j]))), (s[:j],live.seen,reference_mask(s[:j]))
            checks+=1
        live.read('',last=True)
        assert live.seen == set(nr.terms(nr.mask(s)))
    return checks

def history(ix):
    n = len(ix.tf)
    avg = ix.total/n or 1.
    return n,avg

# These are original binary64 BM25 terms, NOT quantized. The 96-bit fractional
# lattice exactly contains all positive summands in this replay. The preflight
# check rejects out-of-range values before this path can be used.
SCALE = 1<<96
INV = 2.**-96
def postings(ix,words,n,avg):
    for term in words:
        p = ix.post.get(term)
        if not p: continue
        w = math.log1p((n-len(p)+.5)/(len(p)+.5))
        for i in p:
            f = ix.tf[i][term]
            yield i,w*f*2.2/(f+1.2*(.25+.75*ix.dl[i]/avg))

def replay(ix,steps,method='inc',audit=False):
    n,avg = history(ix)
    scores = {}
    board = list(range(n-1,max(-1,n-9),-1))
    all_q = []
    pending = []
    outputs = []
    check = Counter()
    integer = method.endswith('int')
    inc = method.startswith('inc')
    extend = method.startswith('carry')
    for add,report in steps:
        if inc: pending.extend(add)
        else: all_q.extend(add)
        if not report:
            continue
        if inc and not pending:
            outputs.append(tuple(board))
            if audit: check['no_new_terms']+=1
            continue
        if not inc:
            scores = {}
        q = pending if inc else all_q
        updated = {}
        visits = 0
        for i,val in postings(ix,q,n,avg):
            if integer:
                x = int(val*SCALE)
                if audit: assert x/SCALE==val
                scores[i] = scores.get(i,0)+x
            else:
                scores[i] = scores.get(i,0.)+val
            if inc: updated[i]=None
            if audit: visits+=1
        if audit:
            check.update(summands=visits,query_terms=len(q),
                changed_documents=len(updated) if inc else len(scores),
                zero_postings=int(visits==0))
        if inc: pending.clear()
        if not inc or updated:
            if inc:
                updated.update(dict.fromkeys(board))
                elig = updated
            else:
                elig = scores
            if integer:
                board = heapq.nlargest(8,elig,key=lambda i:(scores.get(i,0)*INV,i))
            else:
                board = heapq.nlargest(8,elig,key=lambda i:(scores.get(i,0.),i))
            if audit: check['selection_visits']+=len(elig)
            if len(board)<8:
                for j in reversed(range(n)):
                    if j not in scores: board.append(j)
                    if len(board)==8: break
        outputs.append(tuple(board))
    return outputs,check

def audit_article(ix,tk,text,rows,meta,doc,lab,counts,hist,events,queries):
    limits = [cuts(text,r) for r in rows]
    stop = max(b for a,b in limits)
    u = tokenize(tk,text[:stop])
    points = [b for _,b,_,_ in u.spans]
    assert all(a in points and b in points for a,b in limits)
    emitted = Causal()
    streams = {'live':[], 'end':[], 'both':[]}
    expected = {k:[] for k in streams}
    target = [ix.labels[r['gold']] for r in rows]
    each = [[] for _ in rows]
    n,avg = history(ix)
    counts['sources']+=1
    counts['raw_tokens']+=len(u.ids)
    counts['article_units']+=len(points)
    prev = None
    lastw = set()
    slots = 0
    for a,b,first,last in u.spans:
        finished = b==len(text)
        piece = text[a:b]
        add = emitted.read(piece,finished)
        held = reference_mask(text[:b],finished)
        audit = set(nr.terms(held))
        assert audit==emitted.seen,(lab,text[:b],add,held,emitted.buf)
        assert set(add)==audit-lastw and not lastw-audit
        lastw = audit
        which = [j for j,(s,e) in enumerate(limits) if s<=b<=e]
        end = any(b==e for s,e in limits)
        start = any(s==b for s,e in limits)
        for k,show in (('live',bool(which)),('end',end),('both',start or end)):
            streams[k].append((add,show))
        if not which: continue
        slots += 1
        assert tk.encode(text[:b],add_special_tokens=False).ids==u.ids[:last]
        if start or end:
            assert audit==set(nr.terms(nr.mask(text[:b])))
        counts['prefix_mask_would_leak']+=int(audit!=set(nr.terms(nr.mask(text[:b]))))
        counts['all_live_events']+=len(which)
        counts['live_events']+=1
        counts['candidate_visits_scan']+=n
        counts['no_reference_coalescing_summands']+=sum(len(ix.post.get(t,())) for t in audit)*len(which)
        counts['no_reference_coalescing_events']+=len(which)
        counts['prefix_postings']+=sum(len(ix.post.get(t,())) for t in audit)
        counts['prefix_positions_scanned']+=last
        counts['events_with_new_terms']+=bool(add)
        counts['events_with_live_match']+=any(t in ix.post for t in add)
        counts['multi_token_units']+=last-first>1
        # Independent full enumeration, including documents with zero score.
        w = weights(ix,audit)
        scores = []
        for i,tf in enumerate(ix.tf):
            c = 1.2*(.25+.75*ix.dl[i]/avg)
            mass = [z*tf[t]*2.2/(tf[t]+c) for t,z in w.items() if t in tf]
            scores.append(math.fsum(mass))
        order = sorted(range(n),key=lambda i:(scores[i],i),reverse=True)
        front = tuple(order[:8])
        counts['full_query_document_tests']+=n*len(w)
        if prev is not None:
            counts['within_article_steps']+=1
            counts['list_moved']+=prev!=front
            counts['set_moved']+=set(prev)!=set(front)
            counts['top_moved']+=prev[0]!=front[0]
        prev = front
        for k,(_,show) in [(key,val[-1]) for key,val in streams.items()]:
            if show: expected[k].append(front)
        for j in which:
            r = rows[j]
            t = target[j]
            rank = order.index(t)+1
            if b==limits[j][0] or b==limits[j][1]:
                key = 'at_reference' if b==limits[j][0] else 'sentence_end'
                assert int(rank<=8)==r[key]['methods']['bm25_scan'][2][0]
                assert list(front)==ix.rank(nr.mask(text[:b]))[0]['bm25_scan'][:8]
            item = {"from":a,"to":b,"units":last-first,"rank":rank,"score":scores[t],
                    "new":len(add),"hits":sum(len(ix.post.get(k,())) for k in add)}
            if meta['title'].endswith('反不正当竞争法') and lab=='第二十三条' and r['offset']<10:
                item.update(piece=piece if b>limits[j][0] else '(引用结束)',
                    prefix=held, matched=[k for k in add if k in ix.tf[t]],id=u.ids[first:last])
                events.append(item)
            each[j].append(item)
    counts['stream_mask_operations']+=emitted.operations
    counts['stream_characters']+=stop
    for r,trace in zip(rows,each):
        assert trace
        vals = [x["rank"] for x in trace]
        queries.append({"doc":doc,"source":lab,"offset":r['offset'],"target":r['gold'],
            "n":n,"ranks":vals,"token_ends":[x["to"] for x in trace],"scores":[x["score"] for x in trace]})
        hist['queries']+=1
        hist['appears_at_least_once']+=any(k<=8 for k in vals)
        hist['early']+=vals[0]<=8
        hist['final']+=vals[-1]<=8
        hist['temporary_hit_only']+=min(vals)<=8<min(vals[0],vals[-1])
        hist['no_hit_at_any_time']+=min(vals)>8
        hist['at_least_one_demotion']+=any(i<j for i,j in zip(vals,vals[1:]))
        hist['at_least_one_promotion']+=any(i>j for i,j in zip(vals,vals[1:]))
        hist['falls_out_after_any_hit']+=any(i<=8<j for i,j in zip(vals,vals[1:]))
    return streams,expected

def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--reps',type=int,default=5)
    opt=p.parse_args()
    begin = ns()
    nrn = selftest()
    tk=Tokenizer.from_file(str(TOKENIZER))
    counts,hist = Counter(),Counter()
    samples,queries = [],[]
    methods = ['full','inc','full_int','inc_int']
    plans = [(k,m) for k in ('live','both','end') for m in methods if k=='live' or m in ('full','inc','inc_int')]
    times = {k+'_'+m:[0]*(opt.reps+1) for k,m in plans}
    workloads = defaultdict(Counter)
    rng = random.Random(190)
    for j,meta,d,refs in load():
        ix=nr.Index()
        for label,s in d.items():
            if label in refs:
                stream,expected = audit_article(ix,tk,s,refs[label],meta,j,label,counts,hist,samples,queries)
                for k,m in plans:
                    out,c = replay(ix,stream[k],m,True)
                    misses = sum(a!=b for a,b in zip(out,expected[k]))
                    assert len(out)==len(expected[k])
                    if m.endswith("int"): assert not misses
                    workloads[k+"_"+m].update(c)
                    workloads[k+"_"+m].update(outputs=len(out),differences=misses)
                for rep in range(opt.reps+1):
                    rng.shuffle(plans)
                    for k,m in plans:
                        t=ns()
                        out,_=replay(ix,stream[k],m)
                        times[k+'_'+m][rep]+=ns()-t
            ix.put(label,s)
    assert hist['early']==114 and hist['final']==152
    assert counts['prefix_postings']==workloads['live_full']['summands']
    assert workloads['live_inc']['summands']==workloads['end_inc']['summands']
    logs = {k:{"median_ms":st.median(r[1:])/1e6,"samples_ms":[t/1e6 for t in r[1:]],
            **dict(workloads[k])} for k,r in times.items()}
    result = {"plan":"Exploratory. Requests on same article share prefixes. Immediately mask all possible unfinished identifiers causally. Endpoints matched to frozen 243 references. Scoring never receives pointer contents. Only completed earlier articles in history.",
        "oracle":"All candidate scores recomputed with math.fsum on every requested prefix. Frozen endpoint ranks also checked against natural_ref. Integer variant stores exact binary64 summands on 2^-96 grid (runtime representability check on every summand in audit) and rounds total to nearest binary64 once.",
        "contract":"live = once per complete native unit during active intervals; both = pointer time and end; end = unique sentence ends only. Units with overlapping offsets are inseparable. No rank requests outside these intervals.",
        "timing":"CPU. Precomputed causal releases as common input, one warmup per article, random method order. Includes term queue, fresh query stats and top-8 maintenance, excludes phrase masking, tokenizer, history build and validation. full = sparse postings from scratch at each request, inc = new postings plus previous winners only. No speedup extrapolation to GPU or all-pairs semantic extraction.",
        "selftest_prefixes":nrn,"timeline":dict(counts),"hits":dict(hist),"work":logs,
        "example":samples,"time_s":(ns()-begin)/1e9,"sample_peak_mib":getattr(psutil.Process().memory_info(),"peak_wset",0)/2**20,
        "versions":{"python":platform.python_version(),"regex":regex.__version__,"tokenizers":tokenizers.__version__,"revision":REV},
        "hashes":fingerprints("natural_ref.py","natural_ref_sources.json","natural_ref_rows.json","evidence_units.py",Path(__file__).name)}
    nr.dump(BASE/'prefix_evidence_results.json',result)
    nr.dump(BASE/'prefix_evidence_rows.json',queries)
    print(counts,hist,flush=True)
    for k,r in logs.items(): print(k,{k:v for k,v in r.items() if k!='samples_ms'},flush=True)
    print([(o["piece"],o["rank"]) for o in samples])
if __name__=='__main__': main()
