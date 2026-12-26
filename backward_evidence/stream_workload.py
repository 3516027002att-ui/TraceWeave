"""Frozen, real-document replay. No network. Report primitive counts and costs separately.

Each complete line is a record, terminated with two newlines; no arbitrary BPE cut.
Key = nonempty closed single-backtick inline literal <=96 chars, once per record.
Contract A: keep all IDs and return every matching record with its native token IDs.
Contract B: return the same evidence (including IDs); IDs outside evidence optional.
All counts use the same tokenizer. This workload is reference lookup, not entailment.
"""
from __future__ import annotations
import os
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
from pathlib import Path
from dataclasses import dataclass
from collections import defaultdict,Counter
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier,Lock
from array import array
from itertools import chain
from time import perf_counter_ns,process_time_ns
from hashlib import sha256
from tokenizers import Tokenizer
from probe import DEFAULT,REV
import platform,json,sys,re,random,statistics,gc,math,argparse,tokenizers

OUT=Path(__file__).resolve().parent
DEFAULT_DOCS=Path('D:/Repository/OpenO1/docs')
KEY=re.compile(r'(?<!\x60)\x60([^\x60\r\n]{1,96})\x60(?!\x60)')
def keys(s):return tuple(dict.fromkeys(KEY.findall(s)))
def digest(b):return sha256(b).hexdigest()
def quant(v,p):
    x=sorted(v)
    k=(len(x)-1)*p
    return x[int(k)]+(x[math.ceil(k)]-x[int(k)])*(k-int(k))
def make_inputs(root):
    paths=sorted(root.rglob('*.md'), key=lambda f:f.relative_to(root).as_posix().lower())
    files={}
    lines=[]
    for f in paths:
        data=f.read_bytes()
        files[f.relative_to(root).as_posix()]=digest(data)
        lines.extend(s.rstrip()+'\n\n' for s in data.decode('utf8').splitlines() if s.strip())
    return lines,files
def pack(seq):return array('I',seq).tobytes()
def encode(tk,s):return pack(tk.encode(s,add_special_tokens=False).ids)
def check_boundaries(tk,lines,native):
    # This is a calibration audit. Never hand reference IDs to a measured method.
    assert len(pack([1]))==4
    raw=''.join(lines)
    def test(s):
        return encode(tk,s)
    assert test(raw)==b''.join(native),'Record join changed native ids. Use a safe boundary or rescan.'
    sample=raw[:8192]
    checks={}
    for c in (1,4,16,64,128,256,512):
        blocks=[sample[i:i+c] for i in range(0,len(sample),c)]
        ids=[test(s) for s in blocks]
        bad=sum(test(a+b)!=x+y for a,b,x,y in zip(blocks,blocks[1:],ids,ids[1:]))
        checks[c]={'adjacent_joins':len(blocks)-1,'bad':bad,'tokens':sum(map(len,ids))//4,
                   'equal_to_full':b''.join(ids)==test(sample)}
    return dict(lines=len(lines),characters=len(raw),tokens=sum(map(len,native))//4,
                complete_join_equal=True,raw_sample_chars=len(sample),sample_tokens=len(test(sample))//4,
                arbitrary_character_cuts=checks)
@dataclass
class Replay:
    root:tuple[int,...]
    tails:list[list[tuple[int,...]]]
    requests:list[list[str]]
    ref:list
    counts:dict
    name:str
def partition(items,sizes,rounds):
    assert len(items)>=rounds
    target=sum(sizes[i] for i in items)
    pos=0
    acc=0
    out=[]
    for r in range(rounds):
        start=pos
        while pos<len(items)-(rounds-1-r) and (start==pos or acc*rounds<(r+1)*target):
            acc+=sizes[items[pos]]
            pos+=1
        out.append(tuple(items[start:pos]))
    assert pos==len(items) and all(out)
    return out
def plan(tk,lines,native,P,K,N,R,offset,scenario='mixed'):
    sizes=[len(v)//4 for v in native]
    # Disjoint line IDs across branches. No deduplication based on equal text.
    at=offset
    def take(n,minimum=0):
        nonlocal at
        total=0
        rows=[]
        while total<n or len(rows)<minimum:
            if at-offset>=len(lines):raise ValueError('Replay would reuse a line ID')
            j=at%len(lines)
            at+=1
            total+=sizes[j]
            rows.append(j)
        return tuple(rows)
    root=take(P)
    tails=[partition(take(N,R),sizes,R) for _ in range(K)]
    fields=[keys(s) for s in lines]
    root_keys=list(dict.fromkeys(k for i in root for k in fields[i]))
    root_hist=Counter(k for i in root for k in fields[i])
    queries=[]; ref=[]; misses=0; total=0; sibling_tests=0
    counts=Counter()
    corpus=set(root)
    selected=set()
    for b,stream in enumerate(tails):
        req=[]
        ans=[]
        local=[]
        vis=list(root)
        private_keys=[k for batch in tails[(b+1)%K] for i in batch for k in fields[i]]
        for r,batch in enumerate(stream):
            vis.extend(batch)
            local.extend(k for i in batch for k in fields[i])
            corpus.update(batch)
            # Deliberate sibling-only requests are negative sentinels for isolation.
            invalid=[k for k in private_keys if k not in root_hist and k not in local]
            pos=b*13+r*7
            pool=local or root_keys
            if r%4==1 and root_keys:pool=root_keys
            if r%4==2 and K>1 and invalid and scenario=='mixed':
                pool=invalid
                sibling_tests+=1
            if scenario=='popular' and root_keys:pool=[root_hist.most_common(1)[0][0]]
            if scenario=='spread':pool=(root_keys+local) or []
            key=pool[pos%len(pool)] if pool else '\0missing'
            # Brute-force reference, filtering by public literal extraction, no mutable postings.
            answer=tuple((i,native[i]) for i in vis if key in fields[i])
            if not answer:misses+=1
            total+=len(answer)
            selected.update(i for i,_ in answer)
            counts['repeat']+=sum(sizes[i] for i in vis)
            req.append(key);ans.append(answer)
        queries.append(req)
        ref.append(ans)
        # Includes every newly formed join, also after wrap-around and root-to-child.
        joined=''.join(lines[i] for i in vis)
        assert encode(tk,joined)==b''.join(native[i] for i in vis)
    nroot=sum(sizes[i] for i in root)
    ntotal=sum(sizes[i] for i in corpus)
    counts.update({'root':nroot,'new':ntotal-nroot,'independent':ntotal+(K-1)*nroot,'shared':ntotal,
                   'demand':sum(sizes[i] for i in selected),'records':len(corpus),'used_records':len(selected),
                   'indexed_postings':sum(len(fields[i]) for i in corpus),'requests':K*R,
                   'misses':misses,'sibling_only_probes':sibling_tests,'returned_occurrences':total,
                   'returned_tokens':sum(len(raw)//4 for req in ref for ans in req for i,raw in ans),
                   'utf8_bytes':sum(len(lines[i].encode('utf8')) for i in corpus)})
    counts.update({'exact_root_tokens':nroot})
    return Replay(root,tails,queries,ref,dict(counts),f'{scenario}_P{P}_K{K}_N{N}_R{R}_O{offset}')
class Index:
    __slots__=('tk','lines','eager','post','cache','locks','n','scanned')
    def __init__(self,tk,lines,eager,shared=False):
        self.tk=tk
        self.lines=lines
        self.eager=eager
        self.post=defaultdict(list)
        self.cache={}
        self.locks=[Lock() for _ in range(32)] if shared else None
        self.n=0
        self.scanned=0
    def add(self,ii):
        for i in ii:
            s=self.lines[i]
            self.scanned+=len(s)
            for key in keys(s):self.post[key].append(i)
            if self.eager:self.cache[i]=encode(self.tk,s)
    def get(self,i):
        if i not in self.cache:
            if self.locks:
                with self.locks[i%len(self.locks)]:
                    if i not in self.cache:self.cache[i]=encode(self.tk,self.lines[i])
            else:self.cache[i]=encode(self.tk,self.lines[i])
        return self.cache[i]
    def lookup(self,q):return tuple((i,self.get(i)) for i in self.post.get(q,()))
    def stats(self):
        return (sum(len(z)//4 for z in self.cache.values()),self.scanned,len(self.cache),sum(map(len,self.post.values())))
def bench(tk,lines,r,method,pool):
    worker_n=len(r.tails)
    barrier=Barrier(worker_n,timeout=60.)
    all_ids=method!='demand'
    t0=perf_counter_ns();c0=process_time_ns()
    shared=method in ('shared','demand')
    main=Index(tk,lines,all_ids,shared and not all_ids) if shared else None
    if shared:main.add(r.root)
    def branch(b):
        barrier.wait()
        out=[];lat=[]
        local=Index(tk,lines,all_ids)
        if method=='independent':local.add(r.root)
        vis=list(r.root) if method=='repeat' else None
        old=[]
        for ii,q in zip(r.tails[b],r.requests[b]):
            t1=perf_counter_ns()
            if method=='repeat':
                vis.extend(ii)
                local=Index(tk,lines,True)
                local.add(vis)
                old.append(local.stats())
            else:local.add(ii)
            out.append((main.lookup(q) if main else ())+local.lookup(q))
            lat.append((perf_counter_ns()-t1)/1e6)
        return out,lat,old or [local.stats()]
    res=list(pool.map(branch,range(worker_n)))
    wall=(perf_counter_ns()-t0)/1e6
    cpu=(process_time_ns()-c0)/1e6
    assert [x[0] for x in res]==r.ref
    stats=[tuple(s) for x in res for s in x[2]]
    if shared:stats.append(main.stats())
    billed,scanned,encoded,posted=map(sum,zip(*stats))
    assert billed==r.counts[method],(method,billed,r.counts)
    latency=[d for x in res for d in x[1]]
    return {'cpu_ms':cpu,'wall_ms':wall,'request_p95_ms':quant(latency,.95),'tokens':billed,
            'records_encoded':encoded,'scanned_chars':scanned,'postings_built':posted,
            'id_bytes_produced':billed*4}
def run_case(tk,lines,r,reps=5,repeat=False):
    methods=['independent','shared','demand']+(['repeat'] if repeat else [])
    rng=random.Random(1023)
    data={m:[] for m in methods}
    with ThreadPoolExecutor(max_workers=len(r.tails)) as pool:
        for j in range(reps+1):
            rng.shuffle(methods)
            for m in methods:
                row=bench(tk,lines,r,m,pool)
                if j:data[m].append(row)
    result={'scenario':r.name,'counts':r.counts,'equal_evidence':True,'timings':{}}
    for m,rows in data.items():
        result['timings'][m]={**{k:round(statistics.median(x[k] for x in rows),5) for k in rows[0]},
            'wall_samples_ms':[round(x['wall_ms'],4) for x in rows],
            'cpu_samples_ms':[round(x['cpu_ms'],4) for x in rows]}
    print(r.name,[r.counts[k] for k in ('repeat','independent','shared','demand','requests','misses')],
          {m:round(v['wall_ms'],2) for m,v in result['timings'].items()},flush=True)
    return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--docs',type=Path,default=DEFAULT_DOCS)
    p.add_argument('--tokenizer',type=Path,default=DEFAULT/'tokenizer.json')
    p.add_argument('--reps',type=int,default=7)
    p.add_argument('--out',type=Path,default=OUT/'stream_results.json')
    args=p.parse_args()
    tk=Tokenizer.from_file(str(args.tokenizer))
    lines,files=make_inputs(args.docs)
    native=[encode(tk,s) for s in lines]
    calibration=check_boundaries(tk,lines,native)
    print(calibration,flush=True)
    result={'python':platform.python_version(),'tokenizers':tokenizers.__version__,'tokenizer_revision_default':REV,
        'tokenizer_sha256':digest(args.tokenizer.read_bytes()),'files':files,'calibration':calibration,
        'repeats':args.reps,'warmups':1,'CPU_only':True,
        'protocol':'End-to-end CPU from preloaded records incl shared construction, Python threads, branch indexing, lookup, native ID packing and work counters. Excludes workload construction, correctness audit and pool startup. No model. Per-request times exclude prefix preparation.',
        'results':[]}
    configs=[(8192,k,1024,8,0,'mixed') for k in (1,4,8,16)]
    configs.extend((p,8,1024,8,0,'mixed') for p in (0,2048,32768))
    configs.extend((8192,8,1024,r,0,'mixed') for r in (1,4,16))
    configs.extend((8192,8,1024,8,0,s) for s in ('popular','spread'))
    configs.extend((8192,8,1024,8,o,'mixed') for o in (508,1050,1512,2117,2620))
    for P,K,N,R,O,S in configs:
        workload=plan(tk,lines,native,P,K,N,R,O,S)
        run_repeat=(P,K,R,O,S)==(8192,8,8,0,'mixed')
        result['results'].append(run_case(tk,lines,workload,args.reps,run_repeat))
        args.out.write_text(json.dumps(result,indent=1,ensure_ascii=False)+'\n',encoding='utf8')
if __name__=='__main__':main()
