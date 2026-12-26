"""Exact document replay. No model; use python -B crossdoc_bench.py.

Each fresh worker owns a native thread-local BPE cache. Explicit caches hold
text, IDs and relative character offsets only. Never memoize contextual features.
"""
import os
os.environ['TOKENIZERS_PARALLELISM']='false'
from pathlib import Path
from tokenizers import Tokenizer
from time import perf_counter_ns as ns
import sys
HERE=Path(__file__).resolve().parent
REV="1ea54127d3bd52f6d753d9257b32a6380b873907"
SHA="06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523"
TK=Path.home()/'.cache/huggingface/hub/models--Mapika--decider-0.8b/snapshots'/REV/'tokenizer.json'
if __name__=='__main__':
    started=ns()
    tk=Tokenizer.from_file(str(TK))
    load_ns=ns()-started
import tokenizers,hashlib,json,statistics,platform,tempfile,urllib.request,re,psutil,random
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier,RLock
from collections import OrderedDict,Counter
from bisect import bisect_left
from array import array
from itertools import chain,product
from time import process_time_ns as cpu
import natural_ref as nr
SEED=17691
BYTES=2*2**20
BREAK=re.compile(r'\n(?=\S)')
SHA256=lambda b:hashlib.sha256(b).hexdigest()

def docs():
    spec=json.loads(nr.MANIFEST.read_text(encoding='utf8'))
    assert SHA256(Path(nr.__file__).read_bytes())==spec['script_sha256']
    laws=[]
    for row in spec['sources']:
        terms=nr.parse(nr.getraw(row['url'],row['cache_name']))
        assert nr.body_hash(terms)==row['text_sha256']
        laws.append('\n'.join(terms.values()))
    md=[]
    base=Path(tempfile.gettempdir())/'crossdoc_text_v1'
    base.mkdir(exist_ok=True)
    for row in json.loads((HERE/'crossdoc_sources.json').read_text())['rows']:
        key=row['sha256']
        assert re.fullmatch('[0-9a-f]{64}',key)
        u=row['url']
        assert u.startswith('https://raw.githubusercontent.com/vuejs-translations/docs-zh-cn/')
        p=base/('crossdoc_'+key+'.md')
        if not p.exists():
            with urllib.request.urlopen(u,timeout=20) as f:data=f.read(500001)
            assert SHA256(data)==key
            p.write_bytes(data)
        data=p.read_bytes()
        assert SHA256(data)==key
        md.append(data.decode('utf8'))
    assert len(laws)==len(set(laws))==36 and len(md)==len(set(md))==24
    return dict(laws=laws,markdown=md)

def packed(out):
    ids,off=out
    assert len(ids)==len(off)
    return array('I',ids).tobytes(),array('I',chain.from_iterable(off)).tobytes()

def whole(s):
    e=tk.encode(s,add_special_tokens=False)
    return e.ids,e.offsets

class Store:
    """LRU, one lookup per candidate. Limit by entries and ideal packed data bytes."""
    def __init__(self,capacity,bytecap):
        self.limit,self.bytecap=capacity,bytecap
        self.d=OrderedDict()
        self.n=self.peak=self.peakkeys=self.drops=0
        self.lock=RLock()
    def get(self,key):
        with self.lock:
            x=self.d.get(key)
            if x is not None:self.d.move_to_end(key)
            return x
    def add(self,key,doc,phase,lane,segment):
        cost=len(key.encode())+len(segment[0])*12
        if cost>self.bytecap:return
        with self.lock:
            if key in self.d:return
            while len(self.d)>=self.limit or self.n+cost>self.bytecap:
                self.n-=self.d.popitem(last=False)[1][-1]
                self.drops+=1
            self.d[key]=(doc,phase,lane,segment,cost)
            self.n+=cost
            self.peak=max(self.peak,self.n)
            self.peakkeys=max(self.peakkeys,len(self.d))

def boundaries(s):
    a=0
    for m in BREAK.finditer(s):
        yield a,m.end()
        a=m.end()
    if a<len(s):yield a,len(s)

def tracks(cache,key,idx,phase,lane,stats):
    z=cache.get(key)
    if z is None:return None
    owner,t,origin,payload,_=z
    n=len(payload[0])
    stats['hits']+=1
    stats['hit_ids']+=n
    stats['hit_chars']+=len(key)
    stats['other_lane_ids' if origin!=lane else 'same_lane_ids']+=n
    k='other_doc_ids' if owner!=idx else ('local_ids' if t==phase else 'same_doc_old_ids')
    stats[k]+=n
    return payload

def process(s,idx,phase,lane,mode,cache):
    count=Counter()
    def encode(x):
        seg=whole(x)
        count['calls']+=1
        count['input_chars']+=len(x)
        count['input_ids']+=len(seg[0])
        return seg
    if mode=='native':return encode(s),count
    if mode=='doc':
        result=tracks(cache,s,idx,phase,lane,count)
        if result is None:
            result=encode(s)
            cache.add(s,idx,phase,lane,result)
        # Same flat-list contract. Never return the cache's mutable list.
        else:result=(result[0].copy(),result[1].copy())
        return result,count
    if tk.normalizer.normalize_str(s)!=s or SPECIAL.search(s):
        count["fallback"]+=1
        return encode(s),count
    ids=[]
    offsets=[]
    def emit(a,payload):
        ids.extend(payload[0])
        if not a:offsets.extend(payload[1])
        else:offsets.extend((a+x,a+y) for x,y in payload[1])
    if mode=='unit':
        # First step is the native isolated regex. ByteLevel does no further split.
        for part,(a,b) in PRE.pre_tokenize_str(s):
            payload=tracks(cache,part,idx,phase,lane,count)
            if payload is None:
                payload=encode(part)
                cache.add(part,idx,phase,lane,payload)
            emit(a,payload)
    else:
        assert mode=='lines'
        pending=[]
        def flush():
            if not pending:return
            begin=pending[0][0]
            end=pending[-1][1]
            seg=encode(s[begin:end] if begin or end<len(s) else s)
            emit(begin,seg)
            left=0
            for a,b,key in pending:
                right=bisect_left(seg[1],(b-begin,),left)
                assert left<right and seg[1][right-1][1]==b-begin
                v=a-begin
                payload=seg[0][left:right],[(x-v,y-v) for x,y in seg[1][left:right]]
                cache.add(key,idx,phase,lane,payload)
                left=right
            pending.clear()
        for a,b in boundaries(s):
            key=s[a:b]
            payload=tracks(cache,key,idx,phase,lane,count)
            if payload is None:pending.append((a,b,key))
            else:
                flush()
                emit(a,payload)
        flush()
    return (ids,offsets),count

def setup():
    global PRE,SPECIAL
    assert __debug__ and tokenizers.__version__=='0.23.2' and SHA256(TK.read_bytes())==SHA
    PRE=tk.pre_tokenizer[0]
    SPECIAL=re.compile('|'.join(re.escape(v.content) for v in tk.get_added_tokens_decoder().values()))
    assert len(tk.get_added_tokens_decoder())==33
    assert array('I').itemsize==4
    assert json.loads(PRE.__getstate__())['behavior']=='Isolated'

def trial(data,refs,cfg):
    mode,width,internal,cap,shared=cfg
    tk.model._resize_cache(internal)
    slots=1 if shared else width
    stores=[Store(cap//slots,BYTES//slots) for i in range(slots)] if mode!='native' else []
    barrier=Barrier(width,timeout=35)
    def worker(lane):
        cache=stores[0 if shared else lane] if stores else None
        runs=[]
        for phase in range(3):
            rows=[]
            groups=range(0,len(data),width)
            for group in (groups if phase!=1 else reversed(groups)):
                i=group+(lane+int(phase==2))%width
                # Equal strings across rounds must hash and compare by value.
                s=data[i].encode().decode()
                barrier.wait()
                start=ns()
                out,c=process(s,i,phase,lane,mode,cache)
                end=ns()
                barrier.wait()
                assert packed(out)==refs[i],(mode,phase,i)
                assert c['input_ids']+c['hit_ids']==len(out[0])
                assert c['input_chars']+c['hit_chars']==len(s)
                rows.append((start,end,c))
                del out
            runs.append(rows)
        return runs
    start=ns(); cstart=cpu()
    with ThreadPoolExecutor(max_workers=width) as pool:
        runs=list(pool.map(worker,range(width)))
    overall=(ns()-start)/1e6
    ctotal=(cpu()-cstart)/1e6
    stats=[]
    for phase in range(3):
        times=[]
        count=Counter()
        for group in zip(*(lane[phase] for lane in runs)):
            times.append((max(e for a,e,c in group)-min(a for a,e,c in group))/1e6)
            for _,_,c in group:count.update(c)
        stats.append(dict(wall_ms=round(sum(times),4),first_wave_ms=round(times[0],4),
                count=dict(count)))
    return dict(phase=stats,including_checks_wall_ms=round(overall,4),
                including_checks_cpu_ms=round(ctotal,4),payload=sum(s.peak for s in stores),
                peak_keys=sum(s.peakkeys for s in stores),evictions=sum(s.drops for s in stores))

def validate():
    rng=random.Random(SEED)
    atoms=['A','b',"'",'ll','re',' ','\t','\n','\r','\r\n','   ','12','①',
           '中','文','💡','🤝','👍🏽','e\u0301','ée','\u2028','\u200d','가','，','。','?','!!']
    tests=['','a\n\nb','中\n\t\n文','a\n b','{} \r\n中','同一行\n同一行\n同一行\n','四行\n  \n\t\n,AB']
    tests.extend('前\n'+v.content+'后\n' for v in tk.get_added_tokens_decoder().values())
    tests.extend(''.join(rng.choices(atoms,k=rng.randint(3,80))) for _ in range(700))
    tests.extend(''.join(p) for p in product(['a',"'s",' ','\n','！','中'],repeat=4))
    tests.extend(''.join(rng.choices(atoms[:18],k=rng.randint(3,60))) for _ in range(500))
    stats={}
    for mode in ['lines','unit','doc']:
        store=Store(64,8192)
        values=Counter()
        for i,s in enumerate(tests):
            out,c=process(s,i,0,0,mode,store)
            assert out==whole(s),(mode,s,out,whole(s))
            values.update(c)
        stats[mode]=dict(cases=len(tests),fallback=values['fallback'])
    return stats

def schedule(data,force_unique=False):
    # Separate the longest documents across waves. Use identical order for all methods.
    ix=sorted(range(len(data)),key=lambda i:-len(data[i]))
    waves=len(data)//4
    ix=[ix[w+j*waves] for w in range(waves) for j in range(4)]
    assert len(set(ix))==len(data)
    cuts=[]
    seen=set()
    for i in ix:
        s=data[i]
        k=0
        if force_unique:
            for k in [0]+[m.end() for m in BREAK.finditer(s)]:
                first=whole(s[k:k+128])[0][0]
                if first not in seen:break
            assert first not in seen
            seen.add(first)
        cuts.append(k)
    texts=[data[i][a:] for i,a in zip(ix,cuts)]
    ref=[packed(whole(s)) for s in texts]
    first=[r[0][:4] for r in ref]
    if force_unique:assert len(set(first))==len(first)
    measure=dict(indices=ix,cuts=cuts,documents=len(texts),chars=sum(map(len,texts)),
        utf8=sum(len(s.encode()) for s in texts),distinct_first_ids=len(set(first)),
        ids=sum(len(x[0])//4 for x in ref),first_wave_ids=sum(len(x[0])//4 for x in ref[:4]),
        sha256_in=SHA256(b''.join(s.encode() for s in texts)),
        sha256_out=SHA256(b''.join(z for x in ref for z in x)))
    return texts,ref,measure

def summarize(rows):
    def med(v):return round(statistics.median(v),4)
    res=[]
    for phase in range(3):
        data=[r['phase'][phase] for r in rows]
        covers=set().union(*(e['count'] for e in data))
        res.append(dict(wall_ms=med([e['wall_ms']for e in data]),
            first_wave_ms=med([e['first_wave_ms']for e in data]),
            count={k:med([e['count'].get(k,0)for e in data])for k in sorted(covers)}))
    return dict(phase=res,max_payload=max(e['payload'] for e in rows),
        max_keys=max(e['peak_keys']for e in rows),max_drops=max(e['evictions']for e in rows))

def main():
    assert len(sys.argv)==3 and sys.argv[1] in ('laws','markdown')
    name,design=sys.argv[1:]
    assert design in ('main','disjoint','small','smoke','one')
    setup()
    tk.model._resize_cache(0)
    extra=validate()
    data,ref,metadata=schedule(docs()[name],design=='disjoint')
    print('validation',name,design,extra,metadata,flush=True)
    config={
        'native0':('native',4,0,0,False),
        'native':('native',4,4096,0,False),
        'native_equal':('native',4,2048,0,False),
        'unit_private':('unit',4,0,8192,False),
        'unit_share':('unit',4,0,8192,True),
        'lines_private':('lines',4,2048,8192,False),
        'lines_share':('lines',4,2048,8192,True),
        'doc_share':('doc',4,2048,8192,True),
    }
    if design=='one':
        config={'native_default':('native',1,10000,0,False),
                'native0':('native',1,0,0,False)}
    if design=='small':
        config={'native_small':('native',4,128,0,False),
            'unit_private_small':('unit',4,0,512,False),'unit_share_small':('unit',4,0,512,True),
            'lines_private_small':('lines',4,128,512,False),'lines_share_small':('lines',4,128,512,True)}
    if design=='disjoint':
        config={k:v for k,v in config.items() if k in ('native','unit_share','lines_share','unit_private')}
    reps=dict(smoke=1,main=5,small=3,disjoint=3,one=3)[design]
    rng=random.Random(SEED)
    rows={k:[]for k in config}
    p=psutil.Process()
    def mem():
        x=p.memory_info()
        return [round(z/2**20,2)for z in (x.rss,x.peak_wset,psutil.virtual_memory().available)]
    res=dict(design=design,name=name,tokenizers=tokenizers.__version__,python=platform.python_version(),
        tokenizer_sha256=SHA,tokenizer_rev=REV,tokenizer_load_ms=round(load_ns/1e6,4),
        files={f:SHA256((HERE/f).read_bytes())for f in ['natural_ref.py','natural_ref_sources.json',
              'crossdoc_sources.json','crossdoc_bench.py']},
        metadata=metadata,budget_payload=BYTES,config=config,reps=reps,seed=SEED,
        config_order=['method','threads','native_per_thread','extra_total_entries','shared'],
        phases=['new_doc_by_wave','same_lane_reverse_wave_order','other_lane_forward_wave_order'],
        checks=extra,orders=[],samples=rows,resources=[mem()])
    for repeat in range(reps):
        names=list(config)
        rng.shuffle(names)
        res['orders'].append(names)
        for k in names:
            r=trial(data,ref,config[k])
            rows[k].append(r)
            res['resources'].append(mem())
            print(repeat,k,[x['wall_ms'] for x in r['phase']],res['resources'][-1],flush=True)
    res['summary']={k:summarize(v) for k,v in rows.items()}
    if design!='smoke':
        (HERE/f'crossdoc_{name}_{design}.json').write_text(json.dumps(res,indent=1)+'\n',encoding='utf8')

if __name__=='__main__':main()
