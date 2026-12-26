"""Separate exactness checks and a deterministic replay of cache membership.

The replay uses native pretoken boundaries, never timing samples. It counts
successful byte-pair merges and misses in a model of tokenizers 0.23.2.
No inference. No shared state between the benchmark and these checks.
"""
from crossdoc_bench import (TK,REV,HERE,SHA,SHA256,docs,
    Tokenizer,ns,Counter,OrderedDict,psutil)
import crossdoc_bench as bench
import json
from pathlib import Path

def audit_doc(s,tk):
    assert tk.normalizer.normalize_str(s)==s and not bench.SPECIAL.search(s)
    e=tk.encode(s,add_special_tokens=False)
    ids=e.ids
    spans=e.offsets
    del e
    result=[]
    unit=tk.pre_tokenizer.pre_tokenize_str(s)
    end=cursor=0
    for form,(a,b) in unit:
        assert end==a and b>a
        end=b
        piece=s[a:b]
        x,y=bench.whole(piece)
        assert len(form)==len(piece.encode('utf8'))
        assert x==ids[cursor:cursor+len(x)]
        assert [(a+i,a+j) for i,j in y]==spans[cursor:cursor+len(x)]
        cursor+=len(x)
        merged=len(form)-len(x)
        assert merged>=0
        result.append((piece,len(form.encode('utf8')),len(form),len(x),merged))
    assert end==len(s) and cursor==len(ids)
    assert sum(t[-1]for t in result)==len(s.encode('utf8'))-len(ids)
    return result,ids[0]

class Policy:
    """Cost tiers only use prior completed misses. Payload depends on the policy."""
    def __init__(self,kind,cap,lanes):
        self.d=OrderedDict()
        self.kind=kind
        self.cap=cap
        self.bytes=0
        self.max_bytes=0
        self.max_count=0
        self.budget=bench.BYTES//lanes
    def visit(self,z,phase,doc,lane):
        piece,w,n,ids,m=z
        hit=self.d.get(piece)
        if hit:
            if self.kind=='lru' or self.kind=='lru_nonzero':
                self.d.move_to_end(piece)
            return hit
        if not self.cap:return
        if self.kind=='native':
            if w>=256 or len(self.d)>=self.cap:return
        elif self.kind=='lru_nonzero' and m==0:return
        cost=n+12*ids
        if self.kind in ('lru','lru_nonzero'):
            if cost>self.budget:return
            while len(self.d)>=self.cap or self.bytes+cost>self.budget:
                self.bytes-=self.d.popitem(last=False)[1][-1]
        self.d[piece]=(phase,doc,lane,cost)
        self.bytes+=cost
        self.max_count=max(self.max_count,len(self.d))
        self.max_bytes=max(self.bytes,self.max_bytes)

def replay(rows,kind,total_cap,private,reset=False):
    slots=4 if private else 1
    policy=[Policy(kind,total_cap//slots,slots) for _ in range(slots)]
    phases=[]
    for t in range(1 if reset else 3):
        stats=Counter()
        groups=range(0,len(rows),4)
        for g in (groups if t!=1 else reversed(groups)):
            for lane in range(4):
                doc=g+(lane+int(t==2))%4
                p=policy[lane] if private else policy[0]
                if reset:
                    p.d.clear()
                    p.bytes=0
                for z in rows[doc]:
                    piece,w,n,ids,m=z
                    hit=p.visit(z,t,doc,lane)
                    stats['pieces']+=1
                    stats['bytes']+=n
                    stats['ids']+=ids
                    stats['all_merges']+=m
                    if hit:
                        prev,owner,src,_=hit
                        k='other_doc' if owner!=doc else ('same_doc_old' if prev!=t else 'local')
                        stats[k+'_merges']+=m
                        stats['same_lane_merges' if src==lane else 'other_lane_merges']+=m
                        stats['hit_ids']+=ids
                        stats['hit_merges']+=m
                        stats['hits']+=1
                    else:
                        stats['miss_merges']+=m
                        stats['miss_raw_bytes']+=n
                        stats['miss_ids']+=ids
                        stats['miss_pieces']+=1
                        stats['zero_merge_misses']+=int(m==0)
        assert stats['hit_merges']+stats['miss_merges']==stats['all_merges']
        assert stats['miss_merges']==stats['miss_raw_bytes']-stats['miss_ids']
        phases.append(stats)
    return dict(phase=[dict(c) for c in phases],total_keys_peak=sum(s.max_count for s in policy),
        ideal_peak_payload=sum(s.max_bytes for s in policy))

def bad_examples():
    found=[]
    for left,right in [('人力','资源'),('准','入'),('第','一'),('人民','政府'),
                       ('pipe','line'),('e','\u0301'),('应','当'),('民','法'),('a ',' b')]:
        ids,off=bench.whole(left+right)
        i,o=bench.whole(left); j,p=bench.whole(right)
        alt=i+j,o+[(a+len(left),b+len(left)) for a,b in p]
        if (ids,off)!=alt:found.append(dict(left=left,right=right,ref=(ids,off),split=alt))
    assert len(found)>=3
    return found

def run():
    t0=ns()
    bench.tk=Tokenizer.from_file(str(TK))
    bench.setup()
    tk=bench.tk
    tk.model._resize_cache(0)
    p=psutil.Process()
    result=dict(bench_sha256=SHA256((HERE/'crossdoc_bench.py').read_bytes()),
        audit_sha256=SHA256(Path(__file__).read_bytes()),tk_sha256=SHA,tk_rev=REV,
        case='first-seen document order by wave, thread 0 to 3 within wave, sequential inside a document',
        internal='Source-based prediction only. Native tokenizer not instrumented.',
        bad_examples=bad_examples(),datasets={})
    for name,data in docs().items():
        for design in ['main','disjoint']:
            d=json.loads((HERE/f'crossdoc_{name}_{design}.json').read_text(encoding='utf8'))
            assert d['files']['crossdoc_bench.py']==result['bench_sha256']
            meta=d['metadata']
            subset=[data[i][k:]for i,k in zip(meta['indices'],meta['cuts'])]
            assert SHA256(b''.join(s.encode()for s in subset))==meta['sha256_in']
            items=[audit_doc(s,tk) for s in subset]
            rows=[x for x,_ in items]
            if design=='disjoint':assert len(set(f for _,f in items))==len(items)
            assert sum(t[3]for doc in rows for t in doc)==meta['ids']
            assert sum(t[-1]for doc in rows for t in doc)==meta['utf8']-meta['ids']
            baseline=meta['utf8']-meta['ids']
            uniq={u[0]:u for row in rows for u in row}
            mandatory=sum(u[-1]for u in uniq.values())
            perdoc=sum(sum(item[-1]for item in {u[0]:u for u in d}.values())for d in rows)
            perlane=sum(sum(item[-1]for item in {u[0]:u for d in rows[i::4]for u in d}.values())
                        for i in range(4))
            counts=dict(unique_pieces=len(uniq),unique_bytes=sum(u[2]for u in uniq.values()),
                unique_merges=mandatory,all_merges=baseline,
                doc_unique_merges=perdoc,lane_unique_merges=perlane,
                unique_at_least_256_transformed_bytes=sum(u[1]>=256 for u in uniq.values()),
                unique_zero_merge_units=sum(u[-1]==0 for u in uniq.values()))
            res=result['datasets'][f'{name}_{design}']=dict(counts=counts,replays={})
            assert baseline>=perdoc>=perlane>=mandatory
            res['replays']['native_2048_each_doc']=replay(rows,'native',8192,True,True)
            res['replays']['lru_2048_each_doc']=replay(rows,'lru',8192,True,True)
            for kind in ['native','lru','lru_nonzero']:
                for cap in ([512,8192,16384,40000] if kind=='native' else [512,8192]):
                    for private in [True,False]:
                        k=f"{kind}_{cap}_"+('private' if private else 'shared')
                        val=replay(rows,kind,cap,private)
                        assert val['phase'][0]['miss_merges']>=mandatory
                        res['replays'][k]=val
            print(name,design,counts,round(p.memory_info().peak_wset/2**20,1),flush=True)
            del rows,items,uniq
    result['peak_mib']=p.memory_info().peak_wset/2**20
    result['elapsed_s']=round((ns()-t0)/1e9,3)
    (HERE/'crossdoc_audit.json').write_text(json.dumps(result,indent=1,ensure_ascii=False)+'\n',encoding='utf8')

if __name__=='__main__':run()
