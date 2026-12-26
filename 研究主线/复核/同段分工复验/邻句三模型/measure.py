"""Fixed native-prefix replication. Offline. Never evaluate Qwen."""
from pathlib import Path
from collections import Counter
from hashlib import sha256
import sys, os, json, time
assert __debug__
sys.dont_write_bytecode=True
B=Path(__file__).resolve().parent
D=B.parent
sys.path.insert(0,str(D))
import joint_read as j
import dual_job as dj
from threadpoolctl import threadpool_info
r,np=j.r,j.np
read,sha,write=j.data,j.sha,r.write_json_exclusive
r.LOW_FREE_MIB,r.PEAK_LIMIT_MIB,r.PAUSE_SECONDS,r.MAX_SECONDS=1750,800,0,240
keys=('dec','bloom','smol')
cuts=j.cuts
S=B/'seal.json'
C=B/'cases.json'
def file(k,ext):return B/(k+'.'+ext)
def folder(k):
    return (Path.home()/'.cache/huggingface/hub' if k=='dec' else Path('D:/model/OpenO1'))/r.base.FOLDERS[k]
def tokenizer(k):
    tk=j.Tokenizer.from_file(str(folder(k)/'tokenizer.json'))
    tk.no_padding()
    tk.no_truncation()
    return lambda x:tk.encode(x,add_special_tokens=False)
def inputs():
    assert sha(j.O)=='87c6b83ae777c32802072f9dfb14fe94f52fdaebdd64914e5694c254e0597329'
    assert sha(j.S)==read(j.O)['seal']=='6c4e6806a581e782635edce620ee5dfbd637b63075a0a9cc6b37c40dfd6f6075'
    assert read(j.S)['pins']==j.pins() and cuts==(169,181,186,193,210)
    slots,texts=j.variants()
    assert texts[0]==read(j.C/'pack.json')['w17']['p'][9]
    qs=read(j.O)['queries']
    assert qs==['The relationship runs '+' '.join(a)+'.' for a in
                [slots[4*i][:4] for i in range(4)]+[slots[i][4:] for i in range(4)]]
    en=tokenizer('qwen')
    rows=[en(s) for s in texts]
    ends={str(n):[t.offsets[n-1][1] for t in rows] for n in cuts}
    for n in cuts:
        for i,s in enumerate(texts):
            assert en(s[:ends[str(n)][i]]).ids==rows[i].ids[:n]
    return dict(texts=texts,queries=qs,ends=ends)
def pin():
    paths=[B/'预案.md',B/'measure.py',B/'guard.py',C,j.S,j.O,j.C/'pack.json',j.C/'qwen.json',
           D/'取材/w17.xml',D/'两处方向程序1/output/cues.json',D/'邻句干扰前.md',D/'先后与方向结果.json']
    paths+=[Path(sys.modules[n].__file__) for n in
            ('joint_read','dual_verify','dual_job','contrast_roles','runner','four_readers',
             'cue_job','return_code','dispatch_fifty','dispatch')]
    src={p.relative_to(D.parent).as_posix():sha(p) for p in paths}
    models={}
    for k in ('qwen',*keys):
        m=folder(k)
        assert sha(m/'tokenizer.json')==dj.hashes[k]
        models[k]=dict(folder=r.base.FOLDERS[k],tokenizer=dj.hashes[k],config=sha(m/'config.json'),
                       weight_expected=r.base.HASH[k] if k!='qwen' else None)
    return dict(files=src,models=models,inputs={k:sha(file(k,'input.json')) for k in keys})
def describe(rows):
    bag=lambda a:tuple(sorted(Counter(a).items()))
    return dict(lengths=list(map(len,rows)),distinct=len(set(map(tuple,rows))),
                bags=len(set(map(bag,rows))),same_bag=all(Counter(a)==Counter(rows[0]) for a in rows))
def native(k,case):
    en=tokenizer(k)
    raw=[en(s) for s in case['texts']]
    full=[x.ids for x in raw]
    q=[en(s).ids for s in case['queries']]
    old=read(D/'两处方向程序1/output/cues.json')[k]
    assert old['lengths']==list(map(len,full))
    assert [[row[p] for p in old['vary']] for row in full]==old['values']
    z={'full':describe(full),'full_ids':full,'query_ids':q,'query_groups':[describe(q[:4]),describe(q[4:])],
       'cuts':{},'not_native':[]}
    for n in cuts:
        ends=case['ends'][str(n)]
        a=[en(s[:t]).ids for s,t in zip(case['texts'],ends,strict=True)]
        assert min(map(len,a))>=24
        matches=[row==f[:len(row)] for row,f in zip(a,full)]
        for i,(row,flag) in enumerate(zip(a,matches)):
            if flag:continue
            p=next((v for v,(u,w) in enumerate(zip(row,full[i])) if u!=w),min(len(row),len(full[i])))
            z['not_native'].append(dict(row=i,cut=n,end=ends[i],first_diff=p,reencoded=row[p:],
               original=full[i][p:p+1],original_span=list(raw[i].offsets[p]) if p<len(full[i]) else []))
        windows=[r[-24:] for r in a]
        z['cuts'][str(n)]=dict(ends=ends,ids=a,prefix=matches,all=describe(a),
            window=describe(windows),window_ids=windows)
    return z
def tree(z):
    # Longest paths first. Re-encoded cuts off the full path get separate branches.
    seq=[row for n in reversed(cuts) for row in z['cuts'][str(n)]['ids']]+z['query_ids']
    address={}
    routes=[]
    for row in seq:
        path=[]
        for t in range(1,len(row)+1):
            path.append(address.setdefault(tuple(row[:t]),len(address)))
        routes.append(path)
    assert len(address)<=1500
    ids=np.array([s[-1] for s in address],dtype='i8')
    parent=np.array([address.get(s[:-1],-1) for s in address],dtype='i8')
    pos=np.array([len(s)-1 for s in address],dtype='i8')
    mask=np.ones((len(ids),len(ids)),dtype=bool)
    for path in routes:
        for i,u in enumerate(path):mask[u,path[:i+1]]=False
    for row,path in zip(seq,routes,strict=True):
        assert ids[path].tolist()==row and parent[path].tolist()==[-1]+path[:-1]
        assert pos[path].tolist()==list(range(len(row)))
        for i,u in enumerate(path):assert np.flatnonzero(~mask[u]).tolist()==path[:i+1]
    by_cut={str(n):routes[i*16:i*16+16] for i,n in enumerate(reversed(cuts))}
    return r.BatchTree(ids,pos,parent,Counter(parent),mask,[]),by_cut,routes[-8:]
def projection(x,paths,q):
    y=j.norm(np.stack([x[p].astype('f8').mean(0) for p in q]))
    result={}
    for n in cuts:
        z=j.norm(np.stack([x[p[-24:]].astype('f8').mean(0) for p in paths[str(n)]]))
        m=z@y.T
        assert m.shape==(16,8) and np.isfinite(m).all()
        result[str(n)]=m.tolist()
    return result
def validate(k):
    assert k in keys and read(S)['pins']==pin()
    c=inputs()
    assert c==read(C)
    z=native(k,c)
    assert z==read(file(k,'input.json'))
    return c,z,*tree(z)
def seal():
    assert not S.exists()
    c=inputs()
    write(C,c)
    for k in keys:
        z=native(k,c)
        tr,p,q=tree(z)
        print(k,len(tr.ids),len(z['not_native']))
        write(file(k,'input.json'),z)
    write(S,dict(when=j.utc(),pins=pin()))
    print(sha(S))
def forward(k):
    meter=r.ResourceMonitor()
    assert meter._sample()>=2350*2**20
    c,z,tr,p,q=validate(k)
    threads=threadpool_info()
    assert threads and all(a['num_threads']==1 for a in threads)
    m=folder(k)
    weight,=m.glob('*.safetensors')
    meter.check()
    digest=sha(weight)
    assert digest==r.base.HASH[k]
    meter.check()
    with weight.open('rb') as f:
        w=r.base.Weights(f,k)
        family,bloom,total,eps=r.validate_config(read(m/'config.json'),k,w)
        ids,cache=r.read_embeddings(w,[r.Entry(tr.ids)],meter)
        if bloom:
            cache=r.base.rms(cache-cache.mean(-1,keepdims=True),1e-5)*w('word_embeddings_layernorm.weight')+w('word_embeddings_layernorm.bias')
        take=np.searchsorted(ids,tr.ids)
        assert np.array_equal(ids[take],tr.ids)
        x=initial=cache[take]
        out={'0':projection(x,p,q)}
        for i in range(12):
            meter.check()
            def get(t):
                meter.check()
                return w(('h.' if bloom else 'layers.')+str(i)+'.'+t)
            x=r.base.bloom_block(tr,x,get) if bloom else r.base.decoder_block(tr,x,get,family,family and i%4!=3,eps)
            assert x.shape==initial.shape and x.dtype==np.float32 and np.isfinite(x).all()
            meter.check()
            print(k,i+1,round(meter.peak_mib,1),round(meter.min_free_mib,1),flush=True)
        out['12']=projection(x,p,q)
    r.save_npz_exclusive(file(k,'states.npz'),dict(h0=initial,h12=x,ids=tr.ids,parent=tr.parent))
    meter.check()
    # Unshared cost: longest per row plus each cut that was not its prefix.
    base=sum(map(len,p['210']))+sum(map(len,q))
    extra=sum(len(path) for key in p for i,path in enumerate(p[key]) if path!=p['210'][i][:len(path)])
    write(file(k,'json'),dict(when=j.utc(),seal=sha(S),queries=c['queries'],unshared=base+extra,
        nodes=len(tr.ids),bytes=w.count,seconds=time.monotonic()-meter.start,peak=meter.peak_mib,free=meter.min_free_mib,
        layers=out,key=k,total_blocks=total,read_blocks=12,weight_sha256=digest,state_sha256=sha(file(k,'states.npz')),
        query_tokens=sum(map(len,q)),base_unshared=base,extra_unshared=extra,
        all_paths_tokens=sum(len(row) for group in p.values() for row in group)+sum(map(len,q)),
        threads=[a['num_threads'] for a in threads],numpy=np.__version__,tokenizers=r.tokenizers.__version__))
    meter.check()
def verify(k):
    c,z,tr,p,q=validate(k)
    record=read(file(k,'guard.json'))
    assert record['status']=='ok' and record['seal']==sha(S)
    for name,digest in record['files'].items():assert sha(B/name)==digest
    obj=read(file(k,'json'))
    assert obj['seal']==sha(S) and obj['key']==k and obj['queries']==c['queries']
    assert obj['nodes']==len(tr.ids) and obj['weight_sha256']==r.base.HASH[k]
    assert obj['read_blocks']==12 and set(obj['layers'])=={'0','12'}
    assert sha(file(k,'states.npz'))==obj['state_sha256']
    assert record['start_free']>=2350 and min(obj['free'],record['min_free'])>=1750
    assert max(obj['peak'],record['peak'])<=800 and record['seconds']<=240
    errors=[]
    with np.load(file(k,'states.npz'),allow_pickle=False) as a:
        assert np.array_equal(tr.ids,a['ids']) and np.array_equal(tr.parent,a['parent'])
        for layer,results in obj['layers'].items():
            assert list(map(int,results))==list(cuts)
            x=a['h'+layer]
            assert np.isfinite(x).all() and x.shape==(len(tr.ids),960 if k=='smol' else 1024)
            if layer=='0':
                # Independent row lookup from original weights without forwarding any block.
                weight,=folder(k).glob('*.safetensors')
                with weight.open('rb') as f:
                    w=r.base.Weights(f,k)
                    vocab={int(v):w(w.embed,int(v),1)[0] for v in set(tr.ids)}
                    ref=np.stack([vocab[int(v)] for v in tr.ids])
                    if k=='bloom':
                        ref=(ref-ref.mean(-1,keepdims=True))/np.sqrt(ref.var(-1,keepdims=True)+1e-5)
                        ref=ref*w('word_embeddings_layernorm.weight')+w('word_embeddings_layernorm.bias')
                    assert np.max(abs(x-ref))<1e-5
            y=[np.sum(x[row],axis=0,dtype='f8') for row in q]
            prior={}
            for n,values in results.items():
                a1=np.asarray(values)
                assert a1.shape==(16,8) and np.isfinite(a1).all()
                for i,row in enumerate(p[n]):
                    left=np.sum(x[row[-24:]],axis=0,dtype='f8')
                    ref=[float(left@v/np.sqrt((left@left)*(v@v))) for v in y]
                    errors.append(float(max(abs(a1[i]-ref))))
                    group=tuple(row) if layer!='0' else tuple(sorted(tr.ids[row[-24:]]))
                    assert np.max(abs(a1[i]-prior.setdefault(group,a1[i])))<1e-10
                if layer=='0':
                    for start in [0,4]:
                        if z['query_groups'][start//4]['same_bag']:
                            assert abs(a1[:,start:start+4]-a1[:,start:start+1]).max()<1e-10
    assert max(errors)<1e-10
    print('verified',k,len(errors)*8,'max_diff',max(errors),'nodes',len(tr.ids),'peak',obj['peak'],'free',obj['free'])
if __name__=='__main__':
    if sys.argv[1:]==['seal']:seal()
    elif sys.argv[1:]==['check']:
        for k in keys:verify(k)
    elif len(sys.argv)==3 and sys.argv[1]=='worker' and sys.argv[2] in keys:
        k=sys.argv[2]
        assert read(file(k,'start.json'))['seal']==sha(S) and not file(k,'guard.json').exists()
        forward(k)
    else:raise SystemExit('seal | check | worker MODEL')
