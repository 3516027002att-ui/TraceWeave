"""Separate scorer. No labels, target types or gold are loaded by this reader."""
from pathlib import Path
import sys,os,importlib.util,hashlib,math,time
assert __debug__
B=Path(__file__).resolve().parent
P=B.parent
prior=P/'指代四模型/engine.py'
assert hashlib.sha256(prior.read_bytes()).hexdigest()=='7962095b325934cc3d51dea739a9e21b03ff310d6aa54962d7cd28ac0eaf0f30'
spec=importlib.util.spec_from_file_location('frozen_engine',prior)
e=importlib.util.module_from_spec(spec)
spec.loader.exec_module(e)
e.B=B
r,m,np,sha,read,write=e.r,e.m,e.np,e.sha,e.read,e.write
K=e.KEYS
S=B/'seal.json'
C=B/'passages.json'
out=e.out
def inventory():
    files=[B/n for n in ('engine.py','guard.py','build.py','design.md','passages.json','methods.py','cross.txt','cross_job.py')]
    base=read(P/'符号分工/seal.json')
    assert sha(P/'符号分工/seal.json')=='4dbdb060b8b42251f4b93fb5d9072ad8a7e024045a0ad36331331603ab55b49c'
    for name,h in base['pins']['files'].items():
        if '/符号分工/' not in name:assert sha(P.parent/name)==h
    for k,meta in base['pins']['models'].items():
        folder=m.folder(k)
        assert sha(folder/'tokenizer.json')==meta['tokenizer'] and sha(folder/'config.json')==meta['config']
    return dict(files={p.relative_to(P.parent).as_posix():sha(p)for p in files},inputs=sha(P/'符号分工/seal.json'),reader=sha(prior),guard=sha(prior.with_name('guard.py')),models=base['pins']['models'])
def native(k):
    data=read(C)
    encode=m.tokenizer(k)
    toks=[encode(row['text'])for row in data]
    ids=[t.ids for t in toks]
    tree,paths=e.trie(ids)
    offsets=[[list(v)for v in t.offsets]for t in toks]
    slots=[]
    assert len(data)==56
    for row,ot,path in zip(data,offsets,paths,strict=True):
        cuts=row['spans']
        assert [row['text'][i:j]for i,j in cuts]==row['text'].splitlines()
        rr=[[u for u,(a,b)in zip(path,ot,strict=True)if a<j and b>i]for i,j in cuts]
        assert len(rr)==7 and all(rr) and all(max(a)<min(b)for a,b in zip(rr,rr[1:]))
        assert all(all(t in path for t in q)for q in rr)
        slots.append(rr)
    return tree,dict(ids=ids,offsets=offsets,paths=paths,slots=slots,nodes=len(tree.ids),unshared=sum(map(len,ids)))
def preflight(save):
    h={}
    for k in K:
        tree,z=native(k)
        h[k]=e.digest(z)
        print(k,z['nodes'],z['unshared'],max(map(len,z['paths'])),min(len(a) for row in z['slots']for a in row))
    if save:
        assert not any(out(k,'start.json').exists()for k in K)
        write(S,dict(utc=e.j.utc(),pins=inventory(),native=h,python=sys.version,numpy=np.__version__,tokenizers=r.tokenizers.__version__))
        print(sha(S))
def prepare(k):
    rec=read(S)
    assert rec['pins']==inventory()
    tree,z=native(k)
    assert rec['native'][k]==e.digest(z)
    return tree,z
def work(k):
    meter=r.ResourceMonitor()
    assert meter._sample()>=2350*2**20
    assert read(out(k,'start.json'))['seal']==sha(S)
    assert not out(k,'guard.json').exists()
    tree,z=prepare(k)
    write(out(k,'input.json'),z)
    th=[v['num_threads']for v in e.threadpool_info()]
    assert th and set(th)=={1} and all(os.environ[k]==v for k,v in e.cpu_env.items())
    folder=m.folder(k)
    weight,=folder.glob('*.safetensors')
    meter.check()
    wh=sha(weight)
    assert wh==r.base.HASH[k]
    meter.check()
    states=dict(ids=tree.ids,pos=tree.pos,parent=tree.parent)
    with weight.open('rb')as f:
        w=r.base.Weights(f,k)
        family,bloom,nblocks,eps=r.validate_config(read(folder/'config.json'),k,w)
        tokens,emb=r.read_embeddings(w,[r.Entry(tree.ids)],meter)
        if bloom:
            emb=r.base.rms(emb-emb.mean(-1,keepdims=True),1e-5)*w('word_embeddings_layernorm.weight')+w('word_embeddings_layernorm.bias')
        take=np.searchsorted(tokens,tree.ids)
        assert np.array_equal(tokens[take],tree.ids)
        x=states['h0']=emb[take]
        original=r.base.attention
        def trace(t,q,key,v,bloom=False):
            assert t is tree and bloom==(k=='bloom')
            if level%4==0:
                for letter,a in [('q',q),('k',key)]:
                    name=letter+str(level)
                    assert name not in states and a.dtype==np.float32 and np.isfinite(a).all()
                    states[name]=a.copy()
            return original(t,q,key,v,bloom)
        r.base.attention=trace
        try:
            for block in range(12):
                level=block+1
                meter.check()
                def get(t):
                    meter.check()
                    return w(('h.'if bloom else 'layers.')+str(block)+'.'+t)
                if bloom:x=r.base.bloom_block(tree,x,get)
                else:x=r.base.decoder_block(tree,x,get,family,family and block%4!=3,eps)
                assert x.shape==states['h0'].shape and x.dtype==np.float32 and np.isfinite(x).all()
                if level%4==0:states['h'+str(level)]=x
                meter.check()
                print(k,level,meter.peak_mib,meter.min_free_mib,flush=True)
        finally:r.base.attention=original
    assert len(states)==13
    r.save_npz_exclusive(out(k,'states.npz'),states)
    meter.check()
    write(out(k,'json'),dict(utc=e.j.utc(),seal=sha(S),key=k,weight=wh,bytes=w.count,blocks=12,total=nblocks,
        threads=th,environment=e.cpu_env,nodes=z['nodes'],unshared=z['unshared'],states=sha(out(k,'states.npz')),
        seconds=time.monotonic()-meter.start,peak=meter.peak_mib,free=meter.min_free_mib))
    meter.check()
def verify(k):
    tree,z=prepare(k)
    g=read(out(k,'guard.json'))
    d=read(out(k,'json'))
    assert g['status']=='ok' and g['exit']==0 and d['seal']==g['seal']==sha(S)
    assert g['start_free']>=2350 and min(g['min_free'],d['free'])>=1750
    assert max(g['peak'],d['peak'])<=850 and max(g['seconds'],d['seconds'])<=300
    for name,h in g['files'].items():assert sha(B/name)==h
    assert d['key']==k and d['weight']==r.base.HASH[k] and d['blocks']==12 and d['environment']==e.cpu_env
    assert set(d['threads'])=={1} and read(out(k,'input.json'))==z and d['states']==sha(out(k,'states.npz'))
    assert d['unshared']==z['unshared'] and d['nodes']==len(tree.ids)<=1600
    with np.load(out(k,'states.npz'),allow_pickle=False)as f:
        assert len(f.files)==13
        for name in ('ids','pos','parent'):assert np.array_equal(getattr(tree,name),f[name])
        for name in f.files:
            a=f[name]
            assert a.shape[0]==d['nodes'] and np.isfinite(a).all()
            if name.startswith('h'):assert a.shape[1:]==(960 if k=='smol' else 1024,)
            if name.startswith('q'):assert a.shape[1:]==((15,64)if k=='smol'else (16,64)if k=='bloom'else (8,256))
        print('checked',k,d['nodes'],g['peak'],g['min_free'],g['seconds'])
if __name__=='__main__':
    args=sys.argv[1:]
    if args==['dry']:e.selftest();preflight(False)
    elif args==['seal']:preflight(True)
    elif args==['check']:
        for k in K:verify(k)
    elif len(args)==2 and args[0]=='worker'and args[1]in K:work(args[1])
    else:raise ValueError(args)
