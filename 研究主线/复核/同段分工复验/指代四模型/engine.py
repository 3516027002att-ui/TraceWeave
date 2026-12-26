"""CPU only. selftest and dry are read-only. seal, then guard.py, then check."""
from pathlib import Path
from collections import Counter
from hashlib import sha256
import json, os, sys, time

if not __debug__:
    raise SystemExit('保留断言')
sys.dont_write_bytecode=True
cpu_env=dict(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',CUDA_VISIBLE_DEVICES='',
             TOKENIZERS_PARALLELISM='false',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
             OMP_NUM_THREADS='1',RAYON_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',
             VECLIB_MAXIMUM_THREADS='1',BLIS_NUM_THREADS='1')
os.environ.update(cpu_env)
if __name__=='__main__':assert 'numpy' not in sys.modules
B=Path(__file__).resolve().parent
D=B.parent
sys.path[:0]=[str(D/'邻句三模型'), str(D)]
import measure as m
from threadpoolctl import threadpool_info

j,r,np=m.j,m.r,m.np
sha,read,write=m.sha,m.read,m.write
assert m.B==D/'邻句三模型' and j.D==D
assert Path(r.__file__).parent==Path(r.base.__file__).parent==D/'原位续接'
r.LOW_FREE_MIB,r.PEAK_LIMIT_MIB,r.PAUSE_SECONDS,r.MAX_SECONDS=1750,850,0,300
KEYS=('qwen','dec','bloom','smol')
LIMIT=1600
C=B/'cases.json'
S=B/'seal.json'

def out(k,ext):
    assert k in KEYS
    return B/(k+'.'+ext)

def inventory():
    # Bind the source, inputs and local inference code without running build.py.
    deps=['measure','joint_read','contrast_roles','runner','four_readers','dual_verify',
          'dual_job','cue_job','return_code','dispatch_fifty','dispatch']
    files=[B/n for n in ('engine.py','guard.py','build.py','design.md','cases.json')]
    files+=[D/'后三类补取/w19.xml',*(Path(sys.modules[n].__file__).resolve() for n in deps)]
    pinned={p.relative_to(D.parent).as_posix():sha(p) for p in files}
    models={}
    for k in KEYS:
        folder=m.folder(k)
        assert sha(folder/'tokenizer.json')==m.dj.hashes[k]
        weight,=folder.glob('*.safetensors')
        models[k]=dict(snapshot=r.base.FOLDERS[k],config=sha(folder/'config.json'),
                       tokenizer=m.dj.hashes[k],weight=weight.name,expected_sha256=r.base.HASH[k])
    return dict(files=pinned,models=models)

def inputs():
    d=read(C)
    for name in ('texts','queries'):
        a=d[name]
        assert isinstance(a,list) and a and all(isinstance(s,str) and s.strip() for s in a)
    return d

def trie(rows):
    """One edge per (parent, token). A path contains exactly all visible nodes."""
    paths=[]
    edges={}
    ids,parents,pos=[],[],[]
    for row in rows:
        u=-1
        path=[]
        for i,token in enumerate(row):
            e=(u,token)
            if e not in edges:
                if len(edges)>=LIMIT:
                    raise ValueError('共享节点超过 1600，停止')
                edges[e]=len(edges)
                ids.append(token)
                parents.append(u)
                pos.append(i)
            u=edges[e]
            path.append(u)
        assert path
        paths.append(path)
    a,p,h=[np.array(x,dtype=np.int64) for x in (ids,parents,pos)]
    n=len(ids)
    mask=np.ones((n,n),dtype=bool)
    for v,parent in enumerate(parents):
        assert -1<=parent<v
        if parent>=0:
            mask[v]=mask[parent]
        mask[v,v]=False
    for path,row in zip(paths,rows,strict=True):
        assert a[path].tolist()==row and p[path].tolist()==[-1]+path[:-1]
        assert h[path].tolist()==list(range(len(row)))
        for i,v in enumerate(path):
            assert np.flatnonzero(~mask[v]).tolist()==path[:i+1]
    return r.BatchTree(a,h,p,Counter(p),mask,[]),paths

def native(k,d):
    assert k in KEYS
    encode=m.tokenizer(k)
    enc=[encode(s) for s in d['texts']+d['queries']]
    ids=[x.ids for x in enc]
    tree,paths=trie(ids)
    split=len(d['texts'])
    offsets=[[list(t) for t in x.offsets] for x in enc]
    record=dict(key=k,order='texts then queries',n_texts=split,n_queries=len(d['queries']),
                lengths=list(map(len,ids)),ids=ids,offsets=offsets,paths=paths,
                nodes=len(tree.ids),unshared=sum(map(len,ids)),window=24,
                rows=paths[:split],columns=paths[split:])
    return tree,record

def digest(z):
    s=json.dumps(z,ensure_ascii=False,separators=(',',':'),sort_keys=True)
    return sha256(s.encode('utf8')).hexdigest()

def project(x,record):
    t=np.stack([x[p[-24:]].astype('f8').mean(0) for p in record['rows']])
    q=np.stack([x[p].astype('f8').mean(0) for p in record['columns']])
    result=j.norm(t)@j.norm(q).T
    assert result.shape==(len(t),len(q)) and np.isfinite(result).all()
    return result.tolist()

def preflight(seal=False):
    if seal:assert not S.exists()
    d=inputs()
    hashes={}
    for k in KEYS:
        assert sha(m.folder(k)/'tokenizer.json')==m.dj.hashes[k]
        t,z=native(k,d)
        hashes[k]=digest(z)
        print(k,z['n_texts'],z['n_queries'],len(t.ids),z['unshared'],z['lengths'])
        del t,z
    if seal:
        assert all(not out(k,s).exists() for k in KEYS for s in ('start.json','json','input.json','guard.json','states.npz'))
        pins=inventory()
        assert d==inputs()
        write(S,dict(when=j.utc(),pins=pins,native=hashes,environment=dict(
            python=sys.version,numpy=np.__version__,tokenizers=r.tokenizers.__version__)))
        print('seal',sha(S))

def prepare(k):
    s=read(S)
    assert s['pins']==inventory()
    tree,record=native(k,inputs())
    assert s['native'][k]==digest(record)
    return tree,record

def work(k):
    meter=r.ResourceMonitor()
    assert meter._sample()>=2350*2**20
    assert read(out(k,'start.json'))['seal']==sha(S)
    assert not out(k,'guard.json').exists()
    tree,rec=prepare(k)
    write(out(k,'input.json'),rec)
    threads=[t['num_threads'] for t in threadpool_info()]
    assert threads and all(n==1 for n in threads)
    assert all(os.environ[k]==v for k,v in cpu_env.items())
    folder=m.folder(k)
    weight,=folder.glob('*.safetensors')
    meter.check()
    wh=sha(weight)
    assert wh==r.base.HASH[k]
    meter.check()
    with weight.open('rb') as f:
        w=r.base.Weights(f,k)
        family,bloom,nblocks,eps=r.validate_config(read(folder/'config.json'),k,w)
        tokens,emb=r.read_embeddings(w,[r.Entry(tree.ids)],meter)
        if bloom:
            emb=r.base.rms(emb-emb.mean(-1,keepdims=True),1e-5)*w('word_embeddings_layernorm.weight')+w('word_embeddings_layernorm.bias')
        take=np.searchsorted(tokens,tree.ids)
        assert np.array_equal(tokens[take],tree.ids)
        x=x0=emb[take]
        layers={'0':project(x,rec)}
        for block in range(12):
            meter.check()
            def get(t):
                meter.check()
                return w(('h.' if bloom else 'layers.')+str(block)+'.'+t)
            if bloom:
                x=r.base.bloom_block(tree,x,get)
            else:
                x=r.base.decoder_block(tree,x,get,family,family and block%4!=3,eps)
            assert x.shape==x0.shape and x.dtype==np.float32 and np.isfinite(x).all()
            meter.check()
            print(k,block+1,meter.peak_mib,meter.min_free_mib,flush=True)
        layers['12']=project(x,rec)
    r.save_npz_exclusive(out(k,'states.npz'),dict(ids=tree.ids,pos=tree.pos,parent=tree.parent,h0=x0,h12=x))
    meter.check()
    write(out(k,'json'),dict(when=j.utc(),seal=sha(S),key=k,layers=layers,
        input_sha256=sha(out(k,'input.json')),state_sha256=sha(out(k,'states.npz')),
        n_texts=rec['n_texts'],n_queries=rec['n_queries'],nodes=rec['nodes'],unshared=rec['unshared'],
        weight_sha256=wh,bytes=w.count,read_blocks=12,total_blocks=nblocks,threads=threads,environment=cpu_env,
        seconds=time.monotonic()-meter.start,peak=meter.peak_mib,free=meter.min_free_mib))
    meter.check()

def verify(k):
    t,z=prepare(k)
    g=read(out(k,'guard.json'))
    d=read(out(k,'json'))
    assert g['status']=='ok' and g['exit']==0 and g['seal']==sha(S)==d['seal']
    assert g['start_free']>=2350 and min(g['min_free'],d['free'])>=1750
    assert max(g['peak'],d['peak'])<=850 and max(g['seconds'],d['seconds'])<=300
    for name,h in g['files'].items():assert sha(B/name)==h
    assert d['key']==k and d['weight_sha256']==r.base.HASH[k] and d['read_blocks']==12
    assert d['environment']==cpu_env and d['threads'] and set(d['threads'])=={1}
    assert sha(out(k,'input.json'))==d['input_sha256'] and read(out(k,'input.json'))==z
    assert sha(out(k,'states.npz'))==d['state_sha256']
    assert set(d['layers'])=={'0','12'} and d['nodes']==len(t.ids)<=LIMIT
    with np.load(out(k,'states.npz'),allow_pickle=False) as a:
        for key in ('ids','parent','pos'):assert np.array_equal(getattr(t,key),a[key])
        for layer in ('0','12'):
            x=a['h'+layer]
            assert x.dtype==np.float32 and x.shape==(len(t.ids),960 if k=='smol' else 1024)
            assert np.isfinite(x).all()
            refs=np.asarray(d['layers'][layer])
            assert refs.shape==(z['n_texts'],z['n_queries']) and np.isfinite(refs).all()
            qs=[np.sum(x[p],axis=0,dtype='f8') for p in z['columns']]
            errors=[]
            for i,p in enumerate(z['rows']):
                u=np.sum(x[p[-24:]],axis=0,dtype='f8')
                sim=[float(u@v/np.sqrt((u@u)*(v@v))) for v in qs]
                errors.append(float(np.max(abs(refs[i]-sim))))
            assert max(errors)<1e-10
            print('PASS',k,layer,refs.size,'max diff',max(errors))

def selftest():
    rows=[[5,2],[5,3],[5,2,3],[5,2],[6],[5,3],list(range(7,38))]
    tree,paths=trie(rows)
    assert paths[0]==paths[3]==paths[2][:2] and paths[0][0]==paths[1][0]
    assert len(tree.ids)==36 and tree.forbidden[paths[0][-1],paths[1][-1]]
    x=np.column_stack((tree.ids,np.ones(len(tree.ids)))).astype('f4')
    rec=dict(rows=[paths[0],paths[-1]],columns=[paths[1],paths[4],paths[-1]])
    actual=np.asarray(project(x,rec))
    u=np.array([[3.5,1.],[25.5,1.]])
    v=np.array([[4.,1.],[6.,1.],[22.,1.]])
    assert np.max(abs(actual-j.norm(u)@j.norm(v).T))<1e-12
    print('PASS non-model tests: branch, duplicate, strict prefix, short window, long window, rectangular projection')
if __name__=='__main__':
    args=sys.argv[1:]
    if args==['selftest']:selftest()
    elif args==['dry']:preflight()
    elif args==['seal']:preflight(True)
    elif args==['check']:
        for k in KEYS:verify(k)
    elif len(args)==2 and args[0]=='worker' and args[1] in KEYS:work(args[1])
    else:raise SystemExit('selftest | dry | seal | check')
