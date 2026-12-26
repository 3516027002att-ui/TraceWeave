"""One unprompted passage. Stages are computed before next-token scoring. No graph or span inputs."""
import sys,os,time,json,hashlib,math
from pathlib import Path
assert __debug__ and __name__=='__main__'
P=Path.cwd()
sys.path.insert(0,str(P))
import runner as r
from threadpoolctl import threadpool_info
b,np=r.base,r.np
r.LOW_FREE_MIB,r.PEAK_LIMIT_MIB,r.PAUSE_SECONDS,r.MAX_SECONDS=1750,850,0,300
meter=r.ResourceMonitor()
assert meter._sample()>=2350*2**20
assert set(a['num_threads']for a in threadpool_info())=={1}
def read(f):return json.loads(Path(f).read_bytes())
def put(n,v):
    with open(n,'x',encoding='utf8',newline='\n')as f:json.dump(v,f,ensure_ascii=False,allow_nan=False)
def dist(w,h,ids):
    """One causal hidden row → all vocabulary logits. The next ID is used only after projection."""
    size=128
    n=len(h)
    result={k:[] for k in ('best','maxlogit','logz','logp','rank','true_logit')}
    for left in range(0,n,size):
        right=min(n,left+size)
        a=h[left:right]
        z=np.empty((len(a),w.vocab),dtype='f4')
        for col in range(0,w.vocab,4096):
            count=min(4096,w.vocab-col)
            z[:,col:col+count]=a@w(w.embed,col,count).T
            if col%32768==0:meter.check()
        assert np.isfinite(z).all()
        best=z.argmax(1)
        maximum=z[np.arange(len(z)),best].astype('f8')
        den=np.zeros(len(z),dtype='f8')
        for col in range(0,w.vocab,4096):
            values=z[:,col:col+4096]-maximum[:,None]
            np.exp(values,out=values)
            den+=values.sum(1)
        logz=maximum+np.log(den)
        result['best'].extend(best.tolist())
        result['logz'].extend(logz.tolist())
        result['maxlogit'].extend(maximum.tolist())
        for j,i in enumerate(range(left,min(right,n-1))):
            v=float(z[j,ids[i+1]])
            result['true_logit'].append(v)
            result['rank'].append(int(np.count_nonzero(z[j]>v))+1)
            result['logp'].append(float(v-logz[j]))
        del z
        print('projected',right,w.vocab,round(meter.peak_mib),flush=True)
        meter.check()
    return result
def observe(key,folder):
    folder=Path(folder)
    raw=Path('input.txt').read_bytes().decode('utf8')
    tk=r.tokenizers.Tokenizer.from_file(str(folder/'tokenizer.json'))
    tk.no_padding();tk.no_truncation()
    enc=tk.encode(raw,add_special_tokens=False)
    ids=np.array(enc.ids,dtype='i8')
    assert 0<len(ids)<=1600 and len(ids)==len(enc.offsets)
    del tk
    entry=r.Entry(ids)
    tree=r.build_batch_tree([(entry,0)])
    assert np.array_equal(tree.ids,ids)
    path,=folder.glob('*.safetensors')
    assert r.sha256_file(path)==b.HASH[key]
    cache=Path('start.npz')
    saved={}
    with path.open('rb')as f:
        w=b.Weights(f,key)
        family,bloom,end,eps=r.validate_config(read(folder/'config.json'),key,w)
        assert not any('lm_head.weight'in k for k in w.meta)
        tokens,e=r.read_embeddings(w,[entry],meter)
        if bloom:e=b.rms(e-e.mean(-1,keepdims=True),1e-5)*w('word_embeddings_layernorm.weight')+w('word_embeddings_layernorm.bias')
        ind=np.searchsorted(tokens,ids)
        assert np.array_equal(tokens[ind],ids)
        x=saved['h0']=e[ind]
        if cache.exists():
            with np.load(cache,allow_pickle=False)as c:
                assert set(c.files)=={'h0','h12','q12','k12','ids','pos','parent'}
                for name in ['ids','pos','parent']:assert np.array_equal(c[name],getattr(tree,name))
                assert np.array_equal(saved['h0'],c['h0'])
                for name in ('h12','q12','k12'):saved[name]=c[name]
                x=saved['h12']
            first=12
        else:first=0
        def attach(t,q,k,v,bloom=False):
            assert t is tree and bloom==(key=='bloom')
            if level in (12,end):
                tag='12' if level==12 else 'end'
                for letter,val in [('q',q),('k',k)]:
                    assert letter+tag not in saved
                    saved[letter+tag]=val.copy()
            return old(t,q,k,v,bloom)
        old=b.attention
        b.attention=attach
        try:
            for j in range(first,end):
                level=j+1
                def get(name):
                    meter.check()
                    return w(('h.' if bloom else 'layers.')+str(j)+'.'+name)
                x=b.bloom_block(tree,x,get) if bloom else b.decoder_block(tree,x,get,family,family and j%4!=3,eps)
                assert x.shape==saved['h0'].shape and x.dtype==np.float32 and np.isfinite(x).all()
                if level==12:saved['h12']=x
                if level%4==0:print('layer',level,round(meter.peak_mib),flush=True)
        finally:b.attention=old
        saved['hend']=x
        last=b.rms(x-x.mean(-1,keepdims=True),1e-5)*w('ln_f.weight')+w('ln_f.bias') if bloom else b.rms(x,eps)*(int(family)+w('norm.weight'))
        saved['norm']=last
        assert len(saved)==8 and all(v.shape[0]==len(ids) and v.dtype==np.float32 and np.isfinite(v).all() for v in saved.values())
        r.save_npz_exclusive(Path('observations.npz'),saved)
        meter.check()
        passed=time.monotonic()-meter.start
        d=dist(w,last,ids)
        meter.check()
        put('output.json',dict(ids=enc.ids,offsets=enc.offsets,**d))
        put('meta.json',dict(input_sha=r.sha256_file('input.txt'),resume_sha=r.sha256_file(cache) if cache.exists()else None,
            weight=b.HASH[key],vocab=w.vocab,start=first,final=end,size=len(ids),forward_s=passed,
            elapsed=time.monotonic()-meter.start,peak=meter.peak_mib,min_free=meter.min_free_mib,
            bytes=w.count,threads=[v['num_threads']for v in threadpool_info()]))
observe(*sys.argv[1:])
