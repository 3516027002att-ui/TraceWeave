"""Run only the missing forward blocks. Leave pooling, move, raw taps, and model code intact."""
from pathlib import Path
import sys,time,json,hashlib,os
import runner as r
import numpy as np
import emit

P=Path
def sha(p):return r.sha256_file(P(p))
def data(p):return json.loads(P(p).read_bytes())
def read(h,n,d):
    x=np.fromfile(h,dtype='<f4',count=n*d).reshape(n,d)
    assert np.isfinite(x).all()
    return x
def advance(w,run_batches,total_rows,save_layers,hidden,unique_ids,embed_cache,family,bloom,layers,eps,monitor,t0):
    prior=data('prior.json')
    moved=prior['kind']=='移位前向'
    assert family and not bloom and hidden==1024 and total_rows==793 and len(run_batches)==61
    assert (layers,save_layers)==((12,[0,1,6,12])if moved else (24,[0,1,12,24]))
    for name in ['runner.py','pool.py','emit.py','four_readers.py','pack.json']+(['tail.py','move.json'] if moved else []):
        assert sha(name)==prior['hashes'][name],name
    for dep in [0] if moved else [0,12]:
        assert sha('prior%d.bin'%dep)==prior['hashes']['qwen-h%d.bin'%dep]
    batches=[[len(g),sum(e.length for e,_ in g)]for g in run_batches]
    assert batches==prior['batches']
    assert [i for g in run_batches for e,i in g]==list(range(total_rows))
    offsets=[0]
    for _,n in batches:offsets.append(offsets[-1]+n)
    assert offsets[-1]==84972
    means={dep:np.empty((total_rows,hidden),dtype='f8')for dep in save_layers}
    lasts={dep:np.empty((total_rows,hidden),dtype='f4')for dep in save_layers}
    filled={dep:np.zeros(total_rows,dtype=bool)for dep in save_layers}
    receipt=[]
    def accept(tree,x,depth):
        if depth in means:r.record_state(tree,x,depth,means,lasts,filled)
    with P('prior0.bin').open('rb') as old:
        for i,g in enumerate(run_batches):
            monitor.check()
            tree=r.build_batch_tree(g)
            ix=np.searchsorted(unique_ids,tree.ids)
            assert np.array_equal(unique_ids[ix],tree.ids)
            x=embed_cache[ix]
            assert x.dtype==np.float32 and np.array_equal(x,read(old,len(tree.ids),hidden))
            accept(tree,x,0)
            del x,tree
        assert not old.read(1)
    checkpoints=P('layers')
    checkpoints.mkdir(exist_ok=True)
    cfg=dict(prior=sha('prior.json'),recovery=sha('recover.py'),weight=r.base.HASH['qwen'])
    small=[0,len(batches)//2,len(batches)-1]
    source=P('prior0.bin')
    for dep in range(1,layers+1):
        if not moved and dep==13:source=P('prior12.bin')
        ids=small if not moved and 2<=dep<=12 else list(range(len(batches)))
        sizes=[batches[i][1]for i in ids]
        expected=sum(sizes)*hidden*4
        path=checkpoints/('b%02d.bin'%dep)
        flag=path.with_suffix('.json')
        spec=dict(**cfg,depth=dep,source=sha(source),ids=ids,expected=expected)
        monitor.check()
        if flag.exists():
            obj=data(flag)
            assert spec==obj['spec'] and path.stat().st_size==expected and sha(path)==obj['output'],dep
            how='existing'
        else:
            # A layer with no receipt is never used. No original file is overwritten.
            for j in range(1000):
                tmp=path.with_suffix('.part%d'%j)
                if not tmp.exists():break
            start=time.monotonic()
            cache={}
            def get(k):
                if k not in cache:
                    monitor.check()
                    cache[k]=w('layers.%d.%s'%(dep-1,k))
                    monitor.check()
                return cache[k]
            with source.open('rb') as src,tmp.open('xb') as output:
                for i in ids:
                    monitor.check()
                    tree=r.build_batch_tree(run_batches[i])
                    n=len(tree.ids)
                    assert n==batches[i][1]
                    if dep==2 and not moved:src.seek(offsets[i]*hidden*4)
                    x=read(src,n,hidden)
                    y=r.base.decoder_block(tree,x,get,True,(dep-1)%4!=3,eps)
                    assert y.dtype==np.float32 and y.shape==x.shape and np.isfinite(y).all()
                    y.tofile(output)
                    monitor.check()
                    print(f'layer {dep}/{layers} batch {i+1}/61 free={monitor.free_mib:.1f}MiB peak={monitor.peak_mib:.1f}MiB',flush=True)
                    del x,y,tree
                assert not src.read(1)
            cache.clear()
            del get,cache
            assert tmp.stat().st_size==expected
            if path.exists():
                assert sha(path)==sha(tmp)
            else:tmp.rename(path)
            obj=dict(spec=spec,output=sha(path),elapsed=time.monotonic()-start)
            r.write_json_exclusive(flag,obj)
            how='computed'
        receipt.append(dict(method=how,**obj))
        if dep==12 and not moved:
            with path.open('rb')as test,P('prior12.bin').open('rb')as whole:
                for i,g in enumerate(run_batches):
                    monitor.check()
                    x=read(whole,batches[i][1],hidden)
                    if i in small:assert np.array_equal(read(test,len(x),hidden),x),i
                    accept(r.build_batch_tree(g),x,dep)
                    del x
                assert not test.read(1)and not whole.read(1)
        elif dep in save_layers:
            with path.open('rb')as h:
                for i,g in enumerate(run_batches):
                    monitor.check()
                    x=read(h,batches[i][1],hidden)
                    accept(r.build_batch_tree(g),x,dep)
                    del x
                assert not h.read(1)
        source=path
    assert all(z.all()for z in filled.values())
    r.write_json_exclusive(P('recovery.json'),dict(audit=small if not moved else [],stages=receipt))
    return means,lasts

if __name__=='__main__':
    assert __debug__ and not sys.argv[1:]
    sys.argv.append('qwen')
    r.run_forward=advance
    if data('prior.json')['kind']=='移位前向':
        import tail
        tail.main()
    else:emit.main()
