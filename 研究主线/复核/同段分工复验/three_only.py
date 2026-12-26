"""Development replay. No target ID stream, four-cell records or target weights in this stage."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]='1'
from hashlib import sha256
import json, struct, sys
from pathlib import Path
import psutil

def guard():
    if psutil.virtual_memory().available < 2760*2**20:
        raise SystemExit('low memory')

guard()
import numpy as np
HERE=Path(__file__).resolve().parent
META=HERE.parent/'同组子项/执行/bloom/009.json'
FORECAST=HERE/'三格预测.npz'
PLAN=HERE/'三格复核前.md'
PAIR=((3960,43065),(5019,43065),(5019,65470)) # 00,10,11
TOKENS={
 'tabs': [[82354,61502,188,2322,188,19,17,27,188,19,17,245796,188,181597,17,x,188,y,17,5597] for x,y in PAIR],
 'joined': [[82354,61502,1176,17,3397,17,245796,181597,17,x,y,17,5597] for x,y in PAIR],
}
ROWS=sorted({i for group in TOKENS.values() for row in group for i in row})
BIAS=np.exp2(-np.arange(1,17)*0.5)
SIGNS=np.array([1,-1,1])

def sha(path):
    return sha256(path.read_bytes()).hexdigest()

def save(path,data,make):
    if make:
        with path.open('xb') as f:
            np.savez(f,**data)
    with np.load(path,allow_pickle=False) as obj:
        assert set(obj.files)==set(data)
        for k,v in data.items():
            assert np.array_equal(obj[k],v), k

def project(rows,queries):
    """Independent F16 reader. Per-head, K/V for rows, Q for queries only."""
    meta=json.loads(META.read_bytes())
    root=Path('D:/model/OpenO1')/meta['revision']
    conf=root/'config.json'
    assert sha(conf)==meta['config']=='5a255f97efaea3c0dabef5e743d2dd969cf1f733a9c5fd6ef41a42c1aae822e9'
    cfg=json.loads(conf.read_bytes())
    assert (cfg['model_type'],cfg['n_embed'],cfg['num_attention_heads'])==('bloom',1024,16)
    eps=cfg['layer_norm_epsilon']
    partial=sha256()
    nread=0
    with (root/'model.safetensors').open('rb') as f:
        size=struct.unpack('<Q',f.read(8))[0]
        info=json.loads(f.read(size))
        def part(name,start=0,count=1024):
            nonlocal nread
            t=info[name]
            a,b=t['data_offsets']
            assert t['dtype']=='F16' and 0<=start and 2*(start+count)<=b-a
            f.seek(8+size+a+2*start)
            buf=f.read(2*count)
            assert len(buf)==2*count
            partial.update(buf)
            nread+=len(buf)
            return np.frombuffer(buf,dtype='<f2').astype('f8')
        assert sorted(set(rows))==list(rows) and set(queries)<=set(rows)
        h=np.stack([part('word_embeddings.weight',i*1024) for i in rows])
        for key in ('word_embeddings_layernorm','h.0.input_layernorm'):
            h=(h-h.mean(1,keepdims=True))/np.sqrt(h.var(1,keepdims=True)+eps)
            h=h*part(key+'.weight')+part(key+'.bias')
        out=[]
        name='h.0.self_attention.query_key_value.'
        assert info[name+'weight']['shape']==[3072,1024] and info[name+'bias']['shape']==[3072]
        for j in range(3):
            x=h if j else h[[rows.index(t) for t in queries]]
            heads=[]
            for i in range(16):
                guard()
                offset=(3*i+j)*64
                w=part(name+'weight',offset*1024,64*1024).reshape(64,1024)
                b=part(name+'bias',offset,64)
                heads.append(np.einsum('ik,jk->ij',x,w)+b)
            out.append(dict(zip(rows if j else queries,np.stack(heads,1),strict=True)))
    return (*out,dict(tensor_bytes=nread,header_bytes=8+size,slices=partial.hexdigest(),config=sha(conf)))

def totals(values):
    return values[0]-values[1]+values[2]

def forecast():
    Q,K,V,meta=project(ROWS,[17,5597])
    results=dict(**meta,rows=ROWS,plan=sha(PLAN),code=sha(Path(__file__)))
    for label,seqs in TOKENS.items():
        for name,cut in [('dot',-2),('end',-1)]:
            ix=label+'_'+name+'_'
            query=seqs[0][cut]
            assert {seq[cut] for seq in seqs}=={query}
            pos=len(seqs[0])+cut
            scores=[]
            vals=[]
            for seq in seqs:
                ids=seq[:pos+1]
                logits=np.einsum('hd,thd->th',Q[query],np.stack([K[t] for t in ids]))/8
                scores.append(logits+np.arange(-pos,1)[:,None]*BIAS)
                vals.append(np.stack([V[t] for t in ids]))
            scores=np.stack(scores)
            vals=np.stack(vals)
            assert np.array_equal(scores[:, -1],np.tile(scores[0,-1],(3,1)))
            # Method A uses only y and normalized attention on the final key in each row.
            weights=np.exp(scores-scores.max(axis=1,keepdims=True))
            weights/=weights.sum(axis=1,keepdims=True)
            anchor=weights[:,-1,:]
            assert (anchor>0).all()
            y=np.einsum('sth,sthd->shd',weights,vals)
            az=totals(1/anchor)
            an=totals(y/anchor[...,None])
            # Method B independently keeps unnormalized masses relative to a three-row shift.
            mass=np.exp(scores-scores.max(axis=(0,1)))
            z=totals(mass.sum(axis=1))
            n=totals((mass[...,None]*vals).sum(axis=1))
            assert min(az)>0 and min(z)>0, (ix,az,z)
            a=an/az[:,None]
            b=n/z[:,None]
            gap=float(np.linalg.norm(a-b))
            assert gap<1e-9
            for k,v in dict(direct=totals(y),ratio=b,anchor=a,az=az,an=an,weights=anchor,
                            common_z=z,pos=pos).items():
                results[ix+k]=v
            print(ix,'min Z',min(z),'p self',anchor.min(),anchor.max(),'A-B',gap)
    return results

if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in (['make'],['check']): raise SystemExit('make | check')
    data=forecast()
    save(FORECAST,data,sys.argv[1]=='make')
    print('OK',sha(FORECAST),len(ROWS),'rows',data['tensor_bytes'],'tensor B',
          psutil.Process().memory_info().peak_wset//2**20,'MiB')
