"""Offline word anchors for all decimals. Purely local, no XML or labels."""
from pathlib import Path
import sys,json,hashlib
def offline(event,args):
    if event.startswith('socket.'):raise RuntimeError('offline')
sys.addaudithook(offline)
sys.path.insert(0,str(Path(__file__).resolve().parent))
import surface as sf
import numpy as np
from tokenizers import Tokenizer
def bound(offsets,ab):
    a,b=ab
    hits=[j for j,(l,r)in enumerate(offsets) if l<b and r>a and r>l]
    assert hits and min(offsets[i][0]for i in hits)<=a and max(offsets[i][1]for i in hits)>=b,ab
    return hits[0],hits[-1]+1
def unit(z,lo=.1):
    q=z-z.mean(-1,keepdims=True)
    return np.clip(q/np.maximum(lo,q.std(-1,keepdims=True)),-3,3)
def geometry(o,spans,model,n,stage):
    q,k,h=[o[a+stage]for a in ('q','k','h')]
    t,H,d=q.shape
    hk=k.shape[1]
    assert H%hk==0 and t==len(k)==len(h)
    # Costs scale with requested queries, not number of word-number pairs times n.
    end=np.array([r-1 for l,r in spans],int)
    queries=np.unique(end)
    qix=np.searchsorted(queries,end)
    idx=np.arange(t)
    att=np.zeros((len(queries),t),float)
    for head in range(H):
        z=q[queries,head].astype('f8')@k[:,head//(H//hk)].astype('f8').T
        z*=d**-.5
        if model=='bloom':
            assert H==16
            z+=idx*2**(-(head+1)/2)
        z[idx[None,:]>queries[:,None]]=-np.inf
        z-=z.max(1,keepdims=True)
        np.exp(z,out=z);z/=z.sum(1,keepdims=True)
        att+=z/H
    assert np.isfinite(att).all()and np.allclose(att.sum(1),1)
    del z
    reach=np.array([att[:,l:r].mean(1)for l,r in spans]).T
    same=end[:n,None]==end[None,n:]
    w=np.where(end[:n,None]>end[None,n:],reach[qix[:n],n:],reach[qix[n:],:n].T)
    # Equal final token cannot resolve direction.
    w[same]=0
    freq=np.log(np.clip(w,1e-12,1.))
    c=h[end].astype('f8')-h.mean(axis=0,dtype=np.float64)
    c=c/np.maximum(np.linalg.norm(c,axis=1,keepdims=True),1e-9)
    cos=c[:n]@c[n:].T
    return unit(freq+.60*np.log1p(abs(end[:n,None]-end[None,n:])),.35)+.40*unit(cos,.05)
def ranks(A):
    # 0=highest. Equal scores share rank. A column is a pure word position.
    x=np.round(A,9)
    return [np.unique(-r,return_inverse=True)[1].tolist() for r in x]
def process(src,tk,model):
    raw=(src/'input.txt').read_bytes()
    s=raw.decode()
    digest=hashlib.sha256(raw).hexdigest()
    assert digest==src.name
    text=json.loads((src/'output.json').read_bytes())
    stream=tk.encode(s,add_special_tokens=False)
    assert stream.ids==text['ids'] and list(map(list,stream.offsets))==text['offsets']
    words,nums,features=sf.scan(s)
    sp=[bound(stream.offsets,ab)for ab in nums+[r[:2] for r in words]]
    n=len(nums)
    res=dict(sha=digest,model=model,n=len(stream.ids),words=words,spans=sp,locations=nums,ranks=[])
    if not words or not nums:return res
    with np.load(src/'observations.npz',allow_pickle=False)as arr:
        mid=geometry(arr,sp,model,n,'12')
        end=geometry(arr,sp,model,n,'end')
    prior=np.array([-np.mean(text['logp'][a-1:b-1]) if a>0 else 0 for a,b in sp[n:]],float)
    prior=unit(prior,.2)
    for i,f in enumerate(features):
        f['native']=f['parallel']+.23*prior
        f['h12']=f['native']+.8*mid[i]
        f['hend']=f['native']+.8*end[i]
        f['hidden']=f['native']+.4*(mid[i]+end[i])
        f['geo']=np.tile(mid[i]+end[i],(3,1))
        assert all(np.isfinite(z).all()and z.shape==(3,len(words))for z in f.values())
        res['ranks'].append({name:ranks(z)for name,z in f.items()})
    return res
if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2 and sys.argv[1]in ('qwen','dec','bloom','smol')
    tk=Tokenizer.from_file('tokenizer.json');tk.no_padding();tk.no_truncation()
    for src in sorted(Path('data').iterdir()):
        data=process(src,tk,sys.argv[1])
        with (Path('out')/(src.name+'.json')).open('x',encoding='utf8')as o:json.dump(data,o,allow_nan=False,separators=(',',':'))
        print(src.name[:12],len(data['words']),len(data['locations']),flush=True)
