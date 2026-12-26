"""Isolated CPU readout, on a content-addressed text/state stream only."""
from pathlib import Path
import sys,os,json,re,math,time,hashlib,collections
import numpy as np
import psutil
assert __debug__ and len(sys.argv)==3
def audit(event,args):
    if event.startswith('socket.'):raise RuntimeError('offline')
sys.addaudithook(audit)
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_bytes())
def put(p,obj):
    with p.open('x',encoding='utf8',newline='\n')as f:json.dump(obj,f,allow_nan=False,ensure_ascii=False)
pat=re.compile(r'(?<![\w.−+\-])(?:[+−-])?[0-9]+\.[0-9]{2,}(?!\w|[.][0-9])')
ref=re.compile(r'(?i)\b(?:Fig(?:ure)?|Table)[.]?[ \t\u00a0\u2009]+[0-9]+(?![0-9A-Za-z])')
def spans(x,offsets):
    L=[]
    for pattern in (pat,ref):
        for m in pattern.finditer(x):
            typ='num'if pattern is pat else 'table'if m[0][0].lower()=='t'else 'fig'
            l,r=m.span();ii=[i for i,(a,b)in enumerate(offsets)if a<r and b>l and a<b]
            assert ii and ii==list(range(ii[0],ii[-1]+1))
            value=m[0].replace('−','-')if typ=='num'else re.search(r'\d+',m[0])[0]
            L.append([l,r,typ,ii[0],ii[-1],value])
    return sorted(L)
def words(s):return re.findall(r'\w+',s.lower())
def cos(x,y):
    u=sum(a*a for a in x.values());v=sum(a*a for a in y.values())
    return sum(a*y[k]for k,a in x.items())/math.sqrt(u*v)if u*v else 0.
def text_baselines(s,L):
    C=collections.Counter
    before=[words(s[:a])[-12:]for a,*_ in L]
    R=np.zeros((len(L),len(L)),dtype='f8')
    for j,(a,b,t,u,v,w)in enumerate(L):
        target=C(before[j])
        for i,(l,r,k,_,z,h)in enumerate(L[:j]):
            if t!=k or z>=u:continue
            R[j,i]=cos(target,C(before[i]+words(s[r:a])[:12]))
    return R
def norm(x):
    den=np.linalg.norm(x,axis=1,keepdims=True)
    assert (den>0).all()
    return x/den
def attention(q,k,bloom,T,M,type_):
    n,h,d=q.shape;h2=k.shape[1]
    assert k.shape==(n,h2,d)and h%h2==0 and (not bloom or h==16)
    out=np.zeros((len(T),len(M)//2),dtype=type_)
    idx=np.arange(n)
    for z in range(h):
        kt=k[:,z//(h//h2)].astype(type_,copy=False).T
        bias=idx.astype(type_)*2**(-(z+1)/2) if bloom else 0
        for a in range(0,len(T),128):
            sl=slice(a,a+128);ts=T[sl]
            y=q[ts,z].astype(type_,copy=False)@kt
            y*=d**(-.5);y+=bias
            y[idx[None,:]>ts[:,None]]=-np.inf
            y-=y.max(1,keepdims=True)
            np.exp(y,out=y);y/=y.sum(1,keepdims=True)
            assert np.allclose(y.sum(1),1,atol=1e-6)
            out[sl]+=np.add.reduceat(y,M[:,0],axis=1)[:,::2]/h
    return out
def table(path,model):
    with path.open('rb')as fp:
        n=int.from_bytes(fp.read(8),'little')
        hdr=json.loads(fp.read(n))
    tag={'smol':'model.embed_tokens.weight','bloom':'word_embeddings.weight'}.get(model,'model.language_model.embed_tokens.weight')
    assert not any(name.endswith('lm_head.weight')for name in hdr)
    v=hdr[tag]
    assert v['dtype'] in ('F16','BF16')
    data=np.memmap(path,dtype='<u2',mode='r',offset=n+8+v['data_offsets'][0],shape=tuple(v['shape']))
    def rows(ids):
        x=data[ids]
        if v['dtype']=='BF16':return (x.astype('<u4')<<16).view('<f4').astype('f8')
        return x.view('<f2').astype('f8')
    return rows
def doc(src,out,rows,bloom):
    start=time.perf_counter();s=(src/'input.txt').read_bytes().decode('utf8')
    assert sha(src/'input.txt')==src.name
    o=read(src/'output.json');ids=np.array(o['ids']);n=len(ids)
    L=spans(s,o['offsets']);v=len(L)
    T=np.array(sorted({i for a,b,k,c,d,_ in L for i in range(max(0,c-1),d+1)}),dtype=int)
    assert len(T)>0 and len(L)>0
    # Alternating start, exclusive stop. Discard gap reductions even when candidates overlap.
    P=np.array([x[3] for x in L]);Q=np.array([x[4]+1 for x in L])
    M=np.empty((2*v,1),dtype=int);M[0::2,0]=P;M[1::2,0]=np.minimum(Q,n-1)
    assert (P<Q).all()
    sizes=Q-P
    # Trailing segment ending at n may use a sentinel; the pad prevents out-of-bounds reduction.
    fix=np.where(Q==n)[0]
    def reduce_scores(q,k,prec):
        if len(fix):
            # np.add.reduceat for last segment is replaced by explicit full-length sentinel.
            k=np.concatenate([k,np.zeros_like(k[:1])])
            q=np.concatenate([q,np.zeros_like(q[:1])])
            M[2*fix+1,0]=n
        return attention(q,k,bloom,T,M,prec)/sizes[None,:]
    scores={'word':text_baselines(s,L),'T':T}
    with np.load(src/'observations.npz',allow_pickle=False)as f:
        for tag in ('12','end'):
            h=f['h'+tag];q=f['q'+tag];k=f['k'+tag]
            mu=np.stack([h[a:b].mean(0,dtype='f8')for a,b in zip(P,Q)])
            scores['h'+tag]=norm(h[T].astype('f8'))@norm(mu).T
            scores['a'+tag]=reduce_scores(q,k,'f8')
            if tag=='12':scores['f32']=reduce_scores(q,k,'f4')
        H=f['norm'][T].astype('f8')
    actual=np.array([ids[t+1]if t+1<n else -1 for t in T])
    tops=np.array(o['best'])[T]
    targets=np.unique(np.r_[actual[actual>=0],tops])
    scores['vocab']=targets
    W=rows(targets)
    scores['z']=z=H@W.T
    top=z[np.arange(len(T)),np.searchsorted(targets,tops)]
    err1=float(abs(top-np.array(o['maxlogit'])[T]).max())
    valid=actual>=0
    err2=float(np.max(abs(z[np.flatnonzero(valid),np.searchsorted(targets,actual[valid])]-np.array(o['true_logit'])[T[valid]]),initial=0))
    assert max(err1,err2)<.003 and all(np.isfinite(v).all()for v in scores.values())
    out.mkdir()
    with (out/'read.npz').open('xb')as g:np.savez(g,**scores)
    put(out/'read.json',dict(spans=L,err_best=err1,err_true=err2,seconds=time.perf_counter()-start,sha=sha(out/'read.npz')))
    print(src.name[:12],n,v,len(T),round(time.perf_counter()-start,3),flush=True)
if __name__=='__main__':
    key=sys.argv[1];w=Path(sys.argv[2]);assert key in ('qwen','dec','bloom','smol')
    rows=table(w,key)
    for src in sorted(Path('data').iterdir()):
        assert psutil.virtual_memory().available>1970*2**20
        doc(src,Path('out')/src.name,rows,key=='bloom')
