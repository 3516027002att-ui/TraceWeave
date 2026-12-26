"""Recompute all four local scoring runs from the published inputs, candidate spans and stored outputs."""
from check_forwards import *
from itertools import product
from functools import lru_cache
from statistics import mean
TOL=1e-8
def centered(x,axis):return x-x.mean(axis=axis,keepdims=True)
def norm(x):return (x*x).sum(axis=-1)
def top(x):
    r=np.argsort(-x,axis=-1,kind='stable')
    v=np.take_along_axis(x,r,axis=-1)
    return np.where(v[...,0]-v[...,1]>TOL,r[...,0],-1)
def compare(t,x,errs,key):
    v=np.asarray(t)
    assert x.shape==v.shape,(x.shape,v.shape)
    delta=abs(x-v)
    errs[key]=max(errs.get(key,0.),float(delta.max()))
    assert (delta<=1e-9+1e-10*abs(v)).all(),(key,delta.max())
def permutation(x):
    @lru_cache(None)
    def rec(left):
        if not left:return 0.,1,()
        i=9-len(left);best=-np.inf;count=0;seq=None
        for j in left:
            t,n,opt=rec(tuple(s for s in left if s!=j))
            val=x[i,j]+t
            if val>best+TOL:best=val;count=n;seq=(j,)+opt
            elif abs(val-best)<=TOL:count+=n
        return best,count,seq
    score,n,p=rec(tuple(range(9)))
    return dict(score=float(score),n=n,first=list(p),correct=sum(i==j for i,j in enumerate(p)),identity_gap=float(score-x.trace()))
def costs(gs):
    return dict(nodes=sum(a['count']for a in gs),seconds=sum(a['seconds']for a in gs),
                bytes=sum(a['weight_bytes']for a in gs),peak=max(a['peak']for a in gs),min_free=min(a['min_free']for a in gs))
def inspect(k,params,r,meta,obs,details):
    summary={};errors={};D=load(HERE/(k+'-批次核对.json'))['files']
    maxerr=0;cases={}
    layers=[0,1,16,32]if k=='smol'else[0,1,12,24]
    cfg={s:params[k+'_'+s]for s in ('delta','bias','eps','weight','pair')}
    last=str(layers[-1]);coef=cfg['delta']*cfg['weight'];b0=np.dot(cfg['bias'],cfg['delta'])
    original_t={}
    for row,group in enumerate(meta['files']):
        addr=group[0];fp=batch(k,addr);fn=fp.with_suffix('.json');fz=fp.with_suffix('.npz')
        assert D[addr]==[sha(fn),sha(fz)]
        z=load(fn);vals=np.array(z['lp'])
        refs=np.array(z['refs'][9:])[:,-2:].reshape(2,9,4,2)
        a=refs[:,:,0,-1]-1
        L=np.zeros((2,9,3))
        with np.load(fz)as src:
            vectors={t:src[str(t)][a].astype(float)for t in layers}
            end=src[last]
        for w,q in product(range(2),range(9)):
            x=refs[w,q,1:];sp=[slice(l,h)for l,h in x]
            for name in ('ids','lp','obs'):
                sub=[z[name][s][:-1]for s in sp];assert sub[0]==sub[1]==sub[2]
            assert z['ids'][x[0,1]-1]==cfg['pair'][0]and z['ids'][x[2,1]-1]==cfg['pair'][1]
            assert np.array_equal(end[sp[0]][:-1],end[sp[1]][:-1])and np.array_equal(end[sp[1]][:-1],end[sp[2]][:-1])
            lp=np.array([sum(vals[s])for s in sp])
            L[w,q]=lp
            s=vals[x[2,1]-1]-vals[x[0,1]-1]
            assert abs(lp[2]-lp[0]-s)<1e-11
            h=end[x[2,1]-2].astype(float)
            if k=='bloom':h=h-np.mean(h)
            t=math.sqrt(float(np.dot(h,h))/len(h)+float(cfg['eps']))
            proj=np.dot(h,coef)
            if row==0:original_t[w,q]=t
            linear=proj/original_t[w,q]+b0
            err=proj/t+b0-s
            maxerr=max(maxerr,abs(err));assert abs(err)<=0.0005
            key=f'{k}:{w}:{q}';det=details[key]
            assert abs(det['b0']-b0)<1e-10
            for attribute,expected in [('t',t),('p',proj),('error',err)]:assert abs(det[attribute][row]-expected)<1e-9
            for tag,expected in [('raw',s),('linear',linear)]:assert abs(obs['scores'][key+':'+tag][row]-expected)<1e-9
        for name in group:cases[name]=(L,vectors,z)
    assert len(cases)==67
    old=[cases['old/%03d'%t]for t in range(20,38)]
    summary['single_cost']=costs([v[2]for v in old])
    for e,b in product(range(2),repeat=2):
        addr=['new/%03d'%(e*24+b*12+t)for t in range(12)]
        new=[cases[a]for a in addr]
        codes=np.array([meta['z'][next(i for i,j in enumerate(meta['files'])if address in j)]for address in addr])
        A=(codes*((-1)**b)+1)//2
        assert np.array_equal(A.T@A,np.ones((9,9))+3*np.eye(9))
        L=np.array([v[0]for v in new])
        layout=list(range(9))if e==0 else [4,0,6,1,8,3,7,5,2]
        for w in [0,1]:
            actual=r[str(e)][str(b)][str(w)]
            compare(actual['L'],L[:,w],errors,'L')
            s=L[:,w,:,2]-L[:,w,:,0]
            picks=top(L[:,w])
            correct=picks==codes+1
            target=str(e)+str(b)+str(w);rec=summary[target]=dict(copy_each=correct.sum(0).tolist(),copy_all=correct.all(0).tolist(),
                costs={str(j):costs([v[2]for v in new[:j]])for j in [6,12]})
            for layer in ['p']+layers:
                def signal(record):
                    lp,vec,_=record
                    return (lp[w,:,2]-lp[w,:,0])[:,None] if layer=='p'else vec[layer][w]
                y=np.stack([signal(hi)-signal(lo)for lo,hi in zip(old[::2],old[1::2])],axis=1)
                y=centered(y,1)
                x=np.array([signal(u)for u in new])*((-1)**b)
                # Derive the inverse from the incidence matrix, not from the submitted projection code.
                xgroups=x.reshape(4,3,9,-1)
                G=centered(xgroups.mean(1),0)
                C=centered(xgroups,1).reshape(x.shape)
                B=np.stack([x[A[:,i]==1].sum(0)-x.sum(0)/3 for i in range(9)],axis=1)/3
                R=C-np.stack([y[:,a==1,:].sum(1)for a in A])
                a=actual[str(layer)]
                if layer=='p':
                    X=x[:,:,0];B=B[:,:,0];y=y[:,:,0]
                    for t,arr in [('S',X),('B',B),('Y',y),('G',G[:,:,0]),('R',R[:,:,0])]:compare(a[t],arr,errors,'p')
                    groups=top(X.reshape(4,3,9).transpose(0,2,1))
                    ix=[layout.index(int(i*3+j))if min(i,j)>=0 else -1 for i,j in zip(*groups[:2])]
                    assert ix==a['first'] and top(B).tolist()==a['full']
                    ori=top(y);full=top(B)
                    def ranks(m):return np.argsort(-m,axis=1,kind='stable')
                    sy=np.take_along_axis(y,ranks(y),axis=1);sb=np.take_along_axis(B,ranks(B),axis=1)
                    diff=abs(B-y).max(1)
                    ygap=sy[:,0]-sy[:,1];bgap=sb[:,0]-sb[:,1]
                    rec.update(row=(groups[0]==np.array(layout)//3).tolist(),col=(groups[1]==np.array(layout)%3).tolist(),six=ix,
                               twelve=full.tolist(),single=ori.tolist(),gap=bgap.tolist(),old_gap=ygap.tolist(),error=diff.tolist(),
                               certified=(ygap>2*diff+TOL).tolist(),Rmax=float(abs(R).max()),Gmax=float(abs(G).max()),Rmean=float(abs(R).mean()),
                               same_order=(ranks(y)==ranks(B)).all(1).tolist(),forced=permutation(B))
                    if k=='qwen':print(target,sum(rec['row']),sum(rec['col']),sum(i==j for i,j in enumerate(ix)),
                        sum(full==np.arange(9)),sum(rec['certified']),sum(rec['copy_all']),rec['forced']['correct'],round(rec['Rmax'],5))
                else:
                    vals={'Y':norm(y),'B':norm(B),'R':norm(R),'G':norm(G),'Yc':norm(centered(y,0)),'Bc':norm(centered(B,0))}
                    for t,v in vals.items():compare(a[t],v,errors,'h')
                    if layer==0:assert all((v==0).all()for v in vals.values())
                    rec[str(layer)]={t:top(vals[t]).tolist()for t in ['Y','B','Yc','Bc']}
    summary.update(largest=errors,maxerr=float(maxerr))
    print(k,maxerr,errors)
    return summary
def main():
    assert __debug__
    for m in ['四款合改封存','两种读数封存','合改计分封存']:checkhash(HERE/(m+'.json'))
    r=load('合改计分/result.json');meta=load('meta.json');obs=load('两种读数/obs.json');details=load('两种读数/details.json')
    assert obs['z']==meta['z']and len(details)==72 and len(obs['scores'])==144
    with np.load('params.npz')as f:
        got={k:inspect(k,f,r[k],meta,obs,details)for k in ['qwen','dec','bloom','smol']}
    save('合改逐项核对.json',got)
if __name__=='__main__':main()
