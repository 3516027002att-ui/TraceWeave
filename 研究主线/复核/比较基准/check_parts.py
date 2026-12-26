"""Check the executor with a thin SVD of the feature matrix and label regrouping."""
from check_frame import data,load,HERE,read,verify,np,json,Path,EPS,argparse
def score(v,b):
    sign=(v>EPS).astype(int)-(v< -EPS).astype(int)
    d,r,s,m,z,y=sign.T;out={}
    for k,vv in (('raw',sign[:,:4]),('direct',sign[:,[0,1,4,5]]),('rebuild',np.array([d,r,d*m,s*d*m]).T)):
        lab=b[:,[0,1,2,3] if k=='raw' else [0,1,4,5]]
        ok=(vv==lab).reshape(4,2,16,4)
        e=ok[1:];allfour=e.all(axis=-1)
        out[k]=dict(items=e.sum(axis=(0,1,2)).tolist(),count=int(allfour.sum()),
            per_form=allfour.sum(axis=(1,2)).tolist(),train=int(ok[0,0].all(axis=1).sum()),
            complete=np.flatnonzero(allfour.all(axis=(0,1))).tolist(),by_item=e.all(axis=(0,1)).sum(axis=0).tolist(),
            unknown=int((vv[32:]==0).sum()))
        if k=='direct':old=allfour
        if k=='rebuild':
            out['recover']=np.flatnonzero((allfour&~old).flatten()).tolist()
            out['lose']=np.flatnonzero((~allfour&old).flatten()).tolist()
    assert out['raw']['count']==out['rebuild']['count'] and out['raw']['complete']==out['rebuild']['complete']
    return out
def svd(t,labels):
    x=t[:16];center=x.mean(axis=0);X=x-center
    U,S,V=np.linalg.svd(X,full_matrices=False)
    keep=S>S[0]*1e-4 if S[0]>0 else np.zeros_like(S,dtype=bool)
    v=(t-center)@V[keep].T/S[keep]@(U[:,keep].T@labels[:16])
    delta=np.array([x[lab==1].mean(axis=0)-x[lab==-1].mean(axis=0) for lab in labels[:16].T])
    n=np.einsum('ij,ij->i',delta,delta)
    na=np.divide((t-center)@delta.T,n,out=np.zeros((len(t),len(n))),where=n>1.e-12)
    return int(keep.sum()),na,v
def main():
    verify('分读前.json');verify('分读封存.json');verify('执行封存.json')
    o=read(HERE/'分读/project.json');rows,x,y=data()
    b=np.column_stack([y[:,:2],y[:,3]*y[:,2],y[:,2]*y[:,0],y[:,2:]])
    assert b.tolist()==o['labels'] and np.array_equal(x[:,3],b[:,2]) and np.array_equal(x[:,5],b[:,3])
    result={};diff=[]
    for k,inps in o['models'].items():
        a,vv,info=load(k,rows);outputs=result[k]={}
        cols={'score8':a.reshape(128,8),'score4':a[:,:,0]-a[:,:,1]}
        for l,v in vv.items():
            cols['body.'+l]=v[:,0]
            cols['all.'+l]=v[:,1:].reshape(128,-1)
            cols['delta.'+l]=(v[:,1::2]-v[:,2::2]).reshape(128,-1)
        assert set(cols)==set(inps)
        for key,t in cols.items():
            ref=inps[key];r,c1,c2=svd(t,b)
            assert ref['rank']==r,(k,key,r,ref['rank'])
            out=outputs[key]={'rank':r}
            for name,u in [('mean',c1),('ls',c2)]:
                got=np.array(ref[name]);assert u.shape==got.shape==(128,6)
                error=float(np.max(abs(got-u)))
                np.testing.assert_allclose(got,u,atol=1e-7,rtol=2e-7)
                assert score(u,b)==score(got,b)
                out[name]=score(got,b);out[name]['max_error']=error;diff.append(error)
            if key in ['score4','score8'] or key.split('.')[-1] in ['12','16']:
                print(k,key,r,[(q,out[q]['direct']['count'],out[q]['rebuild']['count'],len(out[q]['rebuild']['complete']),out[q]['raw']['items']) for q in ('mean','ls')])
    assert len(diff)==4*14*2
    print('verified',len(diff),max(diff))
    return result
if __name__=='__main__':
    assert __debug__
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group()
    g.add_argument('--check',type=Path);g.add_argument('--out',type=Path);a=p.parse_args()
    out=main()
    if a.out:
        with a.out.open('x',encoding='utf8') as f:json.dump(out,f,ensure_ascii=False,allow_nan=False,indent=1)
    if a.check:assert out==read(a.check)
