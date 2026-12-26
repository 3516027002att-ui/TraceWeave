"""Recompute calibration without looking at test labels. Include a test-independent null."""
from check_missing import HERE,sha,read,reference,assess,EPS,aggregate,ORDERS,center,read_held
import argparse,json
from pathlib import Path
import numpy as np


def states(m,l):
    for i in range(48):
        p=HERE/'执行'/m/f'{i:02}.npz'
        with np.load(p,allow_pickle=False) as f:
            yield f[l].astype(float).reshape(6,19,-1)[:,1::2].reshape(6,3,3,-1)


def contrast(h,y):
    # Each 3x3 label contrast has zero row/column sums. No need to double-center h.
    u=np.einsum('nij,nijh->nh',np.where(y,1.,-2.),h,optimize=False)/6
    return u


def audit():
    assert __debug__
    for item in ['执行封存.json','重分封存.json']:
        for k,d in read(HERE/item)['files'].items():assert sha(HERE/k)==d
    _,k,y=reference()
    model=read(HERE/'重分/results.json')
    orig=read(HERE/'核对.json')['models']
    parity=np.array([sum(i>j for t,i in enumerate(p) for j in p[t+1:])%2 for p in ORDERS])[k[:,4]]
    assert (parity==np.isin(k[:,4],[1,2,5])).all()
    out={}
    # Fold-only diagnostic. Each input is a vector representing only the prompt position.
    fake=np.broadcast_to(np.eye(9).reshape(1,3,3,9),(288,3,3,9))
    fold,n=read_held(fake,k,y)
    assert np.min(n)>0 and (fold[y==0]>0).all() and (fold[y!=0]<0).all()
    assert assess(-fold,k,y)['primary']['both']==144
    assert assess(fold,k,y)['primary']['both']==0
    for i in [0,1]:
        for t in (0,1,None):
            mask=(k[:,0]!=i)&((parity==t) if t is not None else True)
            assert np.linalg.norm(contrast(fake[mask],y[mask]).mean(0))<1e-10
    out['no_text']=dict(old_correct=0,inverted=288,fixed_no_signal=288,example=fold[0].tolist())
    # Low-total assignment from additive scores always ties. Centering alone cannot change assignment.
    for m,block in model.items():
        result=out[m]={}
        for l,v in block.items():
            a=np.concatenate(list(states(m,l)))
            c=contrast(a,y)
            stats=result[l]={}
            for subset,bit in [('all',None),('even',0),('odd',1)]:
                item=v[subset]
                val=np.zeros_like(y,dtype=float)
                for s in range(2):
                    test=k[:,0]==s
                    train=(~test)&((parity==bit) if bit is not None else True)
                    assert (y[train]==0).sum(0).min()==(y[train]==0).sum(0).max()==train.sum()//3
                    u=c[train].mean(0)
                    d=u@u
                    np.testing.assert_allclose(d,item['norms'][s],rtol=1e-7,atol=1e-14)
                    if d>1e-12:
                        val[test]=center(a[test]@u)/d
                np.testing.assert_allclose(val,item['scores'],rtol=2e-6,atol=2e-7)
                z=assess(val,k,y)
                v1=np.asarray(z['local'])>EPS;v2=np.asarray(z['margins'])>EPS
                assert v1.tolist()==item['local'] and v2.tolist()==item['match']
                a1=np.asarray(orig[m]['center']['local'])>EPS
                a2=np.asarray(orig[m]['presence']['margins'])>EPS
                record=stats[subset]=dict(local=z['primary'],match=z['match'],norms=item['norms'])
                if bit is None:
                    record.update(local_gain=int((v1&~a1).sum()),local_loss=int((~v1&a1).sum()),
                                  match_gain=int((v2&~a2).sum()),match_loss=int((~v2&a2).sum()))
                else:
                    record.update(opposite_local=int(v1[parity!=bit].sum()),opposite_match=int(v2[parity!=bit].sum()))
            stats['opposite']={n:aggregate(np.where(parity==0,v['odd'][n],v['even'][n]),k) for n in ('local','match')}
            print(m,l,*(stats['all'][n]['both'] for n in ('local','match')),*(stats['opposite'][n]['both'] for n in ('local','match')),
                  *(stats['all'][n] for n in ('local_gain','local_loss','match_gain','match_loss')))
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser()
    a=p.add_mutually_exclusive_group()
    a.add_argument('--out',type=Path);a.add_argument('--check',type=Path);args=p.parse_args()
    x=audit()
    if args.out:
        with args.out.open('x',encoding='utf8') as f:json.dump(x,f,indent=1,allow_nan=False)
    if args.check:assert x==read(args.check)
