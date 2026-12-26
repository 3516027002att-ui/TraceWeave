"""Audit dsh measurements via a Walsh transform and explicit sign tables on all eight contexts."""
from check_actvectors import (ROOT, PREV, CASES, MODELS, RAW, B, read, verify, cli, np,
                              HALVES)
from check_readout import earlier, norm, cosine, mean_rows, EQ, CLOSE
from itertools import product
CONTROLS=list(product(B,repeat=5))
U=np.array([[1,1],[1,-1]],dtype=float)
# Inputs in 00,01,10,11 order. The Kronecker product lists a before n.
TRANS=np.kron(U,U)[[0,2,1,3]]
assert np.array_equal(TRANS,np.array([[1,(-1)**n,(-1)**a,(-1)**(n+a)]
                                     for n,a in product(B,B)]).T)
SIGNS=np.array([[1,-1],[-1,1]],dtype=float)
NAMES=['Capital goods','Consumer goods']


def near(x):
    return int(((np.abs(x)>EQ)&(np.abs(x)<CLOSE)).sum())


def tally(x):
    return [int((x>EQ).sum()),int((x < -EQ).sum()),int((np.abs(x)<=EQ).sum())]


def report(scores,expected):
    signed=scores*expected
    z=signed.reshape(len(scores),-1)
    return dict(places=len(z),per_place=z.shape[1],outcome=tally(z),near=near(z),
                full=int((z>EQ).all(axis=1).sum()),flipped=int((z < -EQ).all(axis=1).sum()),
                by_order=[int((signed[:,j].reshape(len(z),-1)>EQ).all(axis=1).sum()) for j in B],
                matches=(z>EQ).sum(axis=1).tolist(),minimum=z.min(axis=1).tolist())


def read_layer(k,h,items):
    arr=[]
    score=[]
    for j in range(len(items)):
        prefix=RAW/k/('%03d'%j)
        rec=read(prefix.with_suffix('.json'))
        refs=rec['refs']
        if h!='prob':
            with np.load(prefix.with_suffix('.npz')) as z:
                values=mean_rows(z[h],refs)
            # o,i,f,n,a,u,dim -> o,f,u,n,a,i,dim
            arr.append(values.reshape(2,2,2,2,2,4,-1)[:,:,:,:,:,:2,:].transpose(0,2,5,3,4,1,6))
        else:
            lp=np.array(rec['lp'])
            vals=[lp[r[2]:r[3]] for j,r in enumerate(refs) if j%4>=2]
            x=np.array(vals).reshape(2,2,2,2,2,2,2)
            score.append((x[...,0,:]-x[...,1,:]).cumsum(axis=-1))
    return np.asarray(arr if h!='prob' else score)


def check_claimed(rows,ids,tables):
    assert [z[:2] for z in rows]==ids
    errors=[]
    for i,tab in enumerate(tables):
        m=len(tab.shape)-2
        rows0=np.array([r[2+i] for r in rows],dtype=float)
        assert np.isfinite(rows0).all() and len(rows0)==len(ids)
        assert np.array_equal(rows0[:,:,:m], np.broadcast_to(list(product(B,repeat=m)),rows0[:,:,:m].shape))
        vals=rows0[:,:,m:].reshape(tab.shape)
        err=np.abs(tab-vals)
        errors.append(float(err.max()))
        np.testing.assert_allclose(tab,vals,rtol=3e-11,atol=2e-12)
        for th in (EQ,CLOSE):
            assert np.array_equal(np.sign(np.abs(tab)-th),np.sign(np.abs(vals)-th))
    return errors


def process_prob(scores):
    out={}
    signs=SIGNS[None,None,None,:,:]*np.array([1.,-1.])[None,None,:,None,None]
    for fi in B:
        for u in B:
            a=scores[:,:,:,fi,:,:,u]
            d=a[:,:,0]-a[:,:,1]
            parts=np.matmul(d.reshape(len(d),2,4), TRANS.T)*.25
            np.testing.assert_allclose(parts@TRANS,d.reshape(len(d),2,4),atol=1e-12)
            # Exact condition per order: r must beat the largest adverse sum, not the average.
            r=parts[...,3]
            adverse=-(d*SIGNS).reshape(len(d),2,4)+r[...,None]
            threshold=adverse.max(axis=-1)
            assert np.array_equal((r-threshold>EQ),(d*SIGNS>EQ).all(axis=(2,3)))
            o=dict(raw=report(a,signs),exchange=report(d,SIGNS),term=tally(r),
                   both_terms=int((r>EQ).all(axis=1).sum()),near=near(r),
                   beats_name=int((np.abs(r)>np.abs(parts[...,1])).sum()),
                   adverse=threshold.tolist(),terms=parts.tolist())
            out[str(fi)+str(u)]=o
    return out


def measures(v,x,train):
    d=x[...,0,:]-x[...,1,:]  # batch o f u n a dim
    flat=d.reshape(*d.shape[:4],4,d.shape[-1])
    c=np.matmul(TRANS,flat)*.25
    np.testing.assert_allclose(np.matmul(TRANS,c),flat,atol=1e-12)
    total=np.square(norm(flat)).mean(axis=-1)
    power=np.square(norm(c)).sum(axis=-1)
    np.testing.assert_allclose(total,power,atol=1e-10,rtol=1e-11)
    r=c[...,3,:]
    w=r[train].mean(axis=(0,1)) # f u d
    row=[cosine(d,v)]
    contrast=[]
    for g in B:
        row.append(cosine(d,w[g,:,None,None,:]))
        contrast.append(cosine(r,w[g]))
    tab1=np.stack([*row,norm(d)],axis=-1)
    tab2=np.concatenate([norm(c),np.stack([cosine(r,r[:,:,::-1]),cosine(r,r[:,::-1]),*contrast],axis=-1)],axis=-1)
    return tab1,tab2


def vector_report(z,y,test):
    result={}
    for f,u in product(B,B):
        pad=y[:,:,f,u,:]
        magnitudes=pad[...,:4]
        use=pad[...,3]
        read=dict(external=report(z[:,:,f,u,:,:,0],SIGNS),swapword=tally(pad[...,4]),swaporder=tally(pad[:,0,5]),
                  power=float((use**2).sum()/(magnitudes**2).sum()) if np.any(magnitudes) else None,
                  over_name=int((use>pad[...,1]).sum()),over_main=int((use>pad[...,0]).sum()),
                  highest=int((use>pad[...,:3].max(axis=-1)).sum()),
                  eligible=int((use>0).sum()),agreement=pad[...,4].tolist(),
                  heldout={})
        for g in B:
            cur=z[test,:,f,u,:,:,1+g]
            c=pad[test,:,6+g]
            p=report(cur,SIGNS)
            read['heldout'][str(g)]=dict(exchange=p,term=tally(c),term_near=near(c),
                                          both_terms=int((c>EQ).all(axis=1).sum()),
                                          both_opposite=int((c< -EQ).all(axis=1).sum()))
        result[str(f)+str(u)]=read
    return result


def main(which=None):
    for f in ('计算前','输入封存','计算实现封存','执行前'):
        verify(ROOT/(f+'.json'))
    verify(PREV.parent/'远近名称/执行封存.json')
    items=read(CASES)
    ids=[r[0][:2] for r in items.values()]
    train=np.array([m<='2025-03' for m,_ in ids])
    assert len(ids)==38 and int(train.sum())==19 and len(set(tuple(q) for q in ids))==38
    for rows in items.values():
        assert [r[2] for r in rows]==[''.join(map(str,t)) for t in product(B,B,B,B,B,range(4))]
    result={'places':ids,'training':int(train.sum())}
    for group,models in HALVES.items():
        if which and which!=group:continue
        verify(ROOT/(group+'前.json'))
        verify(ROOT/(group+'封存.json'))
        for k in models:
            claimed=read(ROOT/group/(k+'.json'))
            layers=read(RAW/k/'000.json')['layers']
            assert set(claimed)=={'prob',*map(str,layers)}
            reply=result[k]={}
            for h in map(str,['prob',*layers]):
                x=read_layer(k,h,ids)
                if h=='prob':
                    err=check_claimed(claimed[h],ids,[x])
                    scores=process_prob(x)
                    print(k,h,[(s,o['raw']['outcome'][0],o['exchange']['outcome'][0],o['exchange']['full'],o['both_terms']) for s,o in scores.items()])
                else:
                    z,y=measures(earlier(k,h),x,train)
                    err=check_claimed(claimed[h],ids,[z,y])
                    scores=vector_report(z,y,~train)
                    if int(h)==layers[2]:
                        print(k,h,[(s,o['external']['full'],o['heldout']['0']['exchange']['full'],
                                     o['heldout']['0']['both_terms']) for s,o in scores.items()])
                reply[h]=dict(maxerror=err,scores=scores)
                del x
    return result


if __name__=='__main__':
    cli(main)
