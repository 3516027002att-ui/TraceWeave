"""Independent factorial contrasts and scoring of frozen readouts. Never run a model."""
from check_vectors import ROOT, RAW, OLDER, MODELS, BIT, HALVES, half, np, verify, read, cli
from itertools import product
from collections import Counter
EQ=1e-8
CLOSE=1e-4
SHAPES=(2,2,2,2,5,2)


def norm(x):
    return np.sqrt(np.einsum('...d,...d->...',x,x))


def ratio(x,y):
    return np.divide(x,y,out=np.zeros_like(x),where=y!=0)


def cosine(x,y):
    return ratio(np.sum(x*y, axis=-1),norm(x)*norm(y))


def mean_rows(z,refs):
    # Compute each contiguous span by a running sum in double precision.
    cuts=np.asarray(refs)[:,2:]
    assert cuts[0,0]==0 and cuts[-1,1]==len(z) and np.array_equal(cuts[1:,0],cuts[:-1,1])
    return np.add.reduceat(z.astype(float),cuts[:,0],axis=0)/(cuts[:,1]-cuts[:,0])[:,None]


def earlier(k,h):
    cases=read(OLDER/'实现/cases.json')
    vecs={}
    for key,rows in cases.items():
        wanted=[(i,(m,j),p) for i,(m,j,r,p,*_) in enumerate(rows)
                if '2024-07'<=m<='2024-12' and r=='B' and p in ('Capital goods','Consumer goods')]
        if not wanted:continue
        stem=OLDER/'执行'/k/key
        with np.load(stem.with_suffix('.npz')) as z:
            vec=mean_rows(z[h],read(stem.with_suffix('.json'))['refs'])
        for i,idx,what in wanted:
            assert what not in vecs.setdefault(idx,{})
            vecs[idx][what]=vec[i]
    assert len(vecs)==44
    return np.mean([row['Capital goods']-row['Consumer goods'] for row in vecs.values()], axis=0)


def data(k,h,dat):
    res=[]
    ids=[]
    for g,rows in dat.items():
        stem=RAW/k/g
        with np.load(stem.with_suffix('.npz')) as z:
            val=mean_rows(z[h],read(stem.with_suffix('.json'))['refs'])
        assert all(list(map(int,row[2]))==list(index) for index,row in zip(product(*map(range,SHAPES)),rows,strict=True))
        # o i j t s u d --> t u o s i j d
        res.append(val.reshape((*SHAPES,-1)).transpose(3,5,0,4,1,2,6))
        ids.append(rows[0][:2])
    return np.stack(res),ids


def measures(x,first,v):
    # Independent construction through the sum and difference of main effects.
    d=x[...,0,1,:]-x[...,1,0,:]
    c=x[...,0,0,:]-x[...,1,1,:]
    a=norm(c+d)/2
    b=norm(c-d)/2
    rel=ratio(a-b,a+b)
    np.testing.assert_allclose((a-b)*(a+b),np.sum(d*c,axis=-1),rtol=3e-9,atol=2e-9)
    sep=d[...,0,:]-d[...,1,:]
    order=sep[first].mean(axis=0,keepdims=True)[...,None,:]
    pooled=order.mean(axis=3,keepdims=True)
    pairs=d[...,:4,:].reshape(d.shape[:-2]+(2,2,d.shape[-1]))
    r=(pairs[...,0,:]-pairs[...,1,:])/2
    p=(pairs[...,0,:]+pairs[...,1,:])/2
    dot=cosine(pairs[...,0,:],pairs[...,1,:])
    np.testing.assert_allclose(norm(p)**2-norm(r)**2,
                               np.sum(pairs[...,0,:]*pairs[...,1,:],axis=-1),rtol=1e-8,atol=1e-8)
    # True causal negative control: the selector has not appeared.
    assert not np.any(r[:,1,0]) and not np.any(sep[:,1,0])
    assert all(np.array_equal(d[:,1,0,:,j],d[:,1,0,:,0]) for j in range(5))
    assert not np.any(pooled[:,1,0]) and not np.any(order[:,1,0])
    per=cosine(r[...,0,:],r[...,1,:])
    flip=cosine(r[...,0,:,:],r[...,1,:,:])
    angles=np.zeros_like(rel)
    angles[...,:4]=dot.repeat(2,axis=-1)
    full=np.stack([cosine(d,v),rel,cosine(d,pooled),cosine(d,order),angles,norm(d),a,b,
                   np.broadcast_to(norm(pooled),rel.shape),np.broadcast_to(norm(order),rel.shape)],axis=-1)
    other=dict(form=per,order=flip,change=norm(r),p=norm(p),
               pooled=cosine(r,pooled),specific=cosine(r,order))
    return full,other


def extremes(a):
    return [int((a>EQ).sum()),int((a < -EQ).sum()),int((np.abs(a)<=EQ).sum())]


def paired(a):
    # First flatten order and wording, then require both choices, then the entire location.
    flags=np.stack([a[...,0],-a[...,1],a[...,2],-a[...,3]],axis=-1)
    ok=(flags>EQ).reshape(flags.shape[:2]+(2,2))
    both=ok.all(axis=-1)
    wrong=(flags < -EQ).reshape(flags.shape[:2]+(2,2)).all(axis=-1)
    den=np.abs(flags)
    return dict(n=len(a),seen=extremes(flags),near=int(((den>EQ)&(den<CLOSE)).sum()),
                half=int(both.sum()),opposite=int(wrong.sum()),complete=int(both.all(axis=(1,2)).sum()),
                by_form=[int(both[:,:,f].all(axis=1).sum()) for f in BIT],
                flipped=[int(wrong[:,:,f].all(axis=1).sum()) for f in BIT],
                by_order=[int(both[:,o].all(axis=1).sum()) for o in BIT],
                unassigned=extremes(a[...,4]),unspecified_near=extremes(a[...,4]*np.array([-1,1])),
                successes=np.flatnonzero(both.all(axis=(1,2))).tolist())


def summarize(full,other,first,t,u):
    a=full[:,t,u]
    vals={k:v[:,t,u] for k,v in other.items()}
    row=dict(outer=paired(a[...,0]),effect=paired(a[...,1]))
    angle=a[...,:4:2,4]
    neg=angle < -EQ
    row.update(angles=extremes(angle),near_angle=int(((np.abs(angle)>EQ)&(np.abs(angle)<CLOSE)).sum()),
               anti_all=int(neg.all(axis=(1,2)).sum()),
               changed=int((vals['change']>0).sum()),
               changed_all=int((vals['change']>0).all(axis=(1,2)).sum()),
               order=extremes(vals['order']),wording=extremes(vals['form']),
               wording_same=int((vals['form']>EQ).all(axis=1).sum()),
               wording_opposite=int((vals['form'] < -EQ).all(axis=1).sum()),
               order_same=int((vals['order']>EQ).all(axis=1).sum()))
    for method,ix in (('pooled',2),('specific',3)):
        ev=vals[method][~first]
        p=paired(a[~first,...,ix])
        p.update(direction=[extremes(ev[...,f]) for f in BIT],
                 d_correct=[int((ev[...,f]>EQ).all(axis=1).sum()) for f in BIT],
                 d_reverse=[int((ev[...,f] < -EQ).all(axis=1).sum()) for f in BIT],
                 d_both=int((ev>EQ).all(axis=(1,2)).sum()))
        row[method]=p
    return row


def baseline():
    # Test the literal rules by parsing the actual two title lines and selector.
    from check_inputs import fresh, HEAD
    methods=['nearest','first','initial','revised','mentioned','explicit']
    tally={m:Counter() for m in methods}
    for g,rows in fresh().items():
        outcomes={m:{} for m in methods}
        for month,j,tag,_,text,lo,hi in rows:
            o,i,k,t,s,u=map(int,tag)
            lines=text.split('\n')
            a,b=lines[j:j+2]
            title={r.split()[0].lower(): HEAD.index(r.split(': ')[1].strip('.')) for r in (a,b)}
            assert title=={'initial':i,'revised':k}
            if i==k or t or u or s==4:
                continue
            clue=lines[j+2]
            cue='initial' if 'initial' in clue else 'revised'
            chosen=cue if 'rejected' not in clue else ('revised' if cue=='initial' else 'initial')
            for m,src in zip(methods,(b.split()[0].lower(),a.split()[0].lower(),'initial','revised',cue,chosen)):
                outcomes[m][o,i,s]=title[src]==(i if s%2==0 else k)
        for m,v in outcomes.items():
            assert len(v)==16
            tally[m]['correct']+=sum(v.values())
            tally[m]['items']+=len(v)
            tally[m]['places']+=int(all(v.values()))
            for f in BIT:
                tally[m]['form'+str(f)]+=int(all(w for (_,_,s),w in v.items() if s//2==f))
    return {k:dict(q) for k,q in tally.items()}


def main(which=None):
    for f in ['两种说法前','判读前','判读实现封存']:
        verify(ROOT/(f+'.json'))
    verify(OLDER/'执行封存.json')
    q=read(ROOT/'输入/fresh.json')
    result=dict(literal=baseline())
    for keys,models in HALVES.items():
        if which and keys!=which:continue
        verify(ROOT/(keys+'前.json'))
        verify(ROOT/(keys+'封存.json'))
        for k in models:
            stored=read(ROOT/keys/(k+'.json'))
            layers=read(RAW/k/'000.json')['layers']
            assert list(stored)==list(map(str,layers))
            table=result[k]={}
            for h,rows in stored.items():
                x,items=data(k,h,q)
                assert len(items)==38 and [r[:2] for r in rows]==items
                first=np.array([m<='2025-03' for m,j in items])
                result.setdefault('places',items)
                assert result['places']==items and 0<sum(first)<38
                v=earlier(k,h)
                full,other=measures(x,first,v)
                del x
                claimed=np.array([r[-1] for r in rows],dtype=float)
                assert claimed.shape==(38,40,14) and np.isfinite(claimed).all()
                assert np.array_equal(claimed[:,:,:4],np.broadcast_to(list(product(BIT,BIT,BIT,range(5))),(38,40,4)))
                published=claimed[:,:,4:].reshape(38,2,2,2,5,10).transpose(0,2,3,1,4,5)
                err=np.abs(published-full)
                np.testing.assert_allclose(full,published,atol=2e-12,rtol=2e-12)
                for threshold in (EQ,CLOSE):
                    assert np.array_equal(np.sign(np.abs(full[...,:5])-threshold),
                                          np.sign(np.abs(published[...,:5])-threshold))
                table[h]=dict(train=int(sum(first)),test=int(sum(~first)),score_error=float(err[...,:5].max()),
                              norm_error=float(err[...,5:].max()),reads={},
                              trace={kk:vv.tolist() for kk,vv in other.items()})
                for t,u in product(BIT,repeat=2):
                    z=table[h]['reads'][str(t)+str(u)]=summarize(full,other,first,t,u)
                    if t==1 and u==0:
                        assert z['outer']['half']==z['effect']['half']==z['changed']==0
                        assert z['pooled']['seen'][2]==8*int(sum(~first))
                    if int(h)==layers[2]:
                        print(k,h,t,u,z['outer']['half'],z['outer']['complete'],z['effect']['half'],
                              z['effect']['complete'],z['anti_all'],z['angles'],z['wording'],
                              z['pooled']['by_form'],z['pooled']['d_correct'],z['pooled']['d_reverse'])
    print(result['literal'])
    return result


if __name__=='__main__':
    cli(main)
