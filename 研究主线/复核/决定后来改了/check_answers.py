"""Separate dependence on the old choice, its orientation and answer accuracy.

Uses differences of halves (not an explicit sign matrix). The scalar and
vector contrasts are also tested using the two groups of the old choice.
"""
from check_text import ROOT,MODELS,read,verify,np,sys
sys.path.insert(0,str(ROOT.parent))
from check_choice_arrays import index,validate_scores,check_val,cli
EPS=1e-8
SMALL=1e-4
KEYS='KRIV'
eta=np.array([1.,-1.,1.,-1.])[None,:,None]
tau=np.array([1.,1.,-1.,-1.])[None,:,None]
parity=np.array([1.,-1.,-1.,1.])
targ=eta[...,None]*np.where(tau[...,None]>0,parity,1.)
def extended(a):
    return np.concatenate((a,a.mean(axis=2,keepdims=True)),axis=2)
def transform(q):
    a=q.reshape(12,4,3,2,2,2,*q.shape[4:])
    for j in (3,4,5):
        lo,hi=np.split(a,2,axis=j)
        a=np.concatenate(((lo+hi)*.5,(lo-hi)*.5),axis=j)
    return a.reshape(q.shape)
def verify_parity(u,f):
    d=(u[:,:,:,0:4]-u[:,:,:,4:8])*.5
    p=(d[:,:,:,0]+d[:,:,:,3])*.5
    n=(d[:,:,:,1]+d[:,:,:,2])*.5
    m=f[:,:,:,4]
    r=f[:,:,:,7]
    check_val(p,m+r)
    check_val(n,m-r)
    diff=m*m-r*r
    np.testing.assert_allclose(diff,p*n,atol=3e-10,rtol=1e-9)
    return p,n
def small(x):
    return dict(undecided=int((abs(x)<=EPS).sum()),near=int(((abs(x)>EPS)&(abs(x)<SMALL)).sum()))
def group(margins):
    assert margins.shape[:3]==(12,4,3)
    hit=margins.reshape(12,4,3,-1)>EPS
    ok=hit.all(axis=3)
    return dict(total_each=hit[:,:,:2].sum(axis=(0,2,3)).tolist(),
                two_orders=ok[:,:,:2].all(axis=2).sum(axis=0).tolist(),
                all=int(ok[:,:,:2].all(axis=(1,2)).sum()),
                all_after=int(ok[:,:,2].all(axis=1).sum()),
                averaged=ok[:,:,2].sum(axis=0).tolist(),
                margins=margins.tolist(),separate=small(margins[:,:,:2]),pooled=small(margins[:,:,2]))
def discriminate(f,scalar):
    r=f[:,:,:,7]
    m=f[:,:,:,4]
    target=np.where(tau>0,r,m)
    other=np.where(tau>0,m,r)
    nuisance=np.max(abs(f[:,:,:,[0,1,2,3,5,6]]),axis=3)
    gap=abs(target)-abs(other)
    win=np.maximum(abs(target),abs(other))
    res=dict(kind=group(gap),dominant=group(abs(target)-np.maximum(abs(other),nuisance)),
             winner_beats_others=group(win-nuisance),largest_other=nuisance.tolist())
    if scalar:
        res.update(signed=group(np.minimum(gap,target*eta)),
                   signed_dominant=group(target*eta-np.maximum(abs(other),nuisance)),
                   informed=group(target*eta))
    return res
def alignment(f,scalar):
    rows=[]
    for x,t in [(0,7),(2,4)]:
        a,b=f[:,x,:,t],f[:,x+1,:,t]
        if scalar:
            raw=np.sign(a)*np.sign(b)
            good=(raw<0)&(np.minimum(abs(a),abs(b))>EPS)
        else:
            dot=(a*b).sum(axis=-1)
            scale=np.sqrt((a*a).sum(axis=-1)*(b*b).sum(axis=-1))
            raw=np.divide(dot,scale,out=np.zeros_like(dot),where=scale!=0)
            good=(raw<0)&(scale>0)
        rows.append(dict(values=raw.tolist(),separate=int(good[:,:2].sum()),both=int(good[:,:2].all(axis=1).sum()),
                         zero=int((raw[:,:2]==0).sum()),averaged=int(good[:,2].sum())))
    return rows
def score(k,submitted,original):
    assert len(submitted)==12
    for j in submitted:
        assert [x[:2] for x in j['fields']]==[[x,o] for x in range(4) for o in range(3)]
    err=[]
    lp=index(k,'lp').reshape(12,4,2,8,4)
    u=extended(lp[...,2]-lp[...,3])
    f=transform(u)
    p,n=verify_parity(u,f)
    err.append(check_val(f,[[[row[2] for row in j['fields'][3*x:3*x+3]] for x in range(4)] for j in submitted]))
    raw=u*np.concatenate((targ,-targ),axis=-1)
    two=(raw[...,:4]+raw[...,4:])*.5
    d=(u[...,:4]-u[...,4:])*.5
    four=(d[...,:2]-d[...,2:])*.5
    reinstated=np.concatenate([four,-four],axis=-1)*targ
    check_val(reinstated[:,:2].min(axis=-1),eta[:,:2]*f[:,:2,:,7]-abs(f[:,:2,:,6]))
    check_val(reinstated[:,2:].reshape(12,2,3,2,2).sum(axis=3),np.zeros((12,2,3,2)))
    assert ((reinstated[:,2:]>EPS).sum(axis=-1)<=2).all()
    check_val(two.mean(axis=3),np.where(tau>0,f[...,7],f[...,4])*eta)
    out=dict(single=group(raw),two=group(two),four=group(reinstated),answer=discriminate(f,True),
             coefficients=f.tolist(),orientation=alignment(f,True),strata=[p.tolist(),n.tolist()],layers={})
    print(k, 'single/two/four/eight',*[r['two_orders'] for r in [out['single'],out['two'],out['four'],out['answer']['informed']]],
          'mode,with-sign',out['answer']['kind']['two_orders'],out['answer']['signed']['two_orders'])
    layers=read(ROOT/'执行'/k/'000.json')['layers']
    out['original_embedding_cosines']=[]
    for j,d in enumerate(original):
        for i,row in enumerate(d['fields']):
            fresh=submitted[j]['fields'][i]
            assert row[:3]==fresh[:3] and set(row[3])==set(fresh[3])
            for key,v in row[3].items():
                check_val(v,fresh[3][key])
        for i,old in enumerate(d['cos']):
            for key,vals in old.items():
                if key!='0':
                    check_val(vals,submitted[j]['cos'][i][key])
                else:
                    assert np.max(np.abs(submitted[j]['cos'][i][key]))==0
                    for uu in (0,1):
                        for t in (0,1):
                            y=vals[uu][t]
                            if y!=0:
                                norms=[d['fields'][3*(2*t+r)+i][3]['0'][uu][7-3*t] for r in (0,1)]
                                assert 0<min(norms)<=max(norms)<1e-15
                                out['original_embedding_cosines'].append([j,i,uu,t,y,norms])
    for h in map(str,layers):
        values=index(k,h).reshape(12,4,2,8,4,-1)[:,:,:,:,:2]
        v=extended(values)
        coeff=transform(v)
        p,n=verify_parity(v,coeff)
        norm2=(coeff*coeff).sum(axis=-1)
        check_val(norm2[:,:,:,4]-norm2[:,:,:,7],(p*n).sum(axis=-1))
        if h=='0':
            assert (v==v[:,:,:,0:1]).all()
            assert (norm2[:,:,:,1:]==0).all()
        claim=np.array([[row[3][h] for row in j['fields']] for j in submitted]).reshape(12,4,3,2,8)
        err.append(check_val(np.sqrt(norm2).swapaxes(3,4),claim))
        layer=out['layers'][h]=[]
        for r in range(2):
            z=discriminate(norm2[...,r],False)
            z['orientation']=alignment(coeff[:,:,:,:,r,:],False)
            for t in range(2):
                err.append(check_val(z['orientation'][t]['values'],[[row[h][r][t] for row in j['cos']] for j in submitted]))
            layer.append(z)
            if h==str(layers[2]):
                print(k,h,r,'kind',z['kind']['two_orders'],z['kind']['all'],z['kind']['averaged'],
                      'opposite',[r['separate'] for r in z['orientation']])
        del v,coeff,values
    out['maxerror']=max(err)
    return out
def verify_all():
    validate_scores()
    for tag in ['计分原稿封存','修正前','首次判读封存','复算前','复算封存']:
        verify(ROOT/(tag+'.json'))
    original=read(ROOT/'算分/summary.json')
    result=read(ROOT/'复算/balanced.json')
    assert set(result)==set(original)==set(MODELS)
    return {k:score(k,result[k],original[k]) for k in MODELS}
if __name__=='__main__':cli(verify_all)
