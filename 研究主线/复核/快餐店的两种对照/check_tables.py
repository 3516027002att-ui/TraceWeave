"""Verify the 40 table entries, two sample rules and all row weights without SAS or dsh code."""
from ck_data import *
from itertools import combinations
from math import sqrt

# Printed order in Table 3 is PA,NJ,NJ-PA,L,M,H,L-H,M-H. Internal order keeps primitive means first.
COLUMNS=['PA','NJ','NJ−PA','L','M','H','L−H','M−H']
ORDER=[0,1,5,2,3,4,6,7]
T3=np.array([
    [23.33,20.44,-2.89,19.56,20.08,22.25,-2.69,-2.17],
    [21.17,21.03,-.14,20.88,20.96,20.21,.67,.75],
    [-2.16,.59,2.76,1.32,.87,-2.04,3.36,2.91],
    [-2.28,.47,2.75,1.21,.71,-2.16,3.36,2.87],
    [-2.28,.23,2.51,.90,.49,-2.39,3.29,2.88]])
T4=np.array([[2.33,1.19,8.79],[2.30,1.20,8.78],[15.65,6.08,8.76],
             [14.92,6.21,8.76],[11.91,7.39,8.75]])

def rowest(d,limit=None):
    n=d['nj'];w=d['w100'];pre=d['pre'];post=d['post'];temp=d['temporary']
    select=np.ones(len(n),bool) if limit is None else limit
    groups=np.stack([~n,n,n&(w==425),n&(w>=426)&(w<=499),n&(w>=500)])
    if limit is None:
        assert groups.sum(axis=1).tolist()==[79,331,101,140,73]
    use=np.isfinite(pre)
    end=np.isfinite(post)
    both=use&end
    masks=[use,end,both,use&(end|temp)]
    freq=np.stack([groups & (select & m) for m in masks]).astype(float)
    size=freq.sum(axis=2).astype(int)
    assert size.min()>0
    a,b,c,e=freq/size[...,None]
    zero=np.zeros_like(a)
    first=np.stack([a,zero,-a,-c,-e])
    second=np.stack([zero,b,b,c,e])
    two=np.concatenate([first,second],axis=2)
    mix=np.vstack([np.eye(5),np.array([[-1,1,0,0,0],[0,0,1,0,-1],[0,0,0,1,-1]])])
    coeff=mix@two
    # For row 5, the zero at a temporarily closed outlet is a coding rule.
    # For earlier rows the missing cells have zero coefficient.
    values=coeff@np.nan_to_num(np.r_[pre,post])
    return size,coeff,values

def audit_table(d,raw):
    size,u,v=rowest(d)
    assert size.tolist()==raw['samples']
    errors=[close(u,raw['weights']),close(v,raw['means'])]
    printed=v[:,ORDER]
    bad=np.argwhere(np.abs(T3-printed)>.005+1e-12)
    off=[[int(i+1),COLUMNS[j],float(T3[i,j]),float(printed[i,j])] for i,j in bad]
    # A scalar repeated across roles cannot anchor row, column and sample at once.
    choices=[(i+1,COLUMNS[j]) for i,j in np.argwhere(T3==-2.16)]
    both=[i+1 for i in range(5) if T3[i,5]==-2.16 and T3[i,0]==-2.28]
    assert both==[4] and len(choices)==2
    # Direct relative-to-PA vs within-NJ contrasts. Distinguish the baseline and balance.
    panels=[]
    for idx in (2,3,4):
        pa,nj,low,mid,hi=v[idx,:5]
        diag=hi-pa
        a=nj-pa
        b=low-hi
        close(a-b,diag+(nj-low))
        close((low-pa)-b,diag)
        contrasts=u[idx,5]-u[idx,6]
        residual=contrasts-(u[idx,4]-u[idx,0])
        close(residual,u[idx,1]-u[idx,2])
        panels.append(dict(row=idx+1,PA=pa,NJ=nj,L=low,H=hi,H_PA=diag,NJ_PA=a,L_H=b,L_PA=low-pa,
                           naive_difference=a-b,omitted=nj-low,nonzero_terms=int(np.count_nonzero(residual))))
    # Fix all reported membership requirements; compare all eight linear functionals.
    links={}
    for name in ['strict','actual']:
        s,w,z=rowest(d,d[name])
        assert np.array_equal(w[2],w[3]) and np.array_equal(w[3],w[4])
        target=w[3,5]
        same=np.all(w[3,ORDER]==target,axis=1)
        assert np.flatnonzero(same).tolist()==[2]
        links[name]=dict(sizes=s[2].tolist(),values=z[3,ORDER].tolist(),equal=[COLUMNS[j] for j in np.flatnonzero(same)],
                         b=float(z[3,5]))
    return dict(values=printed.tolist(),sizes=size.tolist(),discrepancies=off,maxerrors=errors,
                repeated=[[int(i),j] for i,j in choices],joint=[int(i) for i in both],
                panels=panels,restricted=links)

def matrices(d,mask):
    r=d['row']
    g=d['g'][mask]
    n=d['nj'][mask].astype(float)
    y=d['change'][mask]
    one=np.ones(len(g))
    def cols(*v):
        return np.column_stack((one,*v))
    # Match the declared dummy order for direct comparison of every column weight.
    c=[(r['CHAIN'][mask]==v).astype(float) for v in (2,3,4)]+[r['CO_OWNED'][mask]]
    reg=[r[k][mask] for k in ('SOUTHJ','CENTRALJ','PA1','PA2')]
    designs=[cols(n),cols(n,*c),cols(g),cols(g,*c),cols(g,*c,*reg),cols(g,n),cols(g,n,*c),
             cols(g,*c[:3],*reg)]
    singular=cols(g,n,*c,*reg)
    h=np.array([-1,0,1,0,0,0,0,0,0,1,1])
    assert not np.any(singular@h)
    assert np.linalg.matrix_rank(singular)==10
    return g,n,y,designs

def regress(d,key,stored):
    mask=d[key]
    assert stored['indices']==positions(mask)
    g,n,y,designs=matrices(d,mask)
    assert g.shape==y.shape
    means=[float(g[n==1].mean()),float(y.mean()),float(y.std(ddof=1))]
    close(means,[stored[k] for k in ('gbar','ybar','ysd')])
    models=[]
    count=7 if key=='strict' else 8
    assert len(stored['models'])==count
    for j,x in enumerate(designs[:count]):
        s=stored['models'][j]
        # Thin QR yields every coefficient weight without forming X'X or using the supplied outputs.
        q,r=np.linalg.qr(x,mode='reduced')
        W=np.linalg.solve(r,q.T)
        t=np.zeros((len(W),410))
        t[:,mask]=W
        b=W@y
        e=y-x@b
        df=len(y)-len(b)
        sig=np.linalg.norm(e)/sqrt(df)
        se=sig*np.linalg.norm(W,axis=1)
        assert df==s['dof']
        err=[close(b,s['b']),close(se,s['se']),close(sig,s['sigma']),close(t,s['influence'])]
        close(W@x,np.eye(len(b)))
        result=dict(spec=j+1,b=b.tolist(),se=se.tolist(),sigma=float(sig),df=df,max_abs=max(err))
        if j<5 or j==7:
            row=T4[j if j<5 else 4]
            signs=np.array([b[1],se[1],sig])-row
            result['delta']=signs.tolist()
            result['within_half_unit']=(abs(signs)<=.005+1e-12).tolist()
        if j in (5,6):
            result['t_N']=float(b[2]/se[2])
        models.append(result)
    # Residualize on the same covariates, once with no chain controls, once with them.
    paths=[]
    for j,base in enumerate([designs[0][:,:1],designs[1][:,[0,2,3,4,5]]]):
        q=np.linalg.qr(base)[0]
        ns=n-q@(q.T@n); gs=g-q@(q.T@g)
        norm=ns@ns
        d0=(ns@gs)/norm
        sq=(ns@gs)**2/(norm*(gs@gs))
        assert 0<sq<1
        diff=models[j]['b'][1]-d0*models[2+j]['b'][1]
        joined=models[5+j]['b'][2]
        close(diff/(1-sq),joined)
        wn=np.array(stored['models'][j]['influence'][1])
        wg=np.array(stored['models'][2+j]['influence'][1])
        wj=np.array(stored['models'][5+j]['influence'][2])
        close(wn-d0*wg,(1-sq)*wj)
        paths.append(dict(controls=bool(j),scale=float(d0),r2=float(sq),contrast=float(diff),b=joined,
                          adj_t=models[5+j]['t_N'],same_weights=True))
    close(paths[0]['scale'],means[0])
    # In the model with region indicators, the residualized G weights sum to zero in each region.
    region=np.column_stack([d['row'][k][mask] for k in ('SOUTHJ','CENTRALJ','NORTHJ','PA1','PA2')])
    wt=np.array(stored['models'][4]['influence'][1])[mask]
    close(wt@region,np.zeros(5))
    return dict(summary=means,N=len(y),models=models,joined=paths,
                contribution_first=float(means[0]*models[2]['b'][1]),
                individual_PA_nonzero=int(np.sum((n==0)&(abs(wt)>1e-12))),
                region_sums=(wt@region).tolist())

def table_run():
    verify('来源封存','首读前','复算前','复算封存','核表前','例外前','补算封存')
    d=records()
    a=read('计算/result.json')
    z=read('补算/extra.json')
    assert a['count']==410 and a['duplicates']=={'407':[42,168]}
    assert a['status']=={str(k):v for k,v in Counter(map(int,d['s'])).items()}
    failure=read('计算/error.json')
    assert (failure['rank'],failure['params'],failure['model_index'])==(10,11,8)
    assert z['added']==positions(d['actual']^d['strict'])
    x=audit_table(d,a)
    strict=regress(d,'strict',a)
    actual=regress(d,'actual',z)
    for s,r in [('strict',strict),('actual',actual)]:
        close(r['models'][0]['b'][1],x['restricted'][s]['values'][2])
    added=d['actual']^d['strict']
    assert np.array_equal(added,d['s']==3)
    assert abs(actual['summary'][1]+.237)>.0005
    print('table 3',x['discrepancies'])
    print('table 4',[(r['spec'],r.get('within_half_unit')) for r in actual['models']])
    print('joined',actual['joined'])
    print('N, mean, sd',strict['N'],actual['N'],actual['summary'])
    print('nonzero PA change weights',actual['individual_PA_nonzero'])
    return dict(table3=x,strict=strict,actual=actual,added=positions(added),
                delta=d['change'][added].tolist(),status=Counter(map(str,d['s'])),
                closure_mean=float(d['pre'][added].mean()))

if __name__=='__main__':
    run(table_run)
