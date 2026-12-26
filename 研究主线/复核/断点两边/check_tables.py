"""Recompute printed and comparison cells from integer measurement bins.

Fit left and right polynomials separately by weighted QR. The linear estimator
of each fitted ordinate is then squared to compute HC1 from within-bin moments.
"""
from rd_common import *
def moments():
    x=data()
    k=x['Alcohol1'].to_numpy().astype(int)
    y=x[['white','male','aged','acc','recidivism']].to_numpy(dtype=float)
    freq=np.bincount(k)
    levels=np.flatnonzero(freq)
    s=np.stack([np.bincount(k,weights=t) for t in y.T],axis=1)
    sq=np.stack([np.bincount(k,weights=t*t) for t in y.T],axis=1)
    return levels,freq[levels],s[levels],sq[levels]
def ordinates(x,c,s,t,degree,at):
    # Use an affine change of coordinates on each side; avoid the ill-conditioning
    # of a raw polynomial when comparing fitted values at x=0 (extrapolation).
    mid=(x.max()+x.min())/2
    scale=x.max()-mid
    X=np.vander((x-mid)/scale,degree+1,increasing=True)
    y=np.power((at-mid)/scale,np.arange(degree+1))
    w=c[:,None]**.5
    Q,R=np.linalg.qr(X*w)
    co=np.linalg.solve(R,Q.T@(s/w))
    pred=X@co
    ss=t-2*pred*s+c[:,None]*pred*pred
    assert ss.min()>=-1e-7
    infl=(Q@np.linalg.solve(R.T,y))/w[:,0]
    np.testing.assert_allclose(infl@s,y@co,rtol=1e-11,atol=1e-11)
    return y@co,(infl**2)@ss
def fit(m,sel,high,raw,at):
    k,c,s,t=m
    n=int(c[sel].sum())
    x=(k/1000).astype('float32').astype(float) if raw else k/1000
    buf=[]
    for deg in (1,2):
        parts=[]
        for side in (~high,high):
            j=side&sel
            parts.append(ordinates(x[j],c[j],s[j],t[j],deg,at))
        (lo,vlo),(hi,vhi)=parts
        a=n/(n-2*(deg+1))
        z=np.array([s[sel].sum(axis=0)/n,lo,hi-lo,(a*vlo)**.5,(a*(vlo+vhi))**.5]).T
        buf.extend(z[-1:] if deg==2 else z)
    return np.array(buf)
def printed():
    tab6,tab7,_=tables()
    assert tab6[0]==['Outcome','White','Male','Age','Accident']
    assert tab7[0]==['Quantity','Local linear','Local quadratic']
    r={}
    for j,label in enumerate(tab6[0][1:]):
        p=j+1
        slope,se=tab6[1][p].split()
        r[label]=[int(tab6[3][p]),float(tab6[2][p]),None,float(slope),float(se.strip('()'))]
    for p,label in enumerate(tab7[0][1:],1):
        r[label]=[int(tab7[6][p]),float(tab7[5][p]),float(tab7[4][p]),float(tab7[1][p]),float(tab7[2][p].strip('()'))]
    return r
def matching(cells,n,z):
    misses=[]
    for i,(name,vals) in enumerate(cells.items()):
        actual=[n,*z[i,[0,1,2,4]]]
        for lab,a,b in zip(('N','mean','below','jump','SE'),actual,vals,strict=True):
            if b is None:continue
            if abs(a-b)>(0 if lab=='N' else 0.00005):
                misses.append(name+'/'+lab)
    return misses
def check():
    verify('表复算前.json')
    verify('表复算封存.json')
    claim=read('表复算/fits.json')
    m=moments()
    k,c,s,t=m
    assert c.sum()==claim['count']
    tabs=printed()
    out={'printed':tabs}
    for label,b in [('wide',50),('narrow',25)]:
        w=(abs(k-80)<=b)
        low=k==80-b
        hi=k==80+b
        base=k>=80
        rc=(k/1000).astype('float32').astype(float)
        assert np.array_equal((rc>=(80-b)/1000)&(rc<=(80+b)/1000),w&~low)
        assert np.array_equal(rc>=.08,k>80)
        assert np.array_equal(abs(k/1000-.08)<=b/1000,w)
        spec={'x0':(w,base,False,.08),'xl':(w&~low,base,False,.08),'xh':(w&~hi,base,False,.08),
              'xd':(w,k>80,False,.08),'xld':(w&~low,k>80,False,.08),
              'raw':(w&~low,k>80,True,.08),'f32':(w,base,True,.08),
              'center':(w,base,False,0.)}
        for a,v in {'early':'xl','late':'xd','rx':'f32','dist':'x0','tol':'x0'}.items():spec[a]=spec[v]
        entries=out[label]={}
        assert set(spec)==set(claim[label])
        for key,(take,high,raw,at) in spec.items():
            n,nt=int(c[take].sum()),int(c[take&high].sum())
            got=claim[label][key]
            assert (n,nt)==(got['n'],got['nt'])
            z=fit(m,take,high,raw,at)
            err=float(np.max(abs(z-np.array(got['fits']))))
            np.testing.assert_allclose(z,got['fits'],rtol=1e-7,atol=2e-9)
            entries[key]=dict(n=n,nt=nt,removed=int(c[w&~take].sum()),moved=int(c[take&(high!=base)].sum()),
                              maxerr=err,printed_misses=matching(tabs,n,z),values=z.tolist())
        print(label,'match', [k for k,r in entries.items() if not r['printed_misses']],
              'maxerr',max(t['maxerr'] for t in entries.values()))
    for label in ('x0','xd','raw','center'):
        r=out['wide'][label]
        print(label,r['n'],r['nt'],len(r['printed_misses']),[round(u[2],6) for u in r['values'][-2:]])
    return out
if __name__=='__main__':main(check)
