"""Verify the submitted 306 numerical challenges and one lower envelope with rational moments."""
from check_band_family import *
from math import floor,sqrt
def audit():
    verify('主带宽复查封存.json')
    verify('主带宽复查前.json')
    record=read('主带宽复查/probe.json')
    bounds=read('带宽族核对.json')
    assert len(record['roots'])==306 and len(record['fixed'])==81
    assert not bounds['unknown']
    df=data();left,right=Side(df,False),Side(df,True)
    L=Rect(left,80);R=Rect(right,145)
    lh=[F(32)+F(i,16) for i in range(9)]
    rh=[F(173,2)+F(i,16) for i in range(9)]
    assert Counter((F(t[0]),t[1]) for t in record['roots'])==Counter({k:2 for k in product(rh,range(70,87))})
    assert sorted((F(t[0]),F(t[1])) for t in record['fixed'])==list(product(lh,rh))
    def at(z,h,b):
        H,Y,U,A=z.terms(const(h),3,False)
        D,T,_,B=z.terms(const(b),4,False)
        y=F(Y[0]*D[0]-U[0]*T[0],H[0]*D[0])
        v=F(sum(z.var[i]*(A[i][0]*D[0]-U[0]*B[i][0])**2 for i in z.dom),z.scale*(H[0]*D[0])**2)
        return y,v
    def coeff(h,b,t):
        H,_,U,A=R.terms(const(h),3,True)
        D,_,_,B=R.terms(const(b),4,True)
        return F(A[t][0]*D[0]-U[0]*B[t][0],H[0]*D[0])
    def compare(hl,hr,bl,br,y,se):
        a,v=at(L,F(hl),F(str(bl)));z,u=at(R,F(hr),F(str(br)))
        return abs(y-float(z-a)),abs(se-sqrt(float(u+v)))
    errors=[];margins=[];comp=Counter()
    for a,b,y,v in record['fixed']:
        errors.append(compare(a,b,'45.04','116.5',y,v))
    for h,t,b,p,v,n,slack,l,g,y,s in record['roots']:
        assert t in bounds['candidate_bins'][str(floor(b))]
        assert n==0 and slack<0 and F(l) in lh
        r=F(str(b));gap=F(1,10000000);h=F(h)
        assert coeff(h,r-gap,t)*coeff(h,r+gap,t)<0
        comp[h,t]+=1
        yy,vv=at(R,h,r)
        assert abs(p-float(yy))<1.e-9 and abs(v-float(vv))<1.e-10
        errors.append(compare(l,h,g,b,y,s))
        assert abs(slack-min(y+.01775,-.01765-y,s-.00885,.00895-s))<1e-12
        margins.append(slack)
    assert max(map(max,errors))<1.e-9
    # A coarse positive bound on the size of every nonzero main-row
    # coefficient in the family, conservative because some boxes are infeasible.
    cert=[]
    H,_,_,A=R.terms(HR,3,True)
    for t,z in A.items():
        lo,hi=minmax(z,H)
        assert lo>0
        cert.append((lo,hi,t,'below'))
    for i in range(70,R.last+1):
        if str(i) in bounds['candidate_bins']:continue
        b=band(i) if i<R.last else ((i,1),(i,0))
        assert not R.maybe(HR,b)
        H,_,U,A=R.terms(HR,3,True)
        D,_,_,B=R.terms(b,4,True)
        for t in A:
            v=[x-y for x,y in zip(cross(A[t],D),cross(U,B[t]))]
            lo,hi=minmax(v,cross(H,D))
            assert hi<0 or lo>0
            cert.append((min(abs(lo),abs(hi)),max(abs(lo),abs(hi)),t,i))
    low=min(cert,key=lambda v:v[0]);high=max(cert,key=lambda v:v[1])
    assert len(cert)==(1+300-len(bounds['candidate_bins']))*17
    print(len(errors),max(map(max,errors)),max(margins),float(low[0]),float(high[1]))
    return dict(roots=len(margins),pairs=len(errors),worst_error=max(map(max,errors)),
                strongest_grid_challenge=max(margins),bounds=list(map(lambda i:str(i),[low[0],high[1]])),pieces=len(cert))
if __name__=='__main__':main(audit)
