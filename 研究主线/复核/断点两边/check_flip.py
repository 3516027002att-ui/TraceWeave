"""Certificate distinguishing nonzero dependence from a change in public rounded values."""
from check_band_family import *
from math import isclose
def audit_flip():
    verify('单改前.json');verify('单改封存.json')
    x=read('单改复算/flip.json')
    df=data()
    left,right=Side(df,False),Side(df,True)
    b=F(233,2)
    base=right.value(b)-left.value(F(1126,25))
    def compute(s,r):
        total=F(0)
        for i,(n,m) in enumerate(zip(s.n,s.s)):
            if n and i<=max(s.h,r):
                assert n>=4
                total+=s.coeff(r,i)**2*F(m*(n-m),n-1)
        return total
    var=compute(right,b)+compute(left,F(1126,25))
    z=read('标准误核对.json')['nonempty']
    assert base==F(z['effect']) and var==F(z['variance'])
    assert P[0]<base<P[1] and V[0]<var<V[1]
    assert all(isclose(v,u,rel_tol=0,abs_tol=1e-10) for v,u in zip(x['base'],[float(base),sqrt(float(var))],strict=True))
    def value(i,k):
        n,m=right.n[i],right.s[i]
        a=coefs[i]
        assert 0<=m+k<=n
        # Change in m(n-m) is k(n-2m-k).
        return base+k*a,var+a*a*F(k*(n-2*m-k),n-1)
    def ok(p,v):
        assert p not in P and v not in V
        return P[0]<p<P[1] and V[0]<v<V[1]
    coefs={i:right.coeff(b,i) for i in range(70,87)}
    assert all(coefs.values())
    us=Counter()
    rows=[];hits=[];changed=[];count=0
    for (i,a),v,row in zip(product(range(70,87),(0,1)),x['rows'],x['batches'],strict=True):
        n=right.n[i];m=right.s[i]
        total=m if a else n-m
        assert v[:3]==[i,a,total] and total>0 and row[:2]==[i,a]
        d=1-2*a
        p,z=value(i,d)
        assert p!=base
        count+=total
        if not ok(p,z):changed.append(total)
        us['positive' if coefs[i]>0 else 'negative']+=total
        assert max(abs(u-w) for u,w in zip(v[3:],[float(coefs[i]),float(p),sqrt(float(z))],strict=True))<1.e-10
        first=next((k for k in range(2,min(total,100)+1) if not ok(*value(i,k*d))),None)
        assert row[2]==first
        if first:
            t,y=value(i,d*first)
            hits.append((first,i,a,t,y))
            assert abs(float(t)-row[3])<1.e-10 and abs(sqrt(float(y))-row[4])<1.e-10
        else: assert row[3:]==[None,None,None]
        rows.append((p,sqrt(float(z))))
    assert count==24663 and sum(changed)==x['changed']
    limit=max(map(abs,coefs.values()))
    k0,i,a,y,v=min(hits)
    # For a single change of m in a bin the variance moves by at most c^2,
    # even after other edits. Distinct bins sum, independent of edit order.
    assert (k0-1)*limit < min(P[1]-base,base-P[0])
    assert (k0-1)*limit**2 < min(V[1]-var,var-V[0])
    print('baseline',float(base),sqrt(float(var)),'changed',sum(changed),'sensitivity',float(limit),'first',k0,i,a,float(y),sqrt(float(v)))
    return dict(first=dict(k=k0,t=i,old=a,y=str(y),var=str(v)),count=count,changed=sum(changed),sign=us,
       max_unit=str(limit),min_unit=str(min(map(abs,coefs.values()))),coeff={i:str(a) for i,a in coefs.items()},
       single=[[float(min(r)),float(max(r))] for r in zip(*rows)])
if __name__=='__main__':main(audit_flip)
