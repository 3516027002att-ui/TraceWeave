"""Post-hoc counterexample: unchanged right-hand operation, different visibility."""
from check_band_family import *

def visibility():
    verify('单改封存.json')
    x=read('单改核对.json')
    df=data()
    left,right=Side(df,False),Side(df,True)
    L,R=Family(left,80),Family(right,130)
    br=F('116.5')
    C={i:right.coeff(br,i) for i in range(70,87)}
    assert C=={int(k):F(v) for k,v in x['coeff'].items()}
    small,large=min(C.values()),max(C.values())
    assert 0<small and large*2<P[1]-P[0]
    assert all(0<right.s[i]<right.n[i] for i in C)
    total=[sum(right.n[i]-right.s[i] for i in C),sum(right.s[i] for i in C)]
    tests={}
    for tag,bl in [('inside','45.04'),('lower','45.28'),('upper','44.65')]:
        (y,y2),(v,v2)=estimate(L,R,const(F(bl)),const(br))
        assert (y,v)==(y2,v2) and P[0]<y<P[1]
        assert V[0]+large**2<v<V[1]-large**2
        counts=[0,0]
        for i,a in C.items():
            m,n=right.s[i],right.n[i]
            for old,d,N in ((0,1,n-m),(1,-1,m)):
                e=y+d*a
                assert e not in P
                vn=v+a*a*F(d*(n-2*m-d),n-1)
                assert V[0]<vn<V[1]
                if not P[0]<e<P[1]:counts[old]+=N
        assert counts=={'inside':[0,0],'lower':[0,total[1]],'upper':[total[0],0]}[tag]
        if tag=='inside':assert min(y-P[0],P[1]-y)>4*large
        else:assert min(y-P[0],P[1]-y)<small
        print(tag,bl,float(y),sqrt(float(v)),counts)
        tests[tag]=dict(left=bl,effect=str(y),variance=str(v),visible=counts)
    return dict(fixed_right=str(br),counts=total,tests=tests,minimum=2,
                scope='fixed right; only include left choices whose variance has slack greater than max(c)^2')
if __name__=='__main__':main(visibility)
