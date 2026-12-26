"""Exact certificates for alternative row sensitivities in a fixed-design family.

Never re-estimate a software bandwidth or use observed outcomes to set
the comparison target. Fold integer measurements first, then solve by minors.
"""
from check_influence import *
from itertools import permutations
from functools import lru_cache
def poly(x,p):
    return [x**j for j in range(p+1)]
def det(a):
    if len(a)==1:return a[0][0]
    return sum((-1)**k*v*det([row[:k]+row[k+1:] for row in a[1:]]) for k,v in enumerate(a[0]))
def adjrow(a,j):
    return [(-1)**(j+i)*det([r[:j]+r[j+1:] for k,r in enumerate(a) if k!=i]) for i in range(len(a))]
def dot(x,y):
    return sum(u*v for u,v in zip(x,y,strict=True))
def weighted(cf,k):
    return dot(cf,poly(k,len(cf)-1))
class Side:
    def __init__(self,df,right):
        x=df.Alcohol1.to_numpy(dtype=int)-80
        y=df.recidivism.to_numpy(dtype=int)
        j=x>=0 if right else x<0
        vals=np.abs(x[j])
        self.n=np.bincount(vals).astype(int).tolist()
        self.s=[int(t) for t in np.bincount(vals,weights=y[j])]
        self.h=F(347 if right else 129,4)
        self.cums=[]
        for arr in (self.n,self.s):
            vs=[[0]*8]
            for i,c in enumerate(arr):
                vs.append([a+c*i**t for t,a in enumerate(vs[-1])])
            self.cums.append(vs)
        num,den,cf,xx=self.parts(self.h,2)
        self.a=F(num,den)
        self.L=F(dot(cf,xx[3:6]),den)
        self.coef=[F(t,den) for t in cf]
    def parts(self,b,p):
        # Common denominator of all kernel weights cancels out in the fit.
        b=F(b);j=min(int(b)+1,len(self.n))
        xs,ys=[[b.numerator*m[t]-b.denominator*m[t+1] for t in range(7)]
               for m in [v[j] for v in self.cums]]
        G=[xs[i:i+p+1] for i in range(p+1)]
        d=det(G)
        assert d>0
        c=adjrow(G,0 if p==2 else p)
        return dot(c,ys[:p+1]),d,c,xs
    def ordinary(self,k):
        return max(self.h.numerator-self.h.denominator*k,0)*weighted(self.coef,k)
    def coeff(self,b,k):
        b=F(b)
        y,d,c,_=self.parts(b,3)
        return self.ordinary(k)-self.L*F(max(b.numerator-b.denominator*k,0)*weighted(c,k),d)
    def value(self,b):
        y,d,c,_=self.parts(b,3)
        return self.a-self.L*F(y,d)
    def ratio_corners(self,lo,hi):
        # Both determinants are degree <= 4 on any one band. The common
        # multiplier introduced by integral weights must be removed.
        assert int(lo)==int(hi) or (int(lo)+1==hi)
        pts=[lo+(hi-lo)*F(i,4) for i in range(5)]
        pairs=[]
        for b in pts:
            y,d,_,_=self.parts(b,3)
            factor=F(1,F(b).denominator**4)
            pairs.append((factor*(self.a*d-self.L*y),factor*d))
        V=[[comb(4,j)*i**j*(4-i)**(4-j) for j in range(5)] for i in range(5)]
        den=det(V)
        corners=[]
        for j in range(5):
            c=adjrow(V,j)
            a=dot(c,[p[0] for p in pairs])
            d=dot(c,[p[1] for p in pairs])
            assert d*den>0
            corners.append(a/d)
        assert corners[0]==self.value(lo) and corners[-1]==self.value(hi)
        return min(corners),max(corners)
def audit():
    for tag in ('合用前','共用封存'):verify(tag+'.json')
    claim=read('共用/aggregate.json')
    df=data()
    L,R=Side(df,False),Side(df,True)
    report={}
    for label,side in [('left',L),('right',R)]:
        entries=claim[label]
        vs=[float(side.value(b)) for b in range(5,401)]
        assert len(vs)==396
        err=max(abs(x-y) for x,y in zip(vs,entries['values'],strict=True))
        np.testing.assert_allclose([float(side.a),float(side.L),*vs],[entries['a'],entries['L'],*entries['values']],rtol=1e-8,atol=5.e-10)
        if label=='left':
            for func in (min,max):
                np.testing.assert_allclose(entries[func.__name__],[vs.index(func(vs))+5,func(vs)],rtol=1e-8,atol=5.e-10)
        report[label]=dict(a=str(side.a),L=str(side.L),maxerr=err,
                            extrema=[[vs.index(fn(vs))+5,fn(vs)] for fn in (min,max)])
    bands=[(20,150),(5,400)]
    for low,high in tuple(bands):
        q=[(L.value(b),b) for b in range(low,high+1)]
        bands.append((min(q)[1],max(q)[1]))
    bands=list(dict.fromkeys(bands))
    report['bands']={str(t):[float(L.value(b)) for b in t] for t in bands}
    delta=F(-177,10000)
    total=[]
    for k,proposal in zip(range(70,87),claim['roots'],strict=True):
        lo=F(70);hi=F(72 if k<72 else 87)
        assert R.coeff(lo,k)>0 and R.coeff(hi,k)<0
        for j in range(36):
            mid=(lo+hi)/2
            v=R.coeff(mid,k)
            if v>0:lo=mid
            elif v<0:hi=mid
            else:lo=hi=mid;break
        assert R.coeff(lo,k)>=0 and R.coeff(hi,k)<=0
        v,w=R.ratio_corners(lo,hi)
        j,b,u,z,y=proposal
        assert k==j and abs(b-float(lo))<1e-5 and abs(u)<1.e-11
        assert abs(float(v)-z)<1e-8 and abs(float(w-delta)-y)<1e-8
        valid=[pair for pair in bands if min(map(L.value,pair))<v-delta and max(map(L.value,pair))>w-delta]
        total.append(dict(t=k,b=crt([lo,hi]),right=crt([v,w]),required_left=crt([v-delta,w-delta]),bracket=valid))
    report['roots']=total
    report['certified']=sum(bool(x['bracket']) for x in total)
    print(report['bands'],report['certified'])
    print('range',min(float(F(x['required_left'][0])) for x in total),max(float(F(x['required_left'][1])) for x in total))
    print('left endpoint matches',[(t,[q['t'] for q in total if t not in q['bracket']]) for t in bands])
    return report
if __name__=='__main__':main(audit)
