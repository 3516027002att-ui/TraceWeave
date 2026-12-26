"""Evaluate only the named comparisons. The identity of the numerator is checked separately."""
from evidence import verify_sources,manuscript,D,re,HERE,load
from collect import write,sys
from fractions import Fraction as F
from itertools import combinations
from decimal import getcontext
getcontext().prec=44
h=F(1,2000)
s=F(1,20000)
def fx(x):return format(float(x),'.10f')
def at(d,c):
    vals=[F(d[str(j)][c].strip('*%'))for j in (3,6,8,9,11)]
    a,b,p,l,q=vals
    assert p+q==100
    return a,b,p/100,l
def region(abpl):
    # x = log mean difference, y = endowment. Half-planes ax+by<=c.
    x,y,p,z=abpl
    assert abs(x)>h
    sign=1 if x>0 else -1
    edges=[(1,0,x+h),(-1,0,-x+h),(0,1,y+h),(0,-1,-y+h),(1,-1,z+h),(-1,1,-z+h),
       ((p-s)*sign,-sign,F(0)),(-(p+s)*sign,sign,F(0))]
    pts=set()
    for (a,b,c),(d,e,f) in combinations(edges,2):
        det=a*e-b*d
        if not det:continue
        i,j=(c*e-b*f)/det,(a*f-c*d)/det
        if all(r*i+t*j<=u for r,t,u in edges):pts.add((i,j))
    if len(pts)<3:raise ValueError(abpl,pts)
    lo=min(y for x,y in pts);hi=max(y for x,y in pts)
    assert lo<hi
    def point(k):
        low=[];high=[]
        for a,b,c in edges:
            if a==0:assert b*k<c
            elif a>0:high.append((c-b*k)/a)
            else:low.append((c-b*k)/a)
        assert max(low)<min(high)
        x0=(max(low)+min(high))/2
        assert all(a*x0+b*k<c for a,b,c in edges)
        assert abs(x0-x)<h and abs(k-y)<h and abs(x0-k-z)<h and abs(k/x0-p)<s
        return [str(v)for v in (x0,k,x0-k,k/x0)]
    return lo,hi,point
def percent(a):
    x=D(a.numerator)/D(a.denominator)
    wiggle=D('0.0005')
    out={}
    for key,f in [('over_F',lambda z:100*(z.exp()-1)),('over_M',lambda z:100*(1-(-z).exp()))]:
        vals=[f(x+w)for w in (-wiggle,D(0),wiggle)]
        assert vals[0]<vals[1]<vals[2]
        out[key]=[format(v,'.7f')for v in vals]
    return out
def compare_column(v,j):
    a,b,p,z=at(v['table4'],j)
    X,Y,P,Z=at(v['s8'],j)
    low,high,one=region((a,b,p,z));l2,h2,two=region((X,Y,P,Z))
    L=max(low,l2);H=min(high,h2)
    result=dict(country=v['table4']['1'][(j+1)//2],scope=v['table4']['2'][j],
      base=percent(a),adjust=percent(X),endowment_base=[fx(low),fx(high)],endowment_adjusted=[fx(l2),fx(h2)],
      same_possible=L<H,common=None,distinct=[one((low+high)/2),two((2*l2+h2)/3)])
    if result['distinct'][0][1]==result['distinct'][1][1]:result['distinct'][1]=two((l2+2*h2)/3)
    assert result['distinct'][0][1]!=result['distinct'][1][1]
    if L<H:result['common']=[one((L+H)/2),two((L+H)/2)]
    return result
def compare():
    verify_sources()
    v=manuscript()
    rows=[compare_column(v,j) for j in range(1,7)]
    for r,num in zip(rows,(44,46,12,46,77,40)):
        assert all(round(D(x))==num for x in r['base']['over_F'])
        assert all(round(D(x))!=num for x in r['base']['over_M'])
        r['P27']=num
    nr=rows[4];nu=rows[5]
    assert all(round(D(x))==43 for x in nr['adjust']['over_F'])
    assert all(round(D(x))==44 for x in nr['base']['over_M'])
    assert D(nr['base']['over_F'][0])>D(nr['adjust']['over_F'][2])
    assert D(nu['base']['over_F'][2])<D(nu['adjust']['over_F'][0])
    # Published WPS 6809, PDF page 9. The 2015 journal is a different edition.
    males=D(454075);females=D(293688)
    gapM=100*(males-females)/males
    gapF=100*(males-females)/females
    assert round(gapM)==35 and round(gapF)==55
    assert D(nr['adjust']['over_M'][2])<D('34.5')<gapM<D('35.5')<D(nr['base']['over_M'][0])
    assert D(nr['adjust']['over_F'][2])<gapF<D(nr['base']['over_F'][0])
    # Conditional claim. North plot averages do not directly measure national hourly earnings.
    agri=dict(den_m=str(gapM),den_f=str(gapF),observations=[454075,293688],
        context='WPS6809, North only, value of harvest per hectare. Not log hourly wages.')
    return dict(sources=v,comparison=rows,agri=agri)
if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in (['--make'],['--check'])
    r=compare()
    if sys.argv[1]=='--make':write(HERE/'同一分母.json',r)
    assert r==load(HERE/'同一分母.json')
    for x in r['comparison']:print(x['country'],x['scope'],x['same_possible'],x['endowment_base'],x['endowment_adjusted'])
    print(r['agri'])
