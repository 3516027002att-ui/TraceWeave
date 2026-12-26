"""Exact bounds for one mistaken role when unnamed companion columns are free."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from itertools import product
from math import isqrt
from edu_math import F, inv, dot, trans, mean, load, sha, ROOT, fetch_verified, execute
from edu_scores import get, load_rows

N = 10**18

def bounds(x):
    assert x >= 0
    i = isqrt((x.numerator * N**2)//x.denominator)
    assert i*i <= x*N*N < (i+1)**2
    return F(i,N), F(i+1,N)

def raw10(x):
    return round(float(x),10)

def show(pair):
    lo, hi = pair
    assert 0 <= hi-lo < F(1,10**13)
    # Common displayed bins only. Strict outward endpoints at 10 decimal places.
    k = 10**10
    return [(lo*k).__floor__()/k, (hi*k).__ceil__()/k]

def mv(a,b):
    return [dot(r,b) for r in a]

def diff(a,b):
    return [x-y for x,y in zip(a,b,strict=True)]

def plus(a,b,t):
    return [x+t*y for x,y in zip(a,b,strict=True)]

def without(a,j):
    return a[:j]+a[j+1:]

def run():
    reference = load('回归角色复核.json')
    with fetch_verified('d05') as zf:
        classes,_ = get(zf)
    data,_ = load_rows(classes)
    rows=[r['values'] for key in ('experiment_post','control_post') for r in data[key]]
    n=len(rows)
    assert n==70 and all(mean(row[:4])==row[4] for row in rows)
    def center(v):
        avg=mean(v)
        return [x-avg for x in v]
    vals=[center(v) for v in trans(rows)]
    y=vals[5]
    X=vals[:4]
    G=[[dot(u,v)/n for u in X] for v in X]
    cross=[dot(u,y)/n for u in X]
    det,H=inv(G)
    assert det>0
    p=mv(H,cross)
    e=[[F(i==j) for j in range(4)] for i in range(4)]
    z=[F(1,4)]*4
    def ip(u,v):
        return dot(u,mv(G,v))
    def sq(u):
        return ip(u,u)
    def project(x,cols):
        den,gi=inv([[ip(u,v) for v in cols] for u in cols])
        assert den>0
        return mv(trans(cols),mv(gi,[ip(x,v) for v in cols]))
    d=[diff(p,project(p,without(e,i))) for i in range(4)]
    for j,t in enumerate(d):
        assert ip(t,p)==sq(t)>0
        assert ip(t,z)==F(reference['effects'][j]['d_cov'][4])
        assert all(ip(t,v)==0 for v in without(e,j))
    out=[]
    corners=[]
    for j in range(3):
        other=[i for i in range(3) if i!=j]
        old=reference['effects'][j]
        estimates={}
        for keep in ([],[other[0]],[other[1]],other):
            anchors=[z]+[e[i] for i in keep]
            r=diff(p,project(p,anchors))
            dist2=sq(diff(d[j],r))
            if len(anchors)==3:
                low,high=bounds(dist2)
                assert abs(float(low)-old['replacement_rms'])<1e-10
            else:
                a=[x/2 for x in r]
                f=project(d[j],anchors)
                b=diff(diff(d[j],f),a)
                R2,C2=sq(a),sq(b)
                assert R2>0 and C2>0 and all(ip(a,x)==ip(b,x)==0 for x in anchors)
                assert C2==R2+ip(f,diff(p,f))
                qlo,qhi=bounds(R2*C2)
                base=sq(f)+R2+C2
                low=bounds(base-2*qhi)[0]
                high=bounds(base-2*qlo)[1]
                assert low**2>=sq(f) and high**2<=dist2
                # R/C is the sole irrational scalar in the closest normal.
                if not keep:
                    assert abs(float(bounds(sq(f))[0])-old['necessary_rms_to_permit_total'])<1e-10
                    corners.append([plus(a,b,t) for t in bounds(R2/C2)])
            estimates[tuple(keep)]=(low,high)
        for k in other:
            assert estimates[()][1] <= estimates[(k,)][0] <= estimates[(k,)][1] <= estimates[tuple(other)][0]
        out.append(dict(drop=j+1,original_lower_bound=old['necessary_rms_to_permit_total'],
                        cases=[dict(fixed=[i+1 for i in ids],sharp_rms=show(pair))
                               for ids,pair in estimates.items()]))
    # The determinant is affine in each of the three factors separately.
    extrema=[inv(list(v)+[d[3]])[0] for v in product(*corners)]
    assert min(extrema)>0 or max(extrema)<0
    # A rational basis near the joint optimum. Refit, independently of the distance formula.
    normals=[[mean(list(t)) for t in zip(*ends,strict=True)] for ends in corners]+[d[3]]
    det2,duals=inv([mv(G,v) for v in normals])
    assert det2 and all(ip(z,h)==0 for h in normals[:3]) and ip(z,d[3])
    alternatives=trans(duals)[:3]+[z]
    assert project(p,alternatives)==p
    actual=[]
    for j in range(4):
        observed=diff(p,project(p,without(alternatives,j)))
        assert ip(observed,p)==sq(observed)
        delta=sq(diff(observed,d[j]))
        if j<3:
            lo,hi=map(lambda x:F(str(x)),out[j]['cases'][0]['sharp_rms'])
            assert lo*lo<delta<hi*hi
        else:
            assert not delta
        actual.append(raw10(bounds(delta)[0]))
    print('one-based fixed positions, common fourth column = total')
    for row in out:print(row)
    print('det signed endpoints',float(min(extrema)),float(max(extrema)),'simultaneous RMS',actual)
    return dict(before=sha((ROOT/'换列偏差核验前.md').read_bytes()),n=n,
                positions=reference['labels'][:4],fourth='total',one_based=True,distances=out,
                determinant_interval=show((min(extrema),max(extrema))),joint_refit_rms=actual,
                signs_certified=True,basis='original four centered columns',measure='English score RMS')
if __name__=='__main__':
    execute('换列偏差复核.json',run)
