"""Verify positive-weight counts, capacity certificates and rounded bandwidth ranges."""
from rd_common import *
def audit():
    for n in ('软件前','软件封存','断点计数前','断点计数封存'):
        verify(n+'.json')
    code={}
    checks={'rdrobust.R':['ind_r = x>=c','ind_h_r <- w_h_r> 0','N_h_r <- sum(ind_h_r)','Eff. Number of Obs.'],
            'rdrobust.py':['less_c = x<c','X_r = x[np.invert(less_c)]','ind_h_r = w_h_r> 0','N_h_r = np.sum(ind_h_r)'],
            'rdrobust.ado':['ind_r = selectindex(X:>=','ind_h_r = selectindex(w_h_r:> 0)','N_h_r = length(ind_h_r)','Eff. Number of obs']}
    for item in read('软件/info.json')['files']:
        name=item['filename']
        assert item['sha256']==digest('软件/'+name)
        lines=(HERE/'软件'/name).read_text('utf8').splitlines()
        code[name]=[next(j for j,v in enumerate(lines,1) if token in v) for token in checks[name]]
    assert len(code)==3
    z=read('断点计数/counts.json')
    d=data()
    k=d.Alcohol1.to_numpy(dtype=int)
    n=len(k)
    assert n==z['n']==z['equal']
    cutoff=80
    cap=int(np.sum((k>=cutoff)&(k<150)))
    big=int(np.sum(k>=150))
    assert (cap,big)==(z['capacity'],z['above'])
    rec=d.recidivism.to_numpy(dtype=int)
    k2=d.Alcohol2.to_numpy(dtype=int)
    trace=np.bincount(rec*2+(k2>=80)).reshape(2,2)
    assert trace.tolist()==z['cross']
    table=tables()[2]
    assert [a[0] for a in table[3:]]==['Bandwidth (left)','Bandwidth (right)','Effective observations (left)','Effective observations (right)']
    result=dict(code=code,counts=z,total_right=cap+big)
    for side,name in enumerate(['left','right']):
        ar=np.sort(k[k<cutoff])[::-1] if not side else np.sort(k[k>=cutoff])
        details=[]
        for j in (1,2,3):
            h=round(float(table[3+side][j])*1000)
            nf=int(table[5+side][j])
            cur=int(ar[nf-1]); nxt=int(ar[nf])
            assert cur!=nxt
            row=[nf,cur,nxt,nf-int(np.sum(ar==cur)),nf,nf+int(np.sum(ar==nxt)),int(np.sum(ar[:nf]>=150))]
            assert row==z[name][j-1]
            left,right=abs(cur-cutoff),abs(nxt-cutoff)
            # For triangular weights, h exceeds the farthest included distance.
            # H rounded to the printed grid is compared by open intervals here.
            lo=max(left,h-.5)
            hi=min(right,h+.5)
            assert lo<hi
            low=max(0,nf-cap) if side else 0
            high=min(nf,big) if side else 0
            assert low==row[-1]
            strict=int(((abs(ar-cutoff))<h).sum())
            closed=int(((abs(ar-cutoff))<=h).sum())
            details.append(dict(printed_h=h,threshold_units='0.001',band_interior=[lo,hi],
                         exact_h_strict=strict,exact_h_closed=closed,printed_n=nf,
                         any_subset_bounds=[low,high],prefix_high=row[-1]))
        result[name]=details
        print(name,[(t['printed_n'],t['band_interior'],t['any_subset_bounds']) for t in details])
    print(cap,big,trace.tolist(),code)
    return result
if __name__=='__main__':main(audit)
