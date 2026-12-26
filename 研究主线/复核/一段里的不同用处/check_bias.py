"""Reconstruct shifts analytically from independently checked capacities and witness assignments."""
import json,math,sys
from pathlib import Path
from collections import Counter
import numpy as np
T=1e-8
ROOT=Path(__file__).resolve().parent
def get(s):return json.loads((ROOT/s).read_bytes())
def main():
    sys.path.insert(0,str(ROOT.parent/'隐去图表编号'))
    from structure import verify
    for k in ('共同偏好复算前','共同偏好复算封存'):verify(ROOT/(k+'.json'))
    base=get('留空续/absent.json')
    data=get('共同偏好复算/bias.json')
    new={tuple(r[:6]):np.asarray(r[6:])for r in data}
    assert len(new)==len(data)
    rows=[];err=0.;witnesses=[];checks=0
    with np.load(ROOT/'相同输入/fixed.npz')as z:
        for doc,methods in base.items():
            for k,items in methods.items():
                S=z[doc+'_'+k]
                for r in items:
                    i,p,a,idx=[r[x]for x in ('i','p','a','sites')]
                    alt=r['alternatives'];opt=next(t for t in alt if t['b']==a)
                    margins=[]
                    for t in alt:
                        b=t['b']
                        if a==b:continue
                        key=(doc,p,i,k[2:],a,b)
                        cand=new.pop(key)
                        delta=S[:,a]-S[:,b]
                        e=opt['U']-t['U'];d=delta[i]
                        assert abs(t['e']-e)<1e-12 and abs(t['d']-d)<1e-12
                        shift=np.array([0.,delta.mean(),delta[idx].mean()])
                        expected=np.stack([d-shift,e+shift,np.full(3,d+e)],1)
                        assert np.isfinite(cand).all() and cand.shape==(3,3)
                        err=max(err,float(np.max(abs(expected-cand))));checks+=1
                        if len(idx)==2:assert abs(cand[2,0]-cand[2,1])<1e-12
                        donor=next(q for q,c in zip(idx,opt['seq'],strict=True) if c==b)
                        v=float(e+delta[donor])
                        assert donor!=i and v<=1e-12
                        witnesses.append([*key,donor,v])
                        margins.append(cand)
                    m=np.min(margins,axis=0)
                    pat=[''.join('1'if x>T else '0' for x in line) for line in m]
                    assert len(set(x[2]for x in pat))==1
                    rows.append(dict(doc=doc,p=p,i=i,method=k[2:],a=a,n=len(idx),pat=pat,values=m.tolist()))
    assert not new and err<1e-12
    test='h4 h5 h7 i4 i5 i7 t5 t6'.split()
    subsets={'develop':set(base)-set(test),'held':set(test),'five':set(test)-{'h5','i7','t5'},'all':set(base)}
    totals={}
    for name,docs in subsets.items():
        totals[name]={}
        for method in ('T','Tqwen0','Tqwen12'):
            group=[r for r in rows if r['doc']in docs and r['method']==method]
            changes=lambda i:sum(len({p[i]for p in r['pat']})>1 for r in group)
            totals[name][method]=dict(n=len(group),docs=len({r['doc']for r in group}),
                change=[changes(i)for i in range(3)],any=sum(len(set(r['pat']))>1 for r in group),
                original_to_other=[sum(r['pat'][0]!=r['pat'][j] for r in group) for j in (1,2)],
                patterns=[Counter(r['pat'][j]for r in group)for j in range(3)])
    out=dict(n=checks,err=err,totals=totals,rows=rows,donors=witnesses)
    path=ROOT/'共同偏好核对.json'
    if path.exists():assert get(path.name)==out
    else:
        with path.open('x',encoding='utf8')as f:json.dump(out,f,ensure_ascii=False,indent=1)
    print(checks,err,len(rows))
    for g,t in totals.items():print(g,[(m,y['n'],y['change'],y['any'])for m,y in t.items()])
    print(next((r for r in rows if r['doc'] in test and len(set(r['pat']))>1),None))
if __name__=='__main__':
    assert __debug__
    main()
