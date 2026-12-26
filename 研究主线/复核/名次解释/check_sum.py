"""An independent reconstruction of each candidate score via orthogonal sign contrasts."""
import json, argparse,itertools
import numpy as np
from pathlib import Path
from check_reason import HERE,verify,read,data,EPS
from blind import build
W=np.array([[1,1,1,1],[1,1,-1,-1],[1,-1,1,-1],[1,-1,-1,1]],float)
def summary(x):
    # [style,content,nuisance,ask]
    a=x.all(axis=(2,3))
    return dict(count=int(x.sum()),per_question=x.sum(axis=(0,1,2)).tolist(),
        by_style=x.sum(axis=(1,2,3)).tolist(),strict=a.sum(axis=1).tolist(),
        common=int(a.all(axis=0).sum()),details=a.astype(int).tolist())
def pick(y):
    v=sorted(y)
    return int(np.argmax(y)) if v[-1]-v[-2]>EPS else -1
def analyze():
    verify('合读前封存.json');verify('合读封存.json')
    rows,lookup,mapping,*_=data()
    src=read(HERE/'交叉/cross.json')
    x=build();assert x==(HERE/'合读输入.json').read_bytes()
    inp=json.loads(x)
    tab=read(HERE/'合读/decoded.json')
    assert len(tab)*2==len(inp)==3840
    # Rebuild anonymous arrangement -> target by comparing the raw entries and
    # their prompt addresses, including the pair condition of each recorded row.
    seen={}
    for (w,idx,p,q),i in lookup.items():seen[w,i]=(sorted(mapping).index(idx),idx,p,q)
    out={}
    allkeys=('L','N','rank','industry','pair','orientation','N_only','L_only')
    for k,layer in src.items():
        o=out[k]={}
        for l,events in layer.items():
            old={}
            for ev in events:
                w=ev['style'];g,u,p,q=seen[w,ev['lo']];h=ev['which'];c=q if h==0 else p
                j=mapping[u][h];x=ev['four']
                old[w,g,c,ev['ask'],h]=[x[y] for y in (3^j,2^j,1^j,j)]
            assert len(old)==192
            mask=np.zeros((2,8,3,2,len(allkeys)),bool)
            used=set()
            for t,e in enumerate(tab):
                if e['key']!=k+'.'+l:continue
                w=e['style'];g=[6,0,5,2,3,4,1,7].index(e['arr'])
                c=e['c'];a=e['ask'];j=mapping[sorted(mapping)[g]][0]
                assert (w,g,c,a) not in used
                used.add((w,g,c,a))
                y=np.array([old[w,g,c,a,h] for h in (0,1)])
                for h in (0,1):
                    rec=inp[2*t+h]
                    assert rec['h']==h and all(e[f]==rec[f] for f in ['key','style','arr','c','ask'])
                    assert rec['a']==y[h].tolist()
                s=np.abs(y).sum(); y=y/s if s>1.e-12 else y*0
                u,v=y@W/4
                z=(u+v*W[3])
                L=z@W; P=z[3]*W[3]; N=L-P; H=2*(N-N.mean())
                for key,val in zip(('L','P','N','H'),(L,P,N,H)):
                    assert np.allclose(val,e[key],atol=1e-11,rtol=1e-10),(k,l,key,val,e[key])
                assert [pick(L),pick(N),pick(P[:2])]==e['pick']
                yes=pick(L)==j;dec=pick(N)==j
                rank=N[j]-N[j^2]>EPS
                industry=N[j]-N[j^1]>EPS
                orient=L[j]-L[3-j]>EPS
                pair=P[j]-P[j^1]>EPS
                assert dec==(rank and industry)
                assert yes==(orient and L[j]-L[j^1]>EPS and L[j]-L[j^2]>EPS)
                assert not(dec and pair) or yes
                mask[w,g,c+1,a-1]=[yes,dec,rank,industry,pair,orient,dec and not yes,yes and not dec]
            assert len(used)==96
            o[l]={name:summary(mask[...,n]) for n,name in enumerate(allkeys)}
            print(k,l,[(name,o[l][name]['count'],o[l][name]['strict'],o[l][name]['common']) for name in ('L','N','pair','orientation')],o[l]['rank']['count'],o[l]['industry']['count'])
    return out
if __name__=='__main__':
    assert __debug__
    p=argparse.ArgumentParser()
    g=p.add_mutually_exclusive_group();g.add_argument('--out',type=Path);g.add_argument('--check',type=Path)
    a=p.parse_args();out=analyze()
    if a.out:
        with a.out.open('x',encoding='utf8') as f:json.dump(out,f,ensure_ascii=False,allow_nan=False,indent=1)
    if a.check:assert out==read(a.check)
