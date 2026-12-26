"""Verify the four pairings, from the saved question order and the answer/vectors.
The optional independent run does not use the executor's output.
"""
import argparse,itertools,json
from pathlib import Path
import numpy as np
from check_reason import HERE,read,verify,data,load,EPS

def examine(rows,lookup,mapping,x,entries):
    scalar=x.ndim==3
    out={}
    if entries is not None:
        for item in entries:
            key=tuple(item[f] for f in ('style','which','lo','hi','ask'))
            assert key not in out
            out[key]=item
        assert len(out)==192
    m=np.zeros((2,8,2,3,2,6),dtype=bool)
    raw=[];margin=[];differences=[]
    for w,g,h,t,a in itertools.product(range(2),range(8),range(2),(-1,0,1),(1,2)):
        idx=sorted(mapping)[g]
        col=mapping[idx][h]
        def find(s):return lookup[(w,idx,s,t) if h==0 else (w,idx,t,s)]
        i,j=find(-1),find(1)
        # Swapping rank toggles bit 1, swapping industry toggles bit 0.
        order=np.array([col^3,col^2,col^1,col])
        vals=(x[j,a]-x[i,a])[order]
        if scalar:
            y=vals*(3-2*a)
            inter=None
            u=y
        else:
            y=np.einsum('ij,ij->i',vals,vals)
            # Difference between the two within-rank effects before taking a norm.
            v=(vals[3]-vals[2])-(vals[1]-vals[0])
            denom=float(y.sum())
            inter=float(v@v)/denom if denom>1.e-12 else 0.
            assert 0<=inter<=4+1.e-10
            raw.append(inter)
            u=y/denom if denom>1.e-12 else y*0
        cross=float((u[3]-u[2])-(u[1]-u[0]))
        gap=float(u[3]-max(u[:3]))
        best=gap>EPS and (not scalar or y[3]>EPS)
        extra=cross>EPS
        margin.append(gap)
        one=m[w,g,h,t+1,a-1]
        one[:]=best,extra,best and extra,gap>0 and (not scalar or y[3]>0),u[3]-u[0]>EPS,u[3]>EPS
        if entries is not None:
            item=out.pop((w,h,i,j,a))
            assert np.allclose(y,item['four'],rtol=1.e-9,atol=1.e-11),(i,j,a,y,item)
            if scalar:assert item['raw_interaction'] is None
            else:assert abs(inter-item['raw_interaction'])<1.e-9
            for tag,ref in (('best',best),('extra',extra)):
                if bool(item[tag])!=ref:
                    differences.append([w,g,h,t,a,tag,bool(ref),float(gap),float(cross),float(y[3])])
    assert not out
    r={}
    for v,name in enumerate(['best','extra','both','strict_only','versus_other','any']):
        single=m[...,v]
        u=single.all(axis=(3,4))
        r[name]=dict(each=single.sum(axis=(1,2,3,4)).tolist(),positions=u.sum(axis=1).tolist(),
                     style=u.sum(axis=(1,2)).tolist(),two_positions=u.all(axis=2).sum(axis=1).tolist(),
                     all=int(u.all(axis=(0,2)).sum()),by_group=u.astype(int).tolist())
    def quant(s):return np.quantile(s,[0,.25,.5,.75,1]).tolist() if s else []
    r.update(raw_quartiles=quant(raw),gap_quartiles=quant(margin),flag_disagreements=differences)
    return r

def main(independent=False):
    verify('交叉前封存.json');verify('执行封存.json')
    if not independent:
        verify('交叉封存.json')
        rec=read(HERE/'交叉/cross.json')
        assert set(rec)==set(('dec','qwen','bloom','smol'))
    rows,lookup,mapping,*_=data()
    result={}
    for k in ('dec','qwen','bloom','smol'):
        z,vs,info=load(k,rows)
        vs['answer']=z
        if not independent:assert set(vs)==set(rec[k])
        result[k]={}
        for l,a in vs.items():
            r=result[k][l]=examine(rows,lookup,mapping,a,None if independent else rec[k][l])
            print(k,l,*[(r[n]['each'],r[n]['style'],r[n]['all']) for n in ('best','extra','both')],
                  [round(x,6) for x in r['raw_quartiles'][::2]],len(r['flag_disagreements']))
        del vs,a
    return result
if __name__=='__main__':
    assert __debug__
    p=argparse.ArgumentParser()
    g=p.add_mutually_exclusive_group()
    g.add_argument('--independent',action='store_true')
    g.add_argument('--out',type=Path)
    g.add_argument('--check',type=Path)
    a=p.parse_args();o=main(a.independent)
    if a.out:
        with a.out.open('x',encoding='utf8') as f:json.dump(o,f,ensure_ascii=False,indent=1,allow_nan=False)
    if a.check:assert o==read(a.check)
