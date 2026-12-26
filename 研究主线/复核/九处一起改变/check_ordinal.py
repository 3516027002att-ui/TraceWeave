"""Independently verify max counts by minimum covers and every forced-off-diagonal gap by exact subset DP."""
import json,math,sys
from functools import lru_cache
from collections import Counter
from pathlib import Path
from fractions import Fraction
HERE=Path(__file__).resolve().parent
def get(name):return json.loads((HERE/(name+'.json')).read_bytes())
def work(mat,claim,fix,old):
    n=len(mat);assert n==9
    m=[[Fraction(t)for t in r] for r in mat]
    rows=range(n);bits=range(1<<n)
    diag=sum(m[i][i]for i in rows)
    def gap(p):return diag-sum(m[i][a]for i,a in enumerate(p))
    @lru_cache(None)
    def rec(mask,off):
        if not mask:return 0
        i=n-mask.bit_count()
        drop=off==n or off==i
        scores=[m[i][j]+rec(mask^(1<<j),off) for j in rows if mask>>j&1 and not (drop and i==j)]
        return max(scores,default=-math.inf)
    def best(off):return rec(511,off)
    old_gap=diag-best(n);assert abs(old_gap-claim['gap'])<1e-11
    assert len(fix['perms'])==len(fix['values'])==n
    for i,p in enumerate(fix['perms']):
        val=best(i)
        assert sorted(p)==list(rows) and p[i]!=i and abs(val-fix['values'][i])<1e-11 and diag-gap(p)==val
    margin=diag-max(best(i)for i in rows)
    assert abs(margin-fix['gap'])<1e-11
    assert abs(min(0,margin)+old['forced']['identity_gap'])<1e-11 and old['forced']['n']==1
    assert (margin>0)==(old['forced']['correct']==9)
    levels=sorted(set(sum(mat,[])))[:-1]
    top=sum(all(i==j or mat[i][i]-mat[i][j]>1e-8 for j in rows)for i in rows)
    assert top==claim['top']
    first=None;counts=[]
    for t,(s,c,h)in zip(levels,claim['thresholds'],strict=True):
        # If a subset A of rows is not taken in a cover, all their neighbors must be taken.
        # Min cover size equals max matching cardinality. Extend partial matches by unused columns.
        assert s==t and c==sum(r[i]>s for i,r in enumerate(mat))
        cols=[sum(1<<j for j,z in enumerate(row)if z>s)for row in mat]
        union=[0]*512
        for b in range(1,512):
            edge=b&-b;union[b]=union[b-edge]|cols[edge.bit_length()-1]
        assert h==min(n-b.bit_count()+union[b].bit_count()for b in bits)
        if first is None and h>c:
            p=claim['first']['perm'];assert sorted(p)==list(rows)and s==claim['first']['t']
            assert h==sum(mat[i][j]>s for i,j in enumerate(p))
            step=math.floor(max(0,gap(p))/(h-c))+1
            assert gap(p)<(h-c)*step
            first=dict(threshold=s,own=c,other=h,perm=p,gap=float(gap(p)),jump=step)
    assert (first is None)==(claim['first']is None)
    return dict(gap=float(margin),old_deranged=float(old_gap),top=top,n=len(levels),optimal=margin>0,
                row_all=top==9,common=first is None and margin>0,flip=first)
def run():
    sys.path.insert(0,str(HERE.parent/'隐去图表编号'))
    from structure import verify
    for f in ('配对顺序检验前','配对顺序检验封存','配对间距订正前','配对间距订正封存'):verify(HERE/(f+'.json'))
    old=get('合改逐项核对');data=get('合改计分/result');claim=get('配对顺序检验/ordinal');fix=get('配对间距订正/fixed')
    assert set(claim)==set(fix)and len(fix)==32
    out={};summ={}
    for key in sorted(claim):
        k,e,b,w=key.split(':')
        r=work(data[k][e][b][w]['p']['B'],claim[key],fix[key],old[k][e+b+w])
        out[key]=r
    for k in data:
        g=[v for name,v in out.items() if name.split(':')[0]==k]
        assert len(g)==8
        summ[k]={t:sum(v[t]for v in g)for t in ('n','optimal','common','row_all')}
    res=dict(summary=summ,changed=sum(abs(x['gap']-x['old_deranged'])>1e-10 for x in out.values()),rows=out)
    print(summ,res['changed'])
    print(out['bloom:0:0:0'])
    target=HERE/'配对顺序核对.json'
    if target.exists():assert get(target.stem)==res
    else:
        with target.open('x',encoding='utf-8')as f:json.dump(res,f,ensure_ascii=False,indent=1)
if __name__=='__main__':
    assert __debug__
    run()
