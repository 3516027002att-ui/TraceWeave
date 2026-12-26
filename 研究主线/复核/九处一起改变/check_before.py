"""Recompute grouped score tests from geometry, recorded probabilities and integer-weighted matchings."""
from pathlib import Path
import sys,json,itertools
import numpy as np
from functools import lru_cache
from collections import Counter
HERE=Path(__file__).resolve().parent
def get(p):return json.loads((HERE/(p+'.json')).read_bytes())
def check(key,v,table,old):
    model,e,b,w=key.split(':')
    z=np.array(table['L'])
    x=(z[:,:,2]-z[:,:,0])*(-1)**int(b)
    assert x.shape==(12,9)and np.array_equal(x,table['p']['S'])
    loc=list(range(9))if e=='0'else [4,0,6,1,8,3,7,5,2]
    A=np.zeros((12,9),int)
    for j,t in enumerate(loc):
        h,r=divmod(t,3)
        for g,a in enumerate((h,r,(h+r)%3,(h-r)%3)):A[g*3+a,j]=1
    c=x.T@A
    B=(c-x.sum(0)[:,None]/3)/3
    assert np.max(abs(B-table['p']['B']))<1e-10
    # All 9! assignments are unnecessary. A subset recursion operates on integer edge weights.
    d=np.zeros((9,9),int); first=None;n=0
    def best(M):
        a=M.tolist()
        @lru_cache(None)
        def dp(mask):
            if not mask:return 0
            i=9-mask.bit_count()
            return max(a[i][j]+dp(mask^(1<<j))for j in range(9)if mask>>j&1)
        return dp(511)
    # Verify every distinct level by updating row counts as observations are removed.
    ix=np.argsort(x.ravel(),kind='stable')
    d.fill(4);idx=0;safe=np.ones(9,bool)
    for t,diag,high in v['thresholds']:
        assert x.flat[ix[idx]]==t
        while idx<len(ix)and x.flat[ix[idx]]==t:
            h,q=divmod(int(ix[idx]),9);idx+=1
            d[q]-=A[h]
        assert diag==np.trace(d)and high==best(d)
        n+=1
        safe&=np.diag(d)==d.max(axis=1)
        if high>diag and first is None:
            r=v['first'];p=r['perm'];assert sorted(p)==list(range(9))and r['t']==t
            assert high==d[np.arange(9),p].sum()
            gap=float(c.trace()-c[np.arange(9),p].sum())
            step=int(max(0,gap)/(high-diag))+1
            revised=(x+step*(x>t)).T@A
            assert revised[np.arange(9),p].sum()>revised.trace()
            first=dict(t=t,perm=p,high=high,diag=diag,gap=gap,jump=step)
    assert np.all(x.ravel()[ix[idx:]]==x.max())and n==len(np.unique(x))-1
    assert (first is None)==(v['first']is None)
    # Independent proof of the row criterion via sorted componentwise comparisons.
    a=np.stack([np.sort(x[A[:,j].astype(bool)],axis=0).T for j in range(9)],axis=1)
    cert=np.all(a[np.arange(9),np.arange(9)][:,None,:]>=a,axis=(1,2))
    assert np.array_equal(cert,safe)and v['row']==safe.tolist()
    return dict(n=n,own=old['optimal'],pre=old['optimal']and first is None,post=old['common'],row=int(safe.sum()),
                stable=bool(safe.all()and old['optimal']),restored_top=old['top'],witness=first)
def main():
    sys.path.insert(0,str(HERE.parent/'隐去图表编号'))
    from structure import verify
    for f in ('合并前顺序前','合并前顺序封存'):verify(HERE/(f+'.json'))
    v=get('合并前顺序/before');raw=get('合改计分/result');old=get('配对顺序核对')['rows']
    assert sorted(v)==sorted(old)and len(v)==32
    out={}
    for k in sorted(v):
        m,e,b,w=k.split(':')
        out[k]=check(k,v[k],raw[m][e][b][w],old[k])
    stats={}
    for m in raw:
        s=[r for k,r in out.items()if k.split(':')[0]==m]
        stats[m]={x:sum(r[x]for r in s)for x in ('n','own','pre','post','row','stable','restored_top')}
    print(stats)
    print(next((r for k,r in out.items()if k.startswith('qwen:')and not r['pre']),None))
    p=HERE/'合并前核对.json';ans=dict(summary=stats,rows=out)
    if p.exists():assert get(p.stem)==ans
    else:
        with p.open('x',encoding='utf-8')as f:json.dump(ans,f,ensure_ascii=False,indent=1)
if __name__=='__main__':
    assert __debug__
    main()
