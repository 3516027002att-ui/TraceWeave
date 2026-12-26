"""Direct enumeration of ranks and ties. Global caption identity bounds by remaining-column DP."""
from check_scores_input import *
from functools import lru_cache
from collections import defaultdict
from itertools import product
from fractions import Fraction
GROUPS=dict(development=['t0','i0','h0'],held=['t1','t2','i2','i3'],short=['h1','h2'])
T,E,Q='text/T','qwen/Tm0','qwen/Tm12'
PRIMARY=[T,E,Q,'dec/Tm0','dec/Tm12','bloom/Tm0','bloom/Tm12','smol/Tm0','smol/Tm16']
def writenew(name,rows):
    p=Path(name)
    if p.exists():assert read(p)==rows,p
    else:
        with p.open('x',encoding='utf8')as f:json.dump(rows,f,ensure_ascii=False,allow_nan=False,indent=1)
@lru_cache(maxsize=4096)
def assign(matrix):
    n=len(matrix)
    if n==1:return matrix[0][0],matrix[0][0],Fraction(matrix[0][0])
    @lru_cache(None)
    def dp(left):
        if not left:return 0,0,Fraction()
        vals=[]
        r=n-len(left)
        for j in left:
            a,b,c=dp(left-{j});s=matrix[r][j]
            vals.append((a+s,b+s,c+s))
        return min(t[0]for t in vals),max(t[1]for t in vals),sum(t[2]for t in vals)/len(left)
    result=dp(frozenset(range(n)));dp.cache_clear()
    return result
def identity(f,selected,gold):
    blocks=defaultdict(list)
    for i,x in enumerate(f):blocks[x].append(i)
    ret=[0,0,0]
    for h in blocks.values():
        gain=tuple(tuple(sum((p,j)in gold for p,k in selected if k==i) for j in h) for i in h)
        ret=[u+v for u,v in zip(ret,assign(gain))]
    ret[-1]=float(ret[-1])
    return ret
def groups(g):
    d=defaultdict(set)
    for r,c in g:d[r].add(c)
    return dict(d)
def audit_row(name,mat,f,glist,output):
    pairs=list(product(range(24),range(len(f))))
    scores=sorted(pairs,key=lambda x:(-mat[x],x))
    g=set(glist)
    positions=[1+scores.index(e)for e in glist]
    assert positions==output['ranks'] and [list(k)for k in scores[:24]]==output['top'],name
    ap=sum(i/p for i,p in enumerate(sorted(positions),1))/len(g)
    assert abs(output['ap']-ap)<1e-13
    sets=groups(g)
    rows={i:[j for r,j in scores if r==i] for i in sets}
    assert output['conditional']==[sum(row[0] in sets[i]for i,row in rows.items()),
                                   sum(len(set(row[:3])&sets[i]) for i,row in rows.items())]
    eq=lambda e:{(r,f[j])for r,j in e}
    for k in (6,12,24):
        a=set(scores[:k]);c=output['cut'][str(k)]
        assert len(a&g)==c['hits']
        assert len([r for r,j in a if r not in sets])==c['no_ref']
        assert sum(all((r,j)in a for j in sets[r])for r in sets)==c['complete']
        assert c['classes']==[len(eq(a)&eq(g)),len(eq(a)),len(eq(g))]
        low=mat[scores[k-1]]
        fixed={e for e in scores if mat[e]>low}
        pool={e for e in scores if mat[e]==low}
        need=k-len(fixed);sure=len(fixed&g)
        bounds=[sure+max(need-len(pool-g),0),sure+min(need,len(pool&g)),sure+need*len(pool&g)/len(pool)]
        assert c['tie']==bounds,(name,bounds,c)
        assert np.allclose(c['identity'],identity(f,a,g),rtol=0,atol=2e-14)
def freecheck(key,data,g):
    p,f=data['p'],data['f'];r=read('独立阅读/'+key+'/result.json')
    assert isinstance(r,list)and len(r)<=12
    seen=set();review=[]
    for pos,item in enumerate(r,1):
        i,j=item['p'],item['f'];q,d=item['quote'],item['caption']
        assert set(item)=={'p','f','quote','caption','use'}
        valid=all(type(x)is int and 0<=x<len(v)for x,v in [(i,p),(j,f)])and (i,j)not in seen
        qok=bool(valid and 1<=len(q)<=180 and q in p[i])
        dok=bool(valid and 1<=len(d)<=180 and d in f[j])
        review.append(dict(rank=pos,p=i,f=j,valid=valid,quote=qok,caption=dok,gold=valid and (i,j)in g,
           strict=valid and qok and dok and (i,j)in g,tagged=i in groups(g)))
        seen.add((i,j))
    submitted={(v['p'],v['f'])for v in review if v['valid']}
    strict={(v['p'],v['f'])for v in review if v['valid']and v['quote']and v['caption']}
    counts={t:sum(a[t]for a in review)for t in ('valid','quote','caption','gold','strict','tagged')}
    counts.update(submitted=len(r),validboth=len(strict),complete=sum(s<=groups(submitted).get(i,set())for i,s in groups(g).items()),
                  completeStrict=sum(s<=groups(strict).get(i,set())for i,s in groups(g).items()),identity=identity(f,submitted,g),total=len(g))
    return dict(details=review,counts=counts)
def main():
    assert __debug__
    for n in ('提议齐备','明示真值','明示计分前','明示计分封存','独立阅读封存'):verify(n+'.json')
    data=material()
    truth=read('truth.json');res=read('明示计分/result.json')
    assert set(data)==set(res)=={c+k for k in truth for c in 'vd'}
    src={'text':'文字排序/text','qwen':'qwen排序/qwen','dec':'dec排序续/dec','bloom':'bloom排序/bloom','smol':'smol排序/smol'}
    ars={n:np.load(s+'.npz')for n,s in src.items()}
    free={};totals={'n':0,'cells':0,'truth_ranks':0,'cuts':0}
    for doc,body in data.items():
        keys=doc+'_'
        all_m={n+'/'+name[len(keys):]:ar[name] for n,ar in ars.items()for name in ar.files if name.startswith(keys)}
        for v in ('Sym','BM'):all_m['text/'+v+'Chr']=vote(all_m['text/'+v])+vote(all_m['text/Chr'])
        assert set(all_m)==set(res[doc])and len(all_m)==108
        g=list(map(tuple,truth[doc[1:]]))
        for h,x in all_m.items():
            audit_row(doc+'/'+h,x,body['f'],g,res[doc][h])
            totals['n']+=1;totals['cuts']+=3;totals['cells']+=x.size;totals['truth_ranks']+=len(g)
        if doc[0]=='v':free[doc[1:]]=freecheck(doc[1:],body,set(g))
    for s in ars.values():s.close()
    print(totals)
    for k,a in free.items():print(k,a['counts'])
    writenew('独立阅读核对.json',free)
    writenew('明示计分核对.json',totals)
if __name__=='__main__':main()
