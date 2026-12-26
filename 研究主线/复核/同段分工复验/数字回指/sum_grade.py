"""Join already checked number proposals to nearby reference positions. No causal labels."""
import sys
from collections import Counter
import complement as c
from invert import D,inp,read,write,sha
S=D/'sum_scores.json'
keys='single plus row_plus col_plus clean_plus minus row_minus col_minus clean_minus'.split()
def rate(rows):
    q={}
    for method in keys:
        counts=Counter()
        for v in rows:
            x=v['options'][method]
            hit=v['col']in x
            counts['none' if not x else 'right'if hit and len(x)==1 else 'wrong'if len(x)==1 else 'tie_in'if hit else 'tie_out']+=1
            counts['n']+=1
            counts['one_expression']+=int(sum(v['n'][method])==1)
            counts['one_right']+=int(hit and sum(v['n'][method])==1)
            counts['expressions']+=sum(v['n'][method])
        q[method]=dict(counts)
    return q
def build():
    assert sha(c.lock)=='4e91fd1cae30381009b98c3949bae5ccb12e993217eb27524e634d2130d2ddaa'
    p=c.sealed()
    c.compare(p)
    assert sha(D/'scores.json')=='05aa65dfff42e851be908ec1e964fa53cb0ed9ba964179074405d2762d6901aa'
    prior=read(D/'scores.json')['rows']
    import sum_job as j
    assert j.check()==read(j.seal)['files']
    seq=read(D/'index.json');rows=[];tags=[];kk=0;cell_n=0;combos=0;variations=[]
    for di,((ps,os),tablesets,block)in enumerate(zip(read(inp),p,seq,strict=True)):
        targets,sheets,places=c.data(ps,os)
        assert len(tablesets)==len(targets)
        cell_n+=sum(map(len,sheets))
        combos+=sum(len(z)*(len(z)-1)//2 for z in sheets)
        tags.append([places,targets])
        for pi,(text,(occ,markers)) in enumerate(zip(ps,block,strict=True)):
            num=c.dec(text)
            assert len(occ)==len(num)
            for oi,((lo,hi,t),(ol,oh,ot))in enumerate(zip(num,occ,strict=True)):
                if [lo,hi,t]!=[ol,oh,ot]:variations.append([di,pi,oi,lo,hi,t,ol,oh,ot])
                mark=[z for z in range(len(text))if text.startswith('[REF]',z)]
                nearest=min(range(len(mark)),key=lambda m:max(mark[m]-hi,lo-mark[m]-5))
                if nearest!=next(i for i,vals in enumerate(markers)if oi in vals[0][0]):variations.append(['assignment',di,pi,oi])
                ix=kk+nearest
                v=prior[ix]
                assert (pi,nearest)==(v['p'],v['marker'])
                a=c.scale_text(t,places)
                rates=tablesets[targets.index(a)]
                options={name:[j for j,y in enumerate(rates)if y[mode][0]]for mode,name in enumerate(keys)}
                ns={name:[y[mode][0]for y in rates if y[mode][0]]for mode,name in enumerate(keys)}
                rows.append(dict(ix=ix,doc=v['doc'],di=di,pi=pi,occ=oi,lo=lo,hi=hi,t=t,col=v['col'],table=v['table'],options=options,n=ns))
            kk+=len(markers)
    assert kk==637 and len(rows)==596
    masks={'all':rows,'no_single':[r for r in rows if not r['options']['single']],'table':[r for r in rows if r['table']],
           'no_single_table':[r for r in rows if not r['options']['single'] and r['table']]}
    return dict(n_cells=cell_n,pairs=combos,changes=variations,summary={k:rate(v)for k,v in masks.items()},targets=tags,rows=rows)
def show(d):
    print('cells',d['n_cells'],'pairs',d['pairs'],'changes',d['changes'])
    for title,stat in list(d['summary'].items()):
        print(title,'n none right wrong tie_in tie_out one_expression one_right expressions')
        for method,q in stat.items():
            print(method,*[q.get(k,0)for k in 'n none right wrong tie_in tie_out one_expression one_right expressions'.split()])
    for x in d['rows']:
        if x['ix'] in [22,273,279,280]:
            print(x['ix'],x['t'],x['col'],*[','.join(str(a)+'x'+str(b)for a,b in zip(x['options'][k],x['n'][k]))or '-'for k in keys])
if __name__=='__main__':
    assert __debug__
    mode,=sys.argv[1:]
    if mode in ('run','check'):
        x=build()
        if mode=='run':write(S,x)
        assert x==read(S)
        print(sha(S))
    elif mode=='show':show(read(S))
    else:raise ValueError(mode)
