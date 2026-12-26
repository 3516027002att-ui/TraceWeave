"""Post-hoc checks of the two fixed score bundles, independently of the sorting program."""
from collections import Counter, defaultdict
from itertools import combinations
import sys
from check_duplicate import increments, triplet, score, sign, H, CORE, RAW, read, sealed, np, save, reserve
from stage_old import KEYS, O, NAME
from stage_scores import digest


def tally(root, docs, outdir, src):
    data=read(root/'answers.json')
    old=root==O
    prev=read(root/'三法逐对.json') if old else {}
    truth=read(root/'分组全表.json')['保留'] if old else {}
    pred=read(root/'各处预测.json') if old else {}
    result=read(outdir/'changes.json')
    assert set(result)==set(docs)
    total={m:Counter() for m in CORE}
    changes={m:defaultdict(set)for m in CORE}
    amounts={m:Counter()for m in CORE}
    details={m:[]for m in CORE}
    ranges={m:[]for m in CORE}
    maxerr=0.
    with np.load(src) as z:
        for k in docs:
            reserve()
            rows=data[k]['slots']
            ys=[v['j']for v in rows]
            paras=[v['p']for v in rows]
            assert min(ys)>=0
            ps=sorted(set(paras))
            assert ps==list(range(len(ps))) and set(result[k])=={'-1',*map(str,ps)}
            groups={p:[i for i,q in enumerate(paras) if q==p]for p in ps}
            allpairs=[(p,i,j)for p,ii in groups.items() for i,j in combinations(ii,2) if ys[i]!=ys[j]]
            pairs=[(p,i,j)for p,i,j in allpairs if rows[j]['at']-rows[i]['at']>=8 and
                   not (rows[i]['risk'] or rows[j]['risk'])]
            if old:
                assert allpairs==[(v['p'],v['i'],v['j'])for v in prev[k]]
                assert pairs==[(v['p'],v['i'],v['j'])for v in prev[k] if v['main']]
            raw=[z[k+'_b_'+t]for t in RAW]
            hist=[increments(a,paras,len(ps)) for a in raw]
            for mid,m in enumerate(CORE):
                extra=[3+mid] if mid else []
                s=total[m]
                base=z[k+'_'+m]
                orders=np.argsort(-base,axis=1,kind='stable').tolist()
                ok=[v[0]==t for v,t in zip(orders,ys,strict=True)]
                if old:assert [v[0] for v in orders]==[v['main'][m]for v in pred[k]]
                s['n']+=len(ys);s['one']+=sum(ok)
                s['three']+=sum(y in o[:3] for o,y in zip(orders,ys,strict=True))
                s['nsegments']+=len(ps)
                s['whole']+=sum(all(ok[i]for i in ii)for ii in groups.values())
                s['n_multi']+=sum(len({ys[i]for i in ii})>=2 for ii in groups.values())
                s['whole_multi']+=sum(all(ok[i]for i in ii)and len({ys[i]for i in ii})>=2 for ii in groups.values())
                s['all_pairs']+=len(allpairs);s['pairs']+=len(pairs)
                for p,i,j in pairs:
                    val=score(base,i,j,ys[i],ys[j])
                    s[['unclear','positive','negative'][sign(val)]]+=1
                    if old:
                        rec,=[r for r in prev[k]if (r['i'],r['j'])==(i,j)]
                        assert abs(val-rec['gap'][m])<1e-13
                        assert rec['ends'][m]==[ok[i],ok[j]]
                for g in [-1]+ps:
                    h=[v[0]+v[g+1]if g>=0 else v[0]for v in hist]
                    after=triplet(h,extra)
                    dest=np.array(result[k][str(g)][mid])
                    assert np.array_equal(after,dest)
                    if g<0:assert np.array_equal(after,base)
                    maxerr=max(maxerr,float(np.abs(after-dest).max()))
                    s['cells']+=int(after.size)
                    if g<0:continue
                    ranks=np.argsort(-after,axis=1,kind='stable').tolist()
                    right=[v[0]==t for v,t in zip(ranks,ys,strict=True)]
                    def mark(a,ident):
                        changes[m][a].add((k,*ident))
                        amounts[m][a]+=1
                    for i,y in enumerate(ys):
                        if paras[i]==g:continue
                        o,u=orders[i],ranks[i]
                        mark('row',(i,))
                        if o[0]!=u[0]:mark('top',(i,))
                        if set(o[:3])!=set(u[:3]):mark('three',(i,))
                        if ok[i]!=right[i]:mark('top_gain'if right[i]else'top_lost',(i,))
                        if (y in o[:3])!=(y in u[:3]):mark('three_gain'if y in u[:3]else'three_lost',(i,))
                        if o[0]!=u[0] or set(o[:3])!=set(u[:3]):
                            details[m].append(dict(doc=k,duplicate=g,idx=i,p=paras[i],y=y,before=o[:3],after=u[:3]))
                    for p,ii in groups.items():
                        if p==g:continue
                        mark('paragraph',(p,))
                        oldgood=all(ok[i]for i in ii); newgood=all(right[i]for i in ii)
                        if oldgood!=newgood:
                            tag='whole_gain'if newgood else'whole_lost'
                            mark(tag,(p,))
                            if len({ys[i]for i in ii})>=2:mark('multi_'+tag,(p,))
                    for p,i,j in allpairs:
                        if p==g:continue
                        a,b=ys[i],ys[j]
                        x,y=score(base,i,j,a,b),score(after,i,j,a,b)
                        if sign(x)!=sign(y):mark('any_swap_change',(i,j))
                        if (p,i,j)not in pairs:continue
                        mark('pair',(i,j))
                        if (ok[i]and ok[j])!=(right[i]and right[j]):
                            mark('both_gain'if right[i]and right[j]else'both_loss',(i,j))
                        if sign(x)!=sign(y):
                            mark('sign_change',(i,j))
                            if sign(x)*sign(y)==-1:mark('reverse',(i,j))
                        if old:
                            ranges[m].append(dict(doc=k,p=p,pair=[i,j],duplicate=g,initial=x,value=y,
                                                 original_both=ok[i]and ok[j],both=right[i]and right[j]))
    out={}
    for m in CORE:
        s=total[m]
        if old:
            assert all(s[q]==truth[m][q]for q in ('n','one','three','nsegments','whole','n_multi','whole_multi'))
            assert all(s[q]==truth[m]['swaps']['primary'][q]for q in ('pairs','unclear','positive','negative'))
            assert s['pairs']==4 and s['n']==132 and s['nsegments']==105
        else:
            assert s['pairs']==271 and s['n']==637 and s['nsegments']==408
            prev33=read(H/'重复计分核对.json')
            for q in ('row','pair','top','three','top_gain','top_lost','both_gain','both_loss','sign_change','reverse'):
                assert len(changes[m][q])==prev33['distinct'][m].get(q,{}).get('items',0)
                assert amounts[m][q]==prev33['totals'][m].get(q,0)
        assert not(changes[m]['three_gain'] & changes[m]['three_lost'])
        assert not(changes[m]['top_gain'] & changes[m]['top_lost'])
        for t in ('three','top'):
            changes[m][t+'_only_wrong']=changes[m][t]-changes[m][t+'_gain']-changes[m][t+'_lost']
        counts={key:len(v) for key,v in changes[m].items()}
        items={key:sorted(map(list,v))for key,v in changes[m].items()if key not in ('row','pair','paragraph')}
        out[m]=dict(original=s,counts=counts,times=amounts[m],items=items,row_cases=details[m],old_pairs=ranges[m])
        print('old' if old else 'new',m,counts)
    return dict(maxerr=maxerr,methods=out)


def majority():
    src=read(H/'原段重查.json')['d12_12']['quarters']
    from decimal import Decimal as D
    from math import prod
    def summary(xs):
        return dict(inside_closed=sum(D('.9')<=a<=D('1.1')for a in xs),
            inside_open=sum(D('.9')<a<D('1.1')for a in xs),product=str(prod(xs[1:4])))
    xs=[D(i)for i in src['months'][:12]]
    ys=[a if 1<=i<=3 else D('1.11') for i,a in enumerate(xs)]
    a,b=summary(xs),summary(ys)
    assert a['product']==b['product'] and a['inside_closed']==11 and a['inside_open']==10
    assert b['inside_closed']==b['inside_open']==3
    return dict(original=a,constructed=b)


if __name__=='__main__':
    assert __debug__ and sys.argv[1:]==['--check']
    for p in [H/(NAME+'前.json'),H/(NAME+'交回.json'),O/'相同输入封存.json',O/'提议齐备.json',
              H/'再列一段交回.json',H/'核验前总封存.json',H/'原位分数封存.json']:sealed(p)
    old=tally(O,KEYS,H/NAME,O/'相同输入/fixed.npz')
    new=tally(H,list(read(H/'answers.json')),H/'再列一段',H/'全体提议/combined.npz')
    save('两批逐项影响',dict(old=old,new=new,majority=majority()))
