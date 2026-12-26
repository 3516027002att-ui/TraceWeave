"""Scope of rank voting, original rows. Compare by counting cells directly."""
from collections import Counter
from fractions import Fraction
from itertools import combinations
from check_duplicate import H, CORE, RAW, read, sealed, np, save, reserve, sign, score
from stage_old import O, KEYS, sys
from stage_scope import TASK


def vote(x,p,mode):
    groups={}
    for i,q in enumerate(p):
        key={'row':i,'para':q,'global':0}[mode]
        groups.setdefault(key,[]).append(i)
    votes=np.zeros_like(x)
    for ii in groups.values():
        values=x[ii].ravel()
        for i in ii:
            counts=(values[None,:]>=x[i,:,None]-1.e-8).sum(1)
            assert min(counts)>=1
            votes[i]=1.0/(12+counts)
    return votes


def evaluate(z,src,batch,docs):
    root=O if batch=='old' else H
    ans=read(root/'answers.json')
    prev=read(H/'两批逐项影响.json')[batch]['methods']
    scopes=['global','para','row']
    data={m:{m0:dict(rows=Counter(),scores={},diff=[],both_diff=[],flips=Counter()) for m0 in scopes}for m in CORE}
    expected=set()
    for k in docs:
        reserve()
        slots=ans[k]['slots']
        ps=[s['p']for s in slots]
        ys=[s['j']for s in slots]
        assert min(ys)>=0
        par=[[i for i,p in enumerate(ps) if p==q]for q in sorted(set(ps))]
        multi=[g for g in par if len({ys[i]for i in g})>=2]
        pp=[(i,j)for g in multi for i,j in combinations(g,2)if ys[i]!=ys[j]and
            not slots[i]['risk']and not slots[j]['risk']and slots[j]['at']-slots[i]['at']>=8]
        raw=[src[k+'_b_'+name] for name in RAW]
        for mode in scopes:
            v=[vote(x,ps,mode)for x in raw]
            b=sum(v[:4])
            for m,x in zip(CORE,(b,b+v[4],b+v[5]),strict=True):
                key=batch+'_'+k+'_'+mode+'_'+m[2:]
                expected.add(key)
                got=z[key]
                assert got.shape==x.shape and np.array_equal(got,x),key
                base=src[k+'_'+m]
                if mode=='global':assert np.array_equal(x,base)
                output=data[m][mode]
                t=output['rows']
                order=np.argsort(-x,axis=1,kind='stable')
                ok=order[:,0]==ys;before=base.argmax(1)==ys
                t['cells']+=int(x.size)
                t['rows']+=len(ys)
                t['one']+=int(ok.sum());t['three']+=sum(y in o[:3] for y,o in zip(ys,order,strict=True))
                t['gain']+=int((ok&~before).sum());t['lost']+=int((~ok&before).sum())
                t['all_multi']+=sum(bool(ok[g].all()) for g in multi)
                t['multi']+=len(multi)
                t['all_whole']+=sum(bool(ok[g].all()) for g in par)
                t['whole']+=len(par)
                t['top_near_ties']+=sum(int(abs(x[i,row[0]]-x[i,row[1]])<=1e-8) for i,row in enumerate(order))
                values=[]
                for i,j in pp:
                    a,b0=ys[i],ys[j]
                    u=score(base,i,j,a,b0);w=score(x,i,j,a,b0)
                    r,s=sign(u),sign(w)
                    output['flips'][f'{r}/{s}']+=1
                    values.append(Fraction(1+s,2))
                    t['pairs']+=1;t['win']+=int(s==1);t['loss']+=int(s==-1);t['tie']+=int(s==0)
                    t['both']+=int(ok[i] and ok[j])
                    old_both=bool(before[i] and before[j]);both=bool(ok[i] and ok[j])
                    rec=dict(doc=k,p=ps[i],rows=[i,j],y=[a,b0],old=u,new=w,before=old_both,after=both,
                             picks=[order[i,:3].tolist(),order[j,:3].tolist()])
                    if r!=s:output['diff'].append(rec)
                    if old_both!=both:output['both_diff'].append(rec)
                if pp:
                    output['scores'][k]=str(sum(values)/len(values))
        for m in CORE:
            for mode in ('para','row'):
                gl=data[m]['global']['scores'].get(k);v=data[m][mode]['scores'].get(k)
                assert (gl is None)==(v is None)
    for m in CORE:
        s=Counter(prev[m]['original']);g=data[m]['global']['rows']
        assert s['pairs']==s['positive']+s['unclear']+s['negative']
        assert all(k in s for k in ('one','three','whole','whole_multi','n_multi'))
        assert [s[a]for a in ('one','three','positive','unclear','negative','whole','whole_multi','n_multi')]==[
            g[a]for a in ('one','three','win','tie','loss','all_whole','all_multi','multi')]
        for mode in scopes:
            o=data[m][mode];c=o['scores']
            assert len(c)==(3 if batch=='old' else 33)
            o['macro']=float(sum(map(Fraction,c.values()))/len(c))
            o['both_changes']=dict(gain=sum(q['after']for q in o['both_diff']),lost=sum(q['before']for q in o['both_diff']))
            a=o['rows']
            print(batch,m,mode,round(100*o['macro'],3),*[a[t]for t in ('win','tie','loss','both','one','three','all_multi','top_near_ties')],dict(o['flips']),o['both_changes'])
    return data,expected


if __name__=='__main__':
    assert __debug__ and sys.argv[1:]==['--check']
    for n in ('前','交回'):sealed(H/(TASK+n+'.json'))
    out={};keys=set()
    with np.load(H/TASK/'scope.npz')as z:
        for batch,docs,source in [('old',KEYS,O/'相同输入/fixed.npz'),
                                  ('new',list(read(H/'盲读位置.json')),H/'原位分数/scores.npz')]:
            with np.load(source)as inp:
                out[batch],seen=evaluate(z,inp,batch,docs)
            keys.update(seen)
        assert set(z.files)==keys and len(keys)==369
    save('改排名范围核对',out)
