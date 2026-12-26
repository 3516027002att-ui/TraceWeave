"""Post-hoc check. Find unchecked groups, actual repeats and the unused-name bound."""
from pathlib import Path
import sys
import paths as p
from collections import Counter
D=p.D
out=D/'repeats.json'
def run():
    assert p.sha(D/'audited.json')=='a34ccb99dcfd937e571ca1cc84bc7924c9db3e1dc66226765abb45d6db835e15'
    assert p.sha(p.planout)=='c52068699f540fdfa55c623a606e412fc183d1a552186f48638569235538ad5b'
    anon=p.read(p.src);xs=p.read(p.planout);truth=p.gold()
    names='T1 T2 S1 S2 H1 H2'.split()
    result={}
    for j,name in enumerate(names):
        result[name]={}
        for b in [1,2]:
            skip=[];tot=Counter();ids=[]
            for (n,gs,raw),v,q in zip(anon,xs,truth,strict=True):
                if len(gs)==1:continue
                assert n>len(set(gs))
                tot.update(paragraphs=1)
                m,t,x,a,c=v[j]
                if t!=1:continue
                bad,picks=(a,c)[b-1]
                g=len(x)
                test=min(picks,key=lambda k:tuple(i for i in range(g)if k>>i&1))
                wrong=[i for i in range(g) if q['truth'][i]!=x[i]]
                reject=any((test>>i)&1 for i in wrong)
                if wrong and not reject:ids.append(q['ix'][0])
                free=set(range(n))-set(x)
                for i in range(g):
                    marks=[u for u,group in enumerate(gs)if group==i]
                    rows=[raw[j][u]for u in marks]
                    hits=lambda k:sum(k in row for row in rows)
                    penalty=hits(x[i])-max(map(hits,free))
                    assert penalty>0 and (penalty<=b)==(1<<i in bad)
                    if penalty<=b:assert all(k>>i&1 for k in picks)
                    tot.update(offered=1,small=int(len(marks)<=b),must=int(penalty<=b))
                    if (test>>i)&1:continue
                    assert len(marks)>b and penalty>b
                    clone=len(set(map(tuple,rows)))==1
                    skip.append(dict(marks=[q['ix'][u]for u in marks],cost=penalty,rep=clone,group=i,
                                    single=g==1,proposal=x[i],true=q['truth'][i],rejected=reject,wrong=wrong))
                    tot.update(initial_skip=1,identical=int(clone),wrong_single=int(g==1 and i in wrong),
                               single=int(g==1),real_skip=int(not reject),
                               false_skip=int(not reject and i in wrong),pass_right=int(not wrong))
            a=p.read(p.scorefile)['full'][name][str(b)]
            assert ids==[r[0][0]for r in a['leaks']]
            z=a['total']
            assert [tot[k]for k in ['paragraphs','offered','initial_skip','real_skip','false_skip','pass_right']]==[
                130,z['offered'],z['offered']-z['checked'],z['saved'],z['wrong_groups'],z['safe_saved']]
            result[name][str(b)]=dict(counts=dict(tot),skips=skip,leaks=ids)
    return result
if __name__=='__main__':
    assert __debug__
    if sys.argv[1:]==['run']:p.write(out,run())
    else:assert sys.argv[1:]==['check']
    a=run()
    assert a==p.read(out)
    for name,v in a.items():
        for b,q in v.items():print(name,b,*q['counts'].values(),q['leaks'])
    print(a['T1']['1']['counts'])
