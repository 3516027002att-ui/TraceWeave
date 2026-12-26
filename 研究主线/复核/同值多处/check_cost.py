"""对每个共同词列，用实际可行接法验证值、出处和最少补证。"""
from collections import Counter
from itertools import groupby, product
from functools import lru_cache
from pathlib import Path
import argparse, json
from prepare_more import HERE, build, read, sha


def cost(rows):
    pairs=[row[6:8] for row in rows]
    common=sorted(set.intersection(*(set(v) for v in pairs)))
    tied=[i for i, (u,v) in enumerate(pairs) if u==v]
    pins=None if not common else len(tied) if len(common)==1 else 1
    answers=0 if not common else len(common)*2**len(tied)
    if len(rows)<=14:
        valid=[]
        for choices in product(range(2), repeat=len(rows)):
            if len({p[i] for p,i in zip(pairs,choices,strict=True)})==1:
                valid.append(choices)
        assert len(valid)==answers
        assert common==sorted({pairs[0][x[0]] for x in valid})
        if valid:
            # 投影一次能把可能性分成两类。直接查最坏次数和最小证据。
            @lru_cache(None)
            def steps(remaining):
                if len(remaining)==1:
                    return 0
                best=len(rows)
                for i in range(len(rows)):
                    zero=tuple(j for j in remaining if not valid[j][i])
                    one=tuple(j for j in remaining if valid[j][i])
                    if zero and one:
                        best=min(best,1+max(steps(zero),steps(one)))
                return best
            assert steps(tuple(range(len(valid))))==pins
    return dict(values=common,n=answers,checks=pins,tied=tied)


def group(items, registry, target):
    ordered=sorted(items,key=lambda i:registry[i][:3])
    rows=[registry[i] for i in ordered]
    k=sum(r[0] in target for r in rows)
    previous=cost(rows[:k]) if k else None
    curve=[cost(rows[:j+1]) for j in range(len(rows))]
    c=curve[-1]
    old=None if not previous else (len(c['values'])*2**len(previous['tied']))
    if previous:
        assert old<=previous['n']
    return dict(ids=ordered,labels=[list(r[:-1]) for r in rows],words=len(rows[0][-1]),
                n_first=k,left=len({r[6] for r in rows}),right=len({r[7] for r in rows}),
                simple=all(r[8] for r in rows),all=c,curve=curve,projected=old,
                first=previous)


def counts(rows):
    a=Counter()
    for x in rows:
        a['groups']+=1
        a['occurrences']+=len(x['ids'])
        a['closed']+=int(x['simple'])
        a['left_change']+=int(x['left']>1)
        a['right_change']+=int(x['right']>1)
        u=x['all']
        a['values_'+str(len(u['values']))]+=1
        if not u['n']:
            a['incompatible']+=1
            continue
        a['single_assignment']+=int(u['n']==1)
        a['equal_value_ambiguous']+=int(len(u['values'])==1 and u['n']>1)
        a['steps']+=u['checks']
        a['same_neighbors']+=len(u['tied'])
        a['all_occurrences_compatible']+=len(x['ids'])
        v=x['first']
        if v and 0<x['n_first']<len(x['ids']):
            k='more' if u['checks']>v['checks'] else 'less' if u['checks']<v['checks'] else 'unchanged'
            a[k]+=1
            a['existing_fewer']+=int(v['n']>x['projected'])
            a['more_despite_fewer']+=int(k=='more' and v['n']>x['projected'])
            a['first_steps']+=v['checks']
    return dict(a)


def verify(src):
    for r in ("执行前","提议封存"):
        for f,h in read(HERE/(r+".json"))["files"].items():
            assert sha(HERE/f)==h
    public,reg,meta=build(src)
    assert meta==read(HERE/"输入.json")
    submitted=read(HERE/"匿名"/"all.json")
    grouped=sorted([list(g) for _,g in groupby(sorted(range(len(reg)),key=lambda i:reg[i][-1]),
                                                key=lambda i:reg[i][-1])])
    assert grouped==submitted
    print(len(public),len(submitted),max(map(len,grouped)))
    out={}
    for s in ['ab','cd','a','b','c','d','abcd']:
        sub=[]
        for ids in grouped:
            ix=[i for i in ids if reg[i][0] in s]
            if len(ix)<2 or len(s)==2 and len({reg[i][0] for i in ix})<2:
                continue
            sub.append(group(ix,reg,s[0] if len(s)==2 else ""))
        stats=counts(sub)
        closed=counts([x for x in sub if x['simple']])
        print(s,stats,'closed',closed)
        out[s]=dict(rows=sub,stats=stats,closed=closed)
    return out


if __name__=="__main__":
    assert __debug__
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--check',type=Path)
    a=p.parse_args()
    summary=verify(a.source)
    if a.out:
        with a.out.open('x',encoding='utf8',newline='\n') as f:
            json.dump(summary,f,ensure_ascii=False,indent=1)
    if a.check:
        assert summary==read(a.check)
