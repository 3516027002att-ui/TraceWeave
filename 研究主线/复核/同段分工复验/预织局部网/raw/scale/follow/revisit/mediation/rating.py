"""Evaluate choices that were frozen without access to the private graph."""
from pathlib import Path
import sys,json,re
from collections import Counter,defaultdict
import numpy as np
import states
from states import read,sha,put,K
import surface as lem
M=Path(__file__).resolve().parent
TEXT=('near','content','syntax','parallel')
CONTROLS=TEXT+('native',)
ALL=CONTROLS+('h12','hend','hidden','geo')
FIELDS=('free','distinguishes','triple','project','lexical','one_token')
def select(r,positions=None):
    cand=range(len(r))if positions is None else positions
    if not cand:return None
    best=min(r[j]for j in cand)
    hits=[i for i in cand if r[i]==best]
    return hits[0] if len(hits)==1 else None
def norm(s):return ' '.join(s.casefold().split())
def member(words,spans):return [j for j,(a,b,t)in enumerate(words) if any(l<=a<b<=r for l,r in spans)]
def point(rec,scope,words,rank,chosen,token):
    roles=rec['path'];names=scope['where']
    good=[member(words,names[u])for u in roles]
    mid=roles[1]
    other={k:member(words,names[k])for k in scope['choices']}
    assert mid in other
    occ=chosen[1]
    hit=occ in good[1]
    distinct=hit and not any(occ in ix for k,ix in other.items()if k!=mid)
    rivals={norm(words[j][2])for k,ix in other.items()if k!=mid for j in ix}
    lexical=distinct and norm(words[occ][2])not in rivals
    triple=len(set(chosen))==3 and all(y in x for x,y in zip(good,chosen,strict=True))
    losses={k:min(rank[1][j]for j in ix)for k,ix in other.items() if ix}
    proj=[k for k,f in losses.items() if f==min(losses.values())]
    return dict(free=hit,distinguishes=distinct,triple=triple,project=proj==[mid],lexical=lexical,one_token=lexical and token[occ][1]-token[occ][0]==1,
                choice=chosen,projected=proj)
def summarize(groups,field,main=False):
    data=defaultdict(list)
    for g in groups:data[g['doi']].append(g)
    hits={};full={};macro={};strength={}
    u=sum(len(g['rows'])for g in groups)
    for mode in ALL:
        ok=lambda t:t['results'][mode][field]
        hits[mode]=sum(ok(t)for g in groups for t in g['rows'])
        full[mode]=sum(all(ok(t)for t in g['rows'])for g in groups)
        strength[mode]=[sum(all(ok(t)for t in g['rows'])for g in data[d])/len(data[d])for d in sorted(data)]
        macro[mode]=sum(strength[mode])/len(data) if data else None
    report=dict(papers=len(data),groups=len(groups),items=u,hits=hits,full=full,macro=macro)
    if not main:return report
    report.update(per_paper=dict(order=sorted(data),values=strength),passed=False)
    if not data:return report
    rng=np.random.default_rng(241224)
    arr=np.array([strength[k]for k in CONTROLS+('hidden',)],float)
    diff=[]
    for _ in range(40):
        sample=rng.integers(0,len(data),size=(500,len(data)))
        scores=arr[:,sample].mean(axis=2)
        diff.extend(scores[-1]-scores[:-1].max(axis=0))
    q=np.quantile(diff,[.025,.975]).tolist()
    best=max(CONTROLS,key=lambda k:macro[k])
    report.update(best=best,interval=q,delta=macro['hidden']-macro[best],passed=len(data)>=20 and q[0]>0,
                  transition=Counter(('both' if h and c else 'improved'if h else 'lost'if c else 'neither')
                    for h,c in zip(strength['hidden'],strength[best],strict=True)))
    return report
def evaluate(batch,model,dest):
    home=M/batch
    docs=read(home/'private.json');by=[];den=Counter();modes=defaultdict(list)
    units=set()
    for key,doc in docs.items():
        for z in doc['paragraphs']:
            if z['status']!='kept':continue
            h=z['hash'];t=read(dest/(h+'.json'))
            assert t['model']==model and t['sha']==h and t['n']==z['size'][model]
            raw=(home/'text'/(h+'.txt')).read_bytes().decode()
            words=t['words']
            assert words==[list(v)for v in lem.words(raw)]
            nums=[a['span'] for a in z['items']]
            assert t['locations']==nums and len(t['spans'])==len(nums)+len(words)
            assert not words or len(t['ranks'])==len(nums)
            if h not in units:den.update(dict(windows=1,decimals=len(nums),words=len(words)));units.add(h)
            group=dict(doc=key,doi=doc['doi'],p=z['p'],sha=h,primary=z['primary'],arrow=z['arrow'],options=z['choices'],rows=[])
            for j,(a,ab)in enumerate(zip(z['items'],nums,strict=True)):
                den[a['status']]+=1
                if a['status']!='aligned':continue
                ranks=t['ranks'][j]if words else {k:[[],[],[]]for k in ALL}
                assert set(ranks)==set(ALL)
                results={}
                for mode,r in ranks.items():
                    assert len(r)==3 and all(len(sc)==len(words)for sc in r)
                    choice=[select(rr)for rr in r]
                    result=point(a,z,words,r,choice,t['spans'][len(nums):])
                    results[mode]=result
                lo,hi=ab
                ctx=raw[:lo];end=raw[hi:]
                bracket=ctx.rfind('[')>ctx.rfind(']') and ']'in end and (not '['in end or end.index(']')<end.index('['))
                group['rows'].append(dict(index=j,n=a['n'],span=ab,source=a['source'],path=a['path'],rival=a['competitors'],bracket=bracket,results=results))
            if not group['rows']:continue
            by.append(group)
            assert group['primary']==(len(set(t['path'][1]for t in group['rows']))>=2)
            modes['every'].append(group)
            if group['primary']:
                modes['primary'].append(group)
                modes['explicit'if z['arrow']else 'prose'].append(group)
            if len(z['choices'])==1:modes['one_choice'].append(group)
            for key2,pred in [('rival',lambda a:bool(a['rival'])),('bracket',lambda a:a['bracket']),('plain',lambda a:not a['bracket'])]:
                part=[a for a in group['rows']if pred(a)]
                if part:modes[key2].append(dict(group,rows=part))
    summary={k:{f:summarize(modes[k],f,k=='primary' and f=='free') for f in FIELDS}for k in ('primary','every','explicit','prose','rival','bracket','plain','one_choice')}
    assert summary['primary']['free']['groups']==read(home/'plan.json')['counts'].get('primary',0)
    return dict(den=dict(den),summary=summary,groups=by)
def lock(batch,write):
    p=M/batch;a=p/'criteria.json'
    pins={q.name:sha(q)for q in [M/'rating.py',M/'protocol.md',M/'scores.md',M/'surface.py',M/'locate.py',M/'build.py',M/'states.py']}
    if batch=='ext':assert read(M/'old/criteria.json')['pins']==pins
    if write:
        assert not (p/'scored.json').exists()and not any((p/(m+'_scores.json')).exists()for m in K)
        put(a,dict(utc=states.pool.utc(),pins=pins))
    assert read(a)['pins']==pins
    return sha(a)
def run(batch,write):
    r=lock(batch,False)
    paths=states.check(batch)
    p=M/batch;main={};files={}
    for m in K:
        res=evaluate(batch,m,paths[m])
        v=res['summary']['primary']['free'];main[m]=v
        assert all(main[m]['per_paper']['values'][k]==main[K[0]]['per_paper']['values'][k] for k in TEXT)
        dst=p/(m+'_scores.json')
        if write and not dst.exists():put(dst,res)
        assert read(dst)==res
        files[m]=sha(dst)
        print(m,v['papers'],v['groups'],v['items'],v['full'],v.get('interval'),flush=True)
    f=p/'scored.json'
    obj=dict(criterion=r,blind=sha(p/'blind.json'),plan=sha(p/'plan.json'),files=files,primary=main,
             passes=all(main[k]['passed']for k in K[:2]),development=batch=='old')
    if write:put(f,obj)
    assert read(f)==obj
    print(batch,sha(f),obj['passes'])
if __name__=='__main__':
    assert __debug__ and len(sys.argv)==3 and sys.argv[2]in ('old','ext')
    op,batch=sys.argv[1:]
    if op=='lock':print(lock(batch,True))
    else:
        assert op in ('write','check')
        run(batch,op=='write')
