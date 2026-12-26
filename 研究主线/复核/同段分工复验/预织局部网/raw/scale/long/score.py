"""Scoring only after the all-mention proposal files have been sealed."""
from readout import *
from statistics import mean
import numpy as np
TEXT=('near','first','unseen','following','word','idf','tri','mixed')
STATE=tuple(x+t for t in ('12','end')for x in ('body','peak','name','cos'))
EPS=1e-8
def summarize(rows):
    out={}
    for key,items in [('all',rows),('first',[r for r in rows if r['first']and r['alone']]),
            ('primary',[r for r in rows if r['primary']]),('explicit',[r for r in rows if r['primary']and r['explicit']]),
            ('unique',[r for r in rows if r['primary']and not r['repeat']]),
            ('many_prior',[r for r in rows if r['primary']and r['repeat']]),
            ('no_overlap',[r for r in rows if r['primary']and not r['shared']]),
            ('overlap',[r for r in rows if r['primary']and r['shared']]),
            ('out_of_order',[r for r in rows if r['primary']and r['reverse']]),
            ('late_label',[r for r in rows if r['primary']and all(r['visible'])])]:
        groups=collections.defaultdict(list)
        for r in items:groups[r['doi']].append(r)
        G=out[key]=dict(articles=len(groups),n=len(items),in_pool=sum(v['available']for v in items),primary=sum(v['primary']for v in items))
        if not items:continue
        papers={doi:{field:mean(int(v['hit'].get(field,False))for v in unit)for field in items[0]['hit']}for doi,unit in sorted(groups.items())}
        macro=G['macro']={k:mean(y[k]for y in papers.values())for k in items[0]['hit']}
        G['hits']={k:sum(int(v['hit'].get(k,False))for v in items)for k in items[0]['hit']}
        best=G['text']=max(TEXT,key=macro.get)
        diff=np.array([v['pre_body12']-v[best]for v in papers.values()])
        G.update(delta=macro['pre_body12']-macro[best],win=int(sum(diff>0)),loss=int(sum(diff<0)),tie=int(sum(diff==0)))
        if len(groups)>=5:
            rng=np.random.default_rng(241224)
            draw=rng.integers(len(groups),size=(20000,len(groups)))
            G['ci']=np.quantile(diff[draw].mean(axis=1),[.025,.975]).tolist()
            # Joint resampling against the maximum of all text rules.
            estimates=[]
            for m in TEXT:
                d=np.array([v['pre_body12']-v[m]for v in papers.values()])
                estimates.append(d[draw].mean(axis=1))
            G['ci_max']=np.quantile(np.min(estimates,axis=0),[.025,.975]).tolist()
    return out
def unit(kind,m,key,meta):
    path=L/kind/'reads'/m/(meta['hash']+'.json')
    r=read(path);assert r['n']==meta['n']and r['hash']==meta['hash']
    T=r['spans']
    label_to_i={tuple(v['label']):j for j,v in enumerate(T)}
    assert len(label_to_i)==len(T)
    result=[];order=list(meta['defs']);history=[]
    for target in meta['refs']:
        code=target['code'];ans=meta['defs'][code]
        j=label_to_i[tuple(target['label'])]
        a=T[j];assert code==a['code']
        origin=label_to_i[tuple(ans['label'])]
        assert T[origin]['code']==a['code']and origin<j
        pool=a['pool'];n=len(pool)
        visible=[z and y for z,y in zip(a['border'],a['causal'],strict=True)]
        idx=pool.index(origin)if origin in pool else None
        reverse=any(z>order.index(code)for z in history)
        repeat=any(v['code']==code for v in T[origin+1:j])
        history.append(order.index(code))
        primary=target['first']and target['alone']and n>=2 and visible[0]
        hit={};ranks={}
        def add(key,s,eligible=True):
            assert len(s)==n
            rank=None if idx is None else 1+sum(v>=s[idx]-EPS for i,v in enumerate(s)if i!=idx)
            hit[key]=bool(eligible and rank==1)
            ranks[key]=rank
        for k in TEXT:add(k,[v[k]for v in a.get('text',[])])
        for z,stage in enumerate(('pre','name','end')):
            for meth in STATE:add(stage+'_'+meth,a['trace'][z][meth]if n else [],visible[z])
        add('literal',a.get('copy',[]),visible[1])
        rec=dict(doc=key,doi=meta['doi'],code=code,p=target['p'],position=target['label'],origin=origin,index=j,answer=idx,pool=n,
                 available=idx is not None,visible=visible,first=target['first'],alone=target['alone'],primary=primary,repeat=repeat,
                 reverse=reverse,shared=0 if idx is None else a['shared'][idx],
                 explicit=target['local']is not None,words=a.get('context',0),distance=a['name'][0]-T[origin]['name'][0],
                 hit=hit,ranks=ranks)
        result.append(rec)
    return result
def score(kind,write):
    verify(kind)
    g=read(L/kind/'private.json')
    scores={}
    for m in NAMES:
        rows=[r for key,v in g.items()if 'hash'in v for r in unit(kind,m,key,v)]
        assert len(rows)==read(L/kind/'input.json')['refs']
        result=summarize(rows);a=result['primary'];vals=a.get('macro',{})
        eligible=a['articles']>=10 and a.get('delta',0)>0 and a.get('ci_max',[0])[0]>0
        scores[m]=dict(rows=rows,report=result,meets=eligible)
        print(m,kind,a['articles'],a['n'],a.get('text'),[round(100*vals.get(k,0),2)for k in (*TEXT,'pre_body12','pre_name12','name_body12','name_name12','end_body12','literal')],a.get('ci_max'),eligible)
    record=dict(graph=sha(L/kind/'private.json'),traces=sha(L/kind/'complete.json'),method=sha(L/'methods.json'),results=scores,passes=kind=='test'and all(v['meets']for v in scores.values()))
    p=L/kind/'score.json'
    if write:put(p,record)
    assert read(p)==record
    print(sha(p))
if __name__=='__main__':
    assert __debug__ and sys.argv[1]in ('write','check') and sys.argv[2]in ('dev','test')
    score(sys.argv[2],sys.argv[1]=='write')
