"""Research-side assessment after raw proposals are sealed. No model calls."""
from read_job import *
import numpy as np
from statistics import mean
from itertools import groupby
import re
TEXT=['near','sentence','list','syntax','later']
STATE=['pure12','pureend','local12','localend','joint12','jointend']
ALL=['positive','negative']+TEXT+STATE
def units(p,work):
    h=p['hash'];s=(G/part/'text'/(h+'.txt')).read_bytes().decode()
    r=read(work/(h+'.json'));M,C,P=r['mentions'],r['cues'],r['pairs']
    assert r['sha']==sha_text(s)==h
    ix={tuple(v['span']):j for j,v in enumerate(M)}
    assert len(ix)==len(M)
    by_p=collections.defaultdict(list)
    for v in p['uses']:by_p[v['p']].append(v)
    units=[];cases=[]
    for k,l in by_p.items():
        seen=set()
        for u in l:
            a,z=u['span'];left,right=u['b']
            n=len(re.findall(r'[\n!?。]|\.(?!\d)(?=\s|$)',s[left:a]))
            x=ix.get((a,z));choice=dict(positive=1,negative=-1);evidence={}
            if x is None:choice.update({method:None for method in TEXT+STATE})
            else:
                m=M[x]
                assert m['h']==u['h'] and s[a:z].replace(' ','').replace('\t','')=='H'+u['h']
                assert set(m['picks'])==set(TEXT+STATE)
                for method,j in m['picks'].items():
                    choice[method]=None
                    if j is None:continue
                    pair=P[j];other=M[pair['i']];cue=C[pair['j']]
                    assert m['h']==other['h']and m['line']==other['line']and cue['y']in (-1,1)
                    if method not in ('later','joint12','jointend'):assert pair['i']==x
                    if method in STATE:assert pair['visible']
                    choice[method]=cue['y']
                    evidence[method]=[pair['i'],pair['j']]
            cases.append(dict(index=x,p=k,h=u['h'],pos=a,first=u['h']not in seen,sentence=n,y=u['y'],pred=choice,evidence=evidence))
            seen.add(u['h'])
    for k in by_p:
        rows=[c for c in cases if c['p']==k and c['y']is not None]
        if not rows:continue
        first=[v for v in rows if v['first']]
        mixed=len({v['y']for v in first})==2
        def group(gr,t):
            units.append(dict(p=k,tag=t,n=len(gr),indices=[x['index']for x in gr],mixed=len(set(c['y']for c in gr))>1,
                cap=max(collections.Counter(c['y']for c in gr).values()),
                hits={m:sum(c['pred'][m]==c['y']for c in gr)for m in ALL},
                abstain={m:sum(c['pred'][m]is None for c in gr)for m in ALL}))
        group(first,'any');group(rows,'all')
        if mixed:
            group(first,'primary');group(rows,'all_mixed')
            if len(first)==len(rows):group(first,'unique')
            if sum(x['y']==1 for x in first)>1 and sum(x['y']==-1 for x in first)>1:group(first,'many')
        for n in sorted({c['sentence']for c in rows}):
            sub=[c for c in rows if c['sentence']==n]
            if len({c['y']for c in sub})>1:group(sub,'sentence')
    counts=dict(raw_mentions=len(M),cue_words=len(C),available_cues=sum(c['y']is not None for c in C),
        proposed_pairs=len(P),visible_pairs=sum(t['visible']for t in P),no_decision=sum(not m['choices']for m in M),
        late_identifier=sum(t['late_id']for t in P),full_spans=sum(all(z['exact'])for z in M+C),spans=len(M+C),
        recut_failed=sum(not z['prefix']for z in M+C),missing=sum(c['index']is None for c in cases),no_table=sum(c['y']is None for c in cases),
        uncovered_raw=len(set(ix.values())-{c['index']for c in cases}))
    return dict(doi=p['doi'],h=h,cases=cases,units=units,counts=counts)
def summary(docs,tag):
    group={v['doi']:[u for u in v['units']if u['tag']==tag]for v in docs.values()}
    group={k:v for k,v in sorted(group.items())if v}
    rows=[u for v in group.values()for u in v]
    out=dict(articles=len(group),groups=len(rows),mentions=sum(u['n']for u in rows),cap=sum(u['cap']for u in rows))
    if not rows:return out
    scores={m:np.asarray([mean(int(t['hits'][m]==t['n'])for t in g)for g in group.values()])for m in ALL}
    out['macro']={k:float(v.mean())for k,v in scores.items()}
    out['individual']={m:mean(sum(t['hits'][m]for t in g)/sum(t['n']for t in g)for g in group.values())for m in ALL}
    out['full']={m:sum(int(t['hits'][m]==t['n'])for t in rows)for m in ALL}
    out['hits']={m:sum(t['hits'][m]for t in rows)for m in ALL}
    out['abstentions']={m:sum(t['abstain'][m]for t in rows)for m in ALL}
    best=out['best']=max(TEXT,key=out['macro'].get)
    rng=np.random.default_rng(241224)
    take=rng.integers(len(group),size=(20000,len(group)))
    for name in ('joint12','jointend','pure12'):
        d=out[name]=dict(gap=out['macro'][name]-out['macro'][best],
           plus=sum(v['hits'][name]==v['n']!=v['hits'][best]for v in rows),
           minus=sum(v['hits'][best]==v['n']!=v['hits'][name]for v in rows))
        assert d['plus']-d['minus']==out['full'][name]-out['full'][best]
        if len(group)>=5:
            gaps=np.array([(scores[name]-scores[key])[take].mean(1)for key in TEXT])
            d['ci']=np.quantile(gaps.min(0),[.025,.975]).tolist()
    return out
def score(kind,write):
    global part
    part=kind
    if kind=='test':lock()
    state=seal(kind,False)
    workers={m:verify(kind,m)for m in K}
    p=G/kind;private=read(p/'private.json')
    results={};files={};baseline=None
    for m,w in workers.items():
        docs={k:units(v,w)for k,v in private.items()if 'hash'in v}
        digest=sha_text(json.dumps({k:[(t['h'],t['pos'],[t['pred'][n]for n in TEXT])for t in d['cases']]for k,d in docs.items()},sort_keys=True))
        if baseline is None:baseline=digest
        assert digest==baseline
        counts=sum((collections.Counter(v['counts'])for v in docs.values()),collections.Counter())
        reports={tag:summary(docs,tag)for tag in ['primary','unique','any','all','all_mixed','many','sentence']}
        a=reports['primary'];q=plan(kind)['counts']
        assert a['articles']==q['mixed_papers']and a['groups']==q['mixed_paras']
        assert sum(len(v['cases'])for v in docs.values())==q['mentions']
        passes=a['articles']>=15 and a['joint12']['ci'][0]>0
        record=dict(graph=sha(p/'private.json'),state=sha(p/'states.json'),methods=hashes(),proposals=sha(w/'done.json'),baseline=digest,
                    docs=docs,counts=dict(counts),reports=reports,pass_model=passes)
        f=p/(m+'.json')
        if write:put(f,record)
        assert read(f)==record
        results[m]=dict(record=sha(f),reports=reports,counts=dict(counts),passed=passes)
        print(kind,m,a['articles'],a['groups'],a['mentions'],a.get('best'),[round(100*a['macro'][k],1)for k in TEXT+STATE]if a['groups']else None,a.get('joint12'),flush=True)
    out=dict(results=results,passes=kind=='test'and all(results[m]['passed']for m in ('qwen','dec')))
    f=p/'summary.json'
    if write:put(f,out)
    assert read(f)==out
    print(sha(f),out['passes'])
if __name__=='__main__':
    assert __debug__ and sys.argv[1]in ('write','check')and sys.argv[2]in ('dev','test')
    score(sys.argv[2],sys.argv[1]=='write')
