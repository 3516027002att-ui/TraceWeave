"""Evaluate signs without treating the numerical frame as a human gold graph."""
from collections import defaultdict,Counter
from text_method import HERE,read,verify,NEW
from pathlib import Path
import argparse,json,hashlib,re
def sorted_count(rows):
    return dict(sorted(Counter(rows).items()))
def check(truth,proposals,what):
    by=defaultdict(list)
    for q in NEW:
        src=read(HERE/'正文'/(q+'.json'))
        for v in proposals[q][what]:
            n,a,b,u=v['source'];s=src[n]['text']
            assert s[a:b]==u
            # These are flags, not repairs to the frozen predictions.
            prefix=s[max(0,a-45):a].lower()
            sub=bool((v['who']=='G' and re.search(r'(?:\bfederal|state and local|\blocal)\s*$',prefix)) or
                     (v['who']=='I' and re.search(r'\b(?:fixed|inventory)\s*$',prefix)))
            by[q,v['who'],v['rel']].append(dict(segment=n,word=u,target=v['parent'],direction=v['effect'],
                                                narrow=sub,source=v['source'],marker=v['marker']))
    rows=[]
    for q,m in truth.items():
        for key,x in m['checks'].items():
            for test,swap in [('growth','revision'),('revision','growth')]:
                d=by[q,key,test]
                signs={v['direction'] for v in d}
                orig=x['effect'][test];alt=x['effect'][swap]
                if not d: verdict='missing'
                elif len(signs)!=1:verdict='mixed'
                elif not (orig and alt):verdict='uncertain'
                elif orig in signs:verdict='both' if alt in signs else 'original_only'
                else:verdict='swapped_only' if alt in signs else 'neither'
                rows.append(dict(q=q,column=key,goal=test,verdict=verdict,expected=orig,other=alt,records=d,
                    only_narrow=bool(d) and all(u['narrow'] for u in d)))
    assert len(rows)==60 and sum(len(x['records']) for x in rows)==sum(len(v[what]) for v in proposals.values())
    total=sorted_count(r['verdict'] for r in rows)
    summary=dict(all=total,annual=sorted_count(r['verdict'] for r in rows if r['q'].endswith('Q2')),
            without_annual=sorted_count(r['verdict'] for r in rows if not r['q'].endswith('Q2')),
            only_narrow=sorted_count(r['verdict'] for r in rows if r['only_narrow']),
            per_period={q:sorted_count(r['verdict'] for r in rows if r['q']==q) for q in NEW})
    print(what,total,summary['annual'],summary['only_narrow'])
    print([(r['q'],r['column'],r['goal'],r['verdict']) for r in rows if r['verdict'] in ('swapped_only','neither')])
    return dict(summary=summary,rows=rows)
def audit():
    verify('数值前封存.json');verify('文字提议封存.json')
    x=read(HERE/'数值核对.json')['quarters']
    props=read(HERE/'移用首次.json')
    assert set(x)==set(props)==set(NEW)
    out={name:check(x,props,name) for name in ['nearest','scoped']}
    separate={q:[k for k,r in v['checks'].items() if r['effect']['growth']*r['effect']['revision']==-1] for q,v in x.items()}
    assert all(m for v in x.values() for rec in v['checks'].values() for m in rec['effect'].values())
    print(separate)
    out['different']=separate
    out['pair_count']=sum(map(len,separate.values()))
    out['own_undecided']=[[q,k,t] for q,v in x.items() for k,r in v['checks'].items() for t,a in r['own'].items() if not a]
    print('different',out['pair_count'],'own unclear',out['own_undecided'])
    return out
if __name__=='__main__':
    assert __debug__
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group()
    g.add_argument('--out',type=Path);g.add_argument('--check',type=Path)
    a=p.parse_args();out=audit()
    if a.out:
        with a.out.open('x',encoding='utf8') as f:json.dump(out,f,ensure_ascii=False,indent=1)
    if a.check:assert out==read(a.check)
