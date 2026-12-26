"""Post hoc same-code position controls. Proposer gets only the sealed scan; no references. Evaluator joins afterward."""
import sys,collections,statistics
from pathlib import Path
from join import Q,sha,read,put
L=Q.parents[1]/'long'
models=('qwen','dec')
splits=('dev','test')
def predict(spans):
    for j,row in enumerate(spans):
        pool=row['pool']
        assert len(set(pool))==len(pool) and all(0<=i<j for i in pool)
        eq=sorted(i for i in pool if spans[i]['code']==row['code'])
        ok=row['border'][1] and row['causal'][1]
        assert [int(i in eq)for i in pool]==row.get('copy',[])
        yield dict(pos=row['label'],same=eq,visible=ok,unique=eq[0]if ok and len(eq)==1 else None,
                   earliest=eq[0]if eq and ok else None,latest=eq[-1]if eq and ok else None)
def score(rows):
    fields=['unique','earliest','latest','body12','bodyend','top_all']
    by=collections.defaultdict(list)
    for v in rows:by[v['k']].append(v)
    return dict(n=len(rows),papers=len(by),no_match=sum(v['eq']==0 for v in rows),ties=sum(v['eq']>1 for v in rows),
                earliest_miss=[[v['k'],v['p'],v['code'],v['origin'],v['same']]for v in rows if not v['earliest']],
                hit={name:sum(v[name]for v in rows)for name in fields},
                macro={name:statistics.mean(statistics.mean(v[name] for v in group)for group in by.values())if by else None for name in fields})
def run(write):
    assert sha(Q/'trace.json').startswith('2c3d3740e14ca625')and sha(Q/'join.json').startswith('c4673cdd7a08074a')
    joined=read(Q/'join.json')['matched']
    late={tuple(x['ref'])for x in joined if x['later']}
    res={};common={}
    for split,t in read(Q/'trace.json')['sets'].items():
        for m in models:
            rows=[]
            for k,d in sorted(t['docs'].items()):
                f=L/split/'reads'/m/(d['hash']+'.json')
                assert sha(f)==d['models'][m]['receipts']['readout']
                steps=list(predict(read(f)['spans']))
                for i,r in enumerate(d['rows']):
                    model=r['models'][m];a=steps[model['j']]
                    gold=model['origin']
                    assert a['pos']==r['window_span']and a['visible']==model['stages']['name']['visible']
                    v=dict(k=k,p=r['p'],i=i,code=r['code'],origin=gold,eq=len(a['same']),same=a['same'],
                           repeat=model['repeat'],first=model['first'],late=(split,k,i)in late,
                           top_all=all(w['top_hit']for w in model['steps']),**{n:a[n]==gold for n in ('unique','earliest','latest')},
                           **{n:model['stages']['name'][n]['hit']for n in ('body12','bodyend')})
                    assert v['unique']==model['literal']['hit']
                    rows.append(v)
            sel={'all':rows,'repeated':[v for v in rows if v['repeat']],
                 'ties':[v for v in rows if v['eq']>1],'later_local':[v for v in rows if v['late']]}
            z={n:score(a)for n,a in sel.items()};res[split+'_'+m]=z
            for n,group in sel.items():
                key=split+'_'+n
                mask=[[v['k'],v['i'],v['eq'],v['earliest'],v['latest']]for v in group]
                if key in common:assert common[key]==mask
                else:common[key]=mask
                print(split,m,n,len(group),z[n]['ties'],z[n]['hit'])
    assert sum(res[v+'_qwen']['later_local']['n']for v in splits)==len(late)
    d=dict(pins={n:sha(Q/n)for n in ('alias.py','trace.json','join.json','join.py')},sets=res)
    f=Q/'alias.json'
    if write:put(f,d)
    assert read(f)==d
    print(sha(f))
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]in (['write'],['check'])
    run(sys.argv[1]=='write')
