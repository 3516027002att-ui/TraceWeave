"""Independent count/rank checks on scores. No role inference from numerical equality."""
from assess import *
from statistics import mean
def sign(x):return 1 if x>EPS else -1 if x< -EPS else 0
def summarize_rows(rows,methods):
    by=collections.defaultdict(list)
    for doi,row in rows:by[doi].append(row)
    return dict(papers=len(by),n=len(rows),hits={k:sum(int(t[k])for _,t in rows)for k in methods},
        macro={k:mean(mean(int(z[k])for z in d)for d in by.values())if by else None for k in methods})
def pair_flags(row,stage):
    p=row[stage]
    r={k:x['hit']for k,x in p.items()}
    r.update({'free_'+k:x['ranks']==[1,1]for k,x in p.items()})
    r.update(order=row['same_order'],reverse=not row['same_order'],added=r['a12']and not r['word'],lost=r['word']and not r['a12'],tie=p['a12']['tie'],
          stable=all(sign(a)==sign(b)for a,b in zip(p['a12']['diff'],p['f32']['diff'])))
    if stage=='split':
        pred=row['pred']
        r.update(output=min(x['delta']for x in pred)>EPS,both_best=all(x['ids'][0]==x['best']for x in pred),
          sensitive=min(abs(x['delta'])for x in pred)<=.002,prior_gain=r['a12']and not row['prior']['a12']['hit'],
          prior_lost=not r['a12'] and row['prior']['a12']['hit'],end_gain=not r['a12']and row['end']['a12']['hit'],
          end_lost=r['a12']and not row['end']['a12']['hit'],output_and_source=r['a12']and min(x['delta']for x in pred)>EPS)
    return r
def checks(out):
    totals=collections.Counter()
    for d in out.values():
        for s in d['singles']:
            if 'skip'in s:continue
            for z in ('before','after'):
                for k,(v,t)in s[z].items():assert type(t)==bool and 1<=v<=s['n']
            totals['single']+=1
        ids=set()
        for u in d['pairs']:
            unit=tuple(tuple(e['dst'])for e in u['edges'])
            assert unit not in ids;ids.add(unit)
            if 'prior' not in u:continue
            assert u['same_order']==(u['indices'][0]<u['indices'][2])
            for stage in (['prior','end','split']if u['reason']=='strict'else ['prior','end']):
                for met,s in u[stage].items():
                    assert s['hit']==all(sign(v)==1 for v in s['diff'])
                    assert s['tie']==any(sign(v)==0 for v in s['diff'])
                    assert all(1<=v<=w for v,w in zip(s['ranks'],u['n']))
                    if s['ranks']==[1,1]:assert s['hit']
                assert not u[stage]['near']['hit']
                totals['pair_stage']+=1
            if u['reason']=='strict':
                assert u['pred'][0]['ids']==u['pred'][1]['ids'][::-1]
                assert all(v['delta']==v['z'][0]-v['z'][1] for v in u['pred'])
                for v in u['pred']:
                    if v['best']==v['ids'][0]:assert v['delta']>=-.003
                    if v['best']==v['ids'][1]:assert v['delta']<=.003
    return dict(totals)
def aggregate(results):
    report={'checked':checks(results)}
    for way in ('prose_first','table_first','table','fig'):
        single=[(d['doi'],s)for d in results.values()for s in d['singles']if s['edge']['orientation']==way]
        pairs=[(d['doi'],u)for d in results.values()for u in d['pairs']if u['way']==way]
        block=report[way]={}
        for stage in ['before','after']:
            pred=[]
            for doi,s in single:
                flag={} if 'skip'in s else {k:v==1 for k,(v,t)in s[stage].items()}
                pred.append((doi,{**{k:False for k in methods if k!='literal'or stage=='after'},**flag,
                          'ok':'skip'not in s,'many':s.get('n',0)>1,'aligned':all(s.get('border',[False])),
                          'causal':s.get('visible',[False,False])[0 if stage=='before'else 1]}))
            block[stage]=summarize_rows(pred,list(pred[0][1])if pred else [])
            for mode in ('many','causal'):
                block[stage+'_'+mode]=summarize_rows([(doi,y)for doi,y in pred if y[mode]],list(pred[0][1])if pred else [])
        block['reasons']=dict(collections.Counter(u['reason']for doi,u in pairs))
        if not pairs:continue
        for group in ['all','clean','strict','same','reverse']:
            for stage in ('prior','split','end'):
                if stage=='split'and group in ('all','clean'):continue
                rows=[]
                for doi,u in pairs:
                    if stage not in u:continue
                    if group=='clean'and not(u['border']and u['visible']):continue
                    if group in ('strict','same','reverse')and u['reason']!='strict':continue
                    if group in ('same','reverse')and u['same_order']!=(group=='same'):continue
                    rows.append((doi,pair_flags(u,stage)))
                sub=summarize_rows(rows,list(rows[0][1])if rows else [])
                block[group+'_'+stage]=sub
                if group=='strict'and stage=='split'and rows:
                    z=sub['macro'];sub['gain']=bool(z['a12']>max(z['word'],z['order'])and z['added']>0 and z['lost']==0)
                    sub['max_share']=max(collections.Counter(doi for doi,y in rows).values())/len(rows)
    return report
def summarize(g,action):
    lock=read(meta(g)/'results/manifest.json')
    assert lock['source']==sha(B/'assess.py')and lock['read']==sha(meta(g)/'complete.json')
    output={}
    for m in K:
        assert sha(result(g,m))==lock['results'][m]
        z=output[m]=aggregate(read(result(g,m)))
        for way in ['prose_first','table_first']:
            a=z[way].get('strict_split',{})
            print(g,m,way,a.get('papers'),a.get('n'),[a.get('hits',{}).get(p)for p in ('a12','word','order','output','both_best','free_a12','added','lost')])
    path=meta(g)/'results/summary.json'
    if action=='write':put(path,output)
    assert read(path)==output
if __name__=='__main__':
    assert __debug__ and sys.argv[1]in ('write','check')
    for g in sys.argv[2:]:summarize(g,sys.argv[1])
