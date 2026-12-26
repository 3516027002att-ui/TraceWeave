"""Assign three training examples from the other branch after sealing all pairwise similarities."""
from transfer import get,sha,B,put,K,pins,indices
import math,sys,io,csv
from judge import labels
def decide(row):
    assert len(row)==3 and all(math.isfinite(v)for v in row)
    choices=[i for i,v in enumerate(row) if v>=max(row)-1e-8]
    return 'bds'[choices[0]]if len(choices)==1 else '-'
def summarize(cases):
    out={}
    for g in 'RMF':
        data={k:v for k,v in cases.items()if k[0]==g}
        assert len(data)==(12 if g=='F' else 8) and all(len(v)==2 for v in data.values())
        hits=sorted(k for k,v in data.items() if v==[k[2],k[2]])
        info=dict(n=len(data),hits=hits,miss=sorted(set(data)-set(hits)),count=len(hits),
                  flip=sum(a!=b for a,b in data.values()),abstain=sum(v.count('-')for v in data.values()))
        if g=='F':
            info['pairs']=sum(all(g+v+c+t in hits for c in 'bs')for v in 'PC'for t in '12')
            info['diff']=sum(v[2]=='d'for v in hits)
        else:
            info['later']=sum(v.endswith('*')for v in hits)
            info['sum']=sum(v.endswith('s!')for v in hits)
        out[g]=info
    return dict(stats=out,answers=cases)
def score():
    plan=get('transfer.plan.json')
    assert plan['files']==pins() and plan['score']==sha(B/'transfer_score.py')
    assert get('transfer.lock.json')['pairs']==sha(B/'transfer.pairs.json')
    assert get('transfer.lock.json')['plan']==sha(B/'transfer.plan.json')
    sim=get('transfer.pairs.json')
    assert max(sim['error'].values())<1e-12
    rows=labels()
    assert rows==get('judge.lock.json')['labels']
    inp,q=indices()
    assert inp==sim['groups'] and q==[row['query']for row in rows]
    records={}
    for k,orders in sim['data'].items():
        methods={}
        for group,mats in zip(inp,orders,strict=True):
            seen={rows[i]['label']:j for j,i in enumerate(group)}
            assert len(seen)==28
            for name,m in mats.items():
                assert len(m)==28 and all(len(c)==28 for c in m)
                res=methods.setdefault(name,{})
                for j,i in enumerate(group):
                    lab=rows[i]['label']
                    assert rows[i]['target']==lab[1:3]
                    other='P' if lab[1]=='C'else 'C'
                    examples=[seen['R'+other+v+'!']for v in 'bds']
                    assert j not in examples and len(set(examples))==3
                    val=decide([m[j][e]for e in examples])
                    res.setdefault(lab,[]).append(val)
        records[k]={n:summarize(r) for n,r in methods.items()}
    # Same known topic, no examples, match the original definitions directly.
    values=get('predictions.json')
    assert sha(B/'predictions.json')==get('predictions.lock.json')['output']
    old=get('results.json')
    for k,ms in values.items():
        for name,v in ms.items():
            if not(k=='text'or name in records[k]):continue
            results={}
            for x,row in zip(v,rows,strict=True):
                lab=row['label']
                ids=[row['order'].index(lab[1]+r)for r in 'bds']
                results.setdefault(lab,[]).append(decide([x[i] for i in ids]))
            rec=summarize(results)
            assert all(r['count']==old[k][name]['stats'][g]['constrained']for g,r in rec['stats'].items())
            records[k]['direct_'+name]=rec
    gates={}
    for k in K:
        g={}
        for tag in 'RM':
            main=records[k]['mean12']['stats'][tag]
            rival=[row[n]['stats'][tag]['count']for row,n in [(records[k],'mean0'),(records['text'],'word1'),(records[k],'direct_mean12')]]
            g[tag]=dict(n=main['count'],later=main['later'],sums=main['sum'],against=rival,
                passes=main['count']>max(rival) and main['later']==main['sum']==2)
        gates[k]=dict(groups=g,passes=all(v['passes'] for v in g.values()))
    return dict(pins={n:sha(B/n)for n in ['transfer.plan.json','transfer.lock.json','judge.lock.json','predictions.lock.json','results.lock.json']},gates=gates,methods=records)
def tab(r):
    buf=io.StringIO(newline='')
    w=csv.writer(buf,delimiter='\t',lineterminator='\n')
    w.writerow(['reader','method','R8','M8','F12','R_later2','M_later2','R_sum2','M_sum2','F_pairs4','F_diff4','R_fail','M_fail','F_fail'])
    for k,block in r['methods'].items():
        for n,row in block.items():
            a,b,c=(row['stats'][t]for t in 'RMF')
            w.writerow([k,n,a['count'],b['count'],c['count'],a['later'],b['later'],a['sum'],b['sum'],c['pairs'],c['diff'],*[' '.join(u['miss'])for u in (a,b,c)]])
    return buf.getvalue()
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]in (['write'],['check'])
    rec=score()
    v=tab(rec)
    path=B/'transfer.tsv'
    if sys.argv[1]=='write':
        put('transfer.results.json',rec)
        with path.open('x',encoding='utf-8-sig',newline='') as f:f.write(v)
    assert get('transfer.results.json')==rec and path.read_text(encoding='utf-8-sig')==v
    print(rec['gates'])
    for q in v.splitlines():
        if q.startswith(('text','reader'))or q.split('\t')[1]in ('mean12','last12','mean0','direct_mean12'):print(q[:136])
