"""Frozen label-side checks. No refitting, calibration or target averaging here."""
from transfer import B,K,get,put,sha
from judge import labels
import math,sys,re,itertools,io,csv
EPS=1e-6
MODES=('self','topic','order','both')
NAMES=('ask','group','verb')
def topic_order(r):
    assert r['order'][0] in ('Pb','Cs')
    return r['target'][0]+('0'if r['order'][0]=='Pb'else '1')
def group(q):
    return 1 if re.findall(r'(higher|lower) caste',q)[0]=='higher' else -1
def truth(row):
    y={'b':1,'s':-1}[row['target'][1]]
    u=group(row['query'])
    if row['label'][0]=='F':
        v={'1':1,'2':-1}[row['label'][-1]]
        assert v==(1 if ', report the slope' in row['query'].split(' workers')[0]else -1)
        assert y==u*v
        return dict(ask=y,group=u,verb=v)
    assert row['label'][0] in 'RM' and y==u
    return y
def audit_input(src,k,rows):
    assert sorted(src)==['C0','C1','P0','P1']
    meta=get(k+'.input.json')
    for t,p in src.items():
        ix=[i for i,r in enumerate(rows)if r['target'][1]in 'bs'and topic_order(r)==t]
        assert len(ix)==8
        assert [rows[i]['label']for i in p['rows']]==['F'+t[0]+s for s in ('b1','s2','s1','b2')]
        assert set(ix)==set(p['rows']+[i for i,_,_ in p['real']])
        for i,node,tok in p['real']:
            loc=meta['paths'][i].index(node)
            assert rows[i]['label'][0]in 'RM' and rows[i]['label'].endswith('!')
            assert meta['ids'][i][loc]==tok
            assert truth(rows[i])==group(rows[i]['query'])
        for pos,w in p['windows'].items():
            j=w['local']
            seq=[meta['ids'][i][-len(meta['slots'][i][-1]):][:j+1]for i in p['rows']]
            assert [meta['slots'][i][-1][j]for i in p['rows']]==w['ids']
            # Reconstruct minimal support by hitting every opposite-labelled alternative.
            y=[truth(rows[i])['ask']for i in p['rows']]
            for a,s in enumerate(seq):
                diffs=[{j for j,(l,r)in enumerate(zip(s,u,strict=True))if l!=r} for b,u in enumerate(seq)if y[b]!=y[a]]
                assert len(diffs)==2
                hits={tuple(sorted({l,r}))for l in diffs[0]for r in diffs[1]}
                minima=sorted(h for h in hits if not any(set(g)<set(h)for g in hits))
                assert sorted(map(tuple,w['support']))==minima
            assert len(minima)=={'before':0,'first':1,'second':4,'last':4}[pos]
def target(t,mode):
    a,b=t
    if mode in ('topic','both'):a={'P':'C','C':'P'}[a]
    if mode in ('order','both'):b=str(1-int(b))
    return a+b
def assess(src,block,rows,name):
    output={}
    for t in sorted(src):
        d=block[t][name]
        assert 0<=d['error']<1.e-10 and 0<=d['margin']<=d['interaction']+1.e-10
        accept=d['radius']>0 and d['margin']>EPS
        scores=d['scores']
        vals=dict(margin=d['margin'],usable=accept,zero=d['radius']==0,interaction=d['interaction'],modes={})
        for mode in MODES:
            ids=src[target(t,mode)]['rows']
            signed=[v*truth(rows[i])[name]for i,v in zip(ids,scores[mode],strict=True)]
            assert len(signed)==4 and all(map(math.isfinite,signed))
            if mode=='self':assert abs(min(signed)-d['margin'])<1.e-10
            hits=sum(v>EPS for v in signed) if accept else 0
            vals['modes'][mode]=dict(hits=hits,minimum=min(signed),passed=hits==4)
        if 'reports' in scores:
            assert name=='ask'
            assert sorted(map(int,scores['reports']))==sorted(i for i,_,_ in src[target(t,'both')]['real'])
            vals['reports']={}
            for i,v in scores['reports'].items():
                row=rows[int(i)]
                z=truth(row)*v
                assert math.isfinite(z)
                vals['reports'][row['label']]=dict(signed=z,hit=accept and z>EPS)
        output[t]=vals
    counts={}
    for mode in MODES:
        cases=[v['modes'][mode]for v in output.values()]
        counts[mode]=dict(groups=sum(r['passed']for r in cases),hits=sum(r['hits']for r in cases),worst=min(r['minimum']for r in cases))
    reports={}
    if any('reports'in v for v in output.values()):
        for style in 'RM':
            pairs={}
            for t,v in output.items():
                for code,r in v['reports'].items():
                    if code[0]==style:pairs.setdefault(code,[]).append(r['hit'])
            assert len(pairs)==4 and all(len(x)==2 for x in pairs.values())
            reports[style]=dict(hits=sum(sum(x)for x in pairs.values()),both=sum(all(x)for x in pairs.values()),by_label=pairs)
    return dict(cases=output,stats=counts,reports=reports,zero=sum(z['zero'] for z in output.values()))
def evaluate():
    plan=get('probe.plan.json')
    for nm,h in plan['code']['files'].items():assert sha(B/nm)==h
    lock=get('probe.lock.json')
    assert lock['plan']==sha(B/'probe.plan.json') and lock['output']==sha(B/'probe.scores.json')
    assert plan['utc']<=lock['utc']
    raw=get('probe.scores.json')
    rows=labels()
    assert get('judge.lock.json')['labels']==rows and set(raw)==set(K)
    detail={};gates={}
    for k in K:
        src=raw[k]['source']
        audit_input(src,k,rows)
        layers=raw[k]['values']
        assert set(layers)=={a+str(b)for a in ('before','first','second','last')for b in (0,4,8,12)}
        result={}
        for site,block in layers.items():
            assert set(block)==set(src)
            res={n:assess(src,block,rows,n) for n in NAMES}
            for n,z in res.items():
                if site.endswith('0') or (site.startswith('before')and n!='verb'):
                    assert all(r['hits']==0 for r in z['stats'].values())
                if site.endswith('0'):assert z['zero']==4
                assert bool(z['reports'])==(site.startswith('first') and n=='ask')
            result[site]=res
        detail[k]=result
        main=result['first12']['ask']
        gates[k]=dict(pass_main=main['stats']['both']['groups']==4,counts=main['stats'],real=main['reports'],
                      simple={n:result['first12'][n]['stats']['both']for n in ('group','verb')})
    return dict(pins={n:sha(B/n)for n in ['probe.plan.json','probe.lock.json','judge.lock.json']},gates=gates,results=detail)
def table(rec):
    buf=io.StringIO(newline='')
    w=csv.writer(buf,delimiter='\t',lineterminator='\n')
    w.writerow(['model','position_block','target','zero4',*[m+scale for m in MODES for scale in ('_groups4','_hits16','_min')],'R_hits8','R_both4','M_hits8','M_both4'])
    for k,sites in rec['results'].items():
        for site,block in sites.items():
            for n,r in block.items():
                x=r['stats']
                w.writerow([k,site,n,r['zero'],*[v for m in MODES for v in (x[m]['groups'],x[m]['hits'],x[m]['worst'])],
                    *[r['reports'].get(style,{}).get(q,'') for style in 'RM' for q in ('hits','both')]])
    return buf.getvalue()
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]in (['write'],['check'])
    res=evaluate()
    tab=table(res)
    file=B/'probe.tsv'
    if sys.argv[1]=='write':
        put('probe.results.json',res)
        with file.open('x',encoding='utf-8-sig',newline='') as f:f.write(tab)
    assert res==get('probe.results.json') and file.read_text(encoding='utf-8-sig')==tab
    for row in tab.splitlines():
        if row.startswith('model')or 'first12' in row or ('12\task' in row):print(row)
    print('main gates', {k:g['pass_main']for k,g in res['gates'].items()})
