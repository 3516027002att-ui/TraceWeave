"""Resolve the local task from the equation and table after proposals. No scorer imports the key."""
import sys,re,math,itertools,json
from collections import Counter
from xml.etree import ElementTree as ET
from decimal import Decimal as D
from make import B,xml,sha,get,put
def labels():
    assert sha(xml)=='3964e9e866acabc4578372a3d403e868060446126605ccc8249358bff8411647'
    assert sha(B/'seal.json')=='603e0290a8b22f99e69de854e23fa4dd7eb2d51c7055f9ccf5583c785c71976f'
    for name,dig in get(B/'seal.json')['pins']['files'].items():assert sha(B.parent.parent.parent/name)==dig
    body=ET.parse(xml).getroot().find('body')
    text=lambda v:''.join(v.itertext())
    table,=[e for e in body.iter('table-wrap')if e.get('id').endswith('.t004')]
    equation,=[text(e)for e in body.iter('disp-formula')if e.get('id').endswith('.e027')]
    ps=[text(e)for e in body.iter('p')]
    assert 'in the confidence treatment' in text(table.find('caption')) and 'LowerCaste=1 for lower caste workers'in ps[35]
    cells=[[text(c)for c in row]for row in table.iter('tr')]
    assert cells[1][:4]==['Employers','All','Higher caste','Lower caste'] and cells[2][1:4]==['(1)','(2)','(3)']
    obj={}
    for idx,case in enumerate(get(B/'passages.json')):
        s=case['text']
        if s.startswith('In column'):continue
        h1,h2,phrase=s.split('. ',2)
        headers=[];cols=[]
        for h in [h1,h2]:
            m=re.fullmatch(r'For (practice performance|self-confidence) use column \(([123])\) of Table 4',h)
            assert m
            headers.append('P' if m[1]=='practice performance'else 'C')
            cols.append(int(m[2]))
        assert sorted(headers)==['C','P']
        coef,=re.findall('α[0-9]+',phrase)
        field,=re.findall(coef+r'([A-Za-z]+)i·LowerCastei',equation)
        row,=[j for j,v in enumerate(cells)if v[0]==field+'·LowerCaste']
        assert field in ('Confidence','Practice')and field.lower() in phrase.lower()
        target=field[0]
        pos=headers.index(target)
        col=cols[pos]
        value=D(cells[row][col].rstrip('*').replace('–','-'))
        assert (value>0 and 'stronger' in phrase)or(value<0 and 'smaller'in phrase)
        # Word retrieval ignores the coefficient and its position.
        exact=[i for i,k in enumerate((h1,h2))if k.split(' use column')[0][4:] in phrase]
        lex,=[i for i,k in enumerate((h1,h2))if re.search(r'practice|confidence',k)[0] in phrase]
        obj[str(idx)]=dict(field=field,row=row,order=''.join(headers),target=target,cols=cols,correct=col,position=pos,
                employer=cells[1][col],signed=str(value),lexical=lex,exact=exact[0]if len(exact)==1 else None)
    assert len(obj)==36 and all(v['lexical']==v['position']for v in obj.values())
    return obj
def grid(obj):
    return {o+t:{k:v for k,v in obj.items()if v['order']==o and v['target']==t}for o in ['PC','CP']for t in 'PC'}
def keys(observations,name):
    trials={}
    for count in (0,1,2):
        for fields in itertools.combinations(range(2),count):
            permitted={}
            for row in observations:
                obs=tuple(row['cols'][j]for j in fields)
                val=(int(D(row['signed'])>0)if name=='sign'else row[name])
                permitted.setdefault(obs,set()).add(val)
            trials[fields]=sum(len(s)>1 for s in permitted.values())
    return [list(f)for f,n in trials.items()if not n and all(m for h,m in trials.items()if set(h)<set(f))]
def evidence(obj):
    out={}
    for tag,g in grid(obj).items():
        entries=list(g.values())
        assert len(entries)==9
        assert {tuple(r['cols'])for r in entries}==set(itertools.product([1,2,3],repeat=2))
        pos,={t['position']for t in entries}
        out[tag]={name:keys(entries,name)for name in ('sign','employer','signed','correct')}
        assert out[tag]==dict(sign=[[]],employer=[[pos]],signed=[[pos]],correct=[[pos]])
    return out
def decide(row):
    assert all(math.isfinite(z)for z in row)
    winners=[j for j,t in enumerate(row)if t>=max(row)-1e-8]
    return winners[0]if len(winners)==1 else None
def tally(key,mapping,position):
    assert set(key)==set(mapping)
    t={};bymode=Counter();roles=Counter()
    for i,r in key.items():
        vals=mapping[i]
        assert len(vals)==(2 if position else 3)
        a=decide(vals)
        pred=(r['cols'][a]if position else a+1)if a!=None else None
        same=r['cols'][0]==r['cols'][1]
        label='same' if same else 'different'
        status='abstain' if pred==None else 'ok'if pred==r['correct']else 'other'if pred in r['cols']else 'absent'
        bymode[label+'_'+status]+=1
        if status=='ok'and not same:roles[r['order']+r['target']]+=1
        if position and a==r['position']:bymode[label+'_position']+=1
        t[i]=[a,pred,status]
    return dict(unequal=bymode['different_ok'],equal=bymode['same_ok'],by_tag=dict(roles),counts=dict(bymode),items=t)
def movement(key,bygroup):
    report={}
    for tag,rows in grid(key).items():
        q=bygroup[str(min(map(int,rows)))]
        hit,={r['position']for r in rows.values()}
        assert len(q)==2
        obs=[]
        for slot,items in enumerate(q):
            pairs=set()
            assert len(items)==9
            for a,b,dist,dot in items:
                i,j=rows[str(a)],rows[str(b)]
                assert i['cols'][slot]<j['cols'][slot] and i['cols'][1-slot]==j['cols'][1-slot]
                assert dist>=0 and all(math.isfinite(x)for x in (dist,dot))
                pairs.add((a,b))
            assert len(pairs)==9
            obs.append(dict(mean2=math.fsum(z[2]for z in items)/9,dot=math.fsum(z[3]for z in items)/9,aligned=sum(z[3]>1e-8 for z in items)))
        a,b=obs[hit],obs[1-hit]
        report[tag]=dict(relevant=a,irrelevant=b,bigger=a['mean2']>b['mean2'])
    return report
def baseline(key):
    result={}
    for name,position in [('first',lambda r:0),('last',lambda r:1),('text',lambda r:r['lexical']),('exact',lambda r:r['exact'])]:
        mat={i:[int(j==position(r))for j in range(2)]for i,r in key.items()}
        result[name]=tally(key,mat,True)
    assert [t['unequal']for t in result.values()]==[12,12,24,12]
    assert [t['equal']for t in result.values()]==[12,12,12,6]
    assert [t['counts']['same_position']for t in result.values()]==[6,6,12,6]
    return result
def score():
    obj=labels()
    assert get(B/'key.json')==seal()
    report=dict(key=sha(B/'key.json'),results={})
    for m in ('qwen','dec','bloom','smol'):
        path=B/(m+'.proposals.json')
        lock=B/(m+'.proposals.lock.json')
        assert get(lock)==dict(seal=sha(B/'seal.json'),guard=sha(B/(m+'.guard.json')),score=sha(path))
        raw=get(path)
        c={k:tally(obj,v,False)for k,v in raw['columns'].items()}
        a={k:tally(obj,v,True)for k,v in raw['positions'].items()}
        shift={k:movement(obj,v)for k,v in raw['shifts'].items()}
        assert not any(v['unequal']or v['equal']for k,v in c.items()if k.startswith('h0_'))
        assert len(c)==48 and len(a)==6 and len(shift)==16
        main=c['h12_w1_cal']
        condition=main['unequal']==24 and all(v['bigger']for v in shift['h12_w1'].values())
        report['results'][m]=dict(lock=sha(lock),columns=c,positions=a,shifts=shift,passes=condition)
    return report
def seal():
    obj=labels()
    return dict(files={p.name:sha(p)for p in [B/'seal.json',B/'grade.py',B/'grade.before.txt',B/'passages.json',B/'make.py']},
         source=sha(xml),reference=obj,sets=evidence(obj),text=baseline(obj))
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]in (['seal'],['key'],['write'],['check'])
    if sys.argv[1]in ('seal','key'):
        data=seal()
        if sys.argv[1]=='seal':
            assert not any(B.glob('*.start.json'))
            put(B/'key.json',data)
        assert data==get(B/'key.json')
        print('scope',data['sets'],'base',[(k,v['unequal'],v['equal'])for k,v in data['text'].items()])
    else:
        result=score()
        if sys.argv[1]=='write':put(B/'results.json',result)
        assert result==get(B/'results.json')
        for k,v in result['results'].items():
            print(k,v['passes'],v['columns']['h12_w1_cal']['counts'],'max',max(q['unequal']for q in v['columns'].values()))
            print('address',[(key,r['unequal'])for key,r in v['positions'].items()])
            print('motion',v['shifts']['h12_w1'])
