"""Common facilities to check only archived material, with no network or model calls."""
import argparse,json,re
from pathlib import Path
from collections import Counter
from excerpt import HERE,read,digest,verify,excerpt,BeautifulSoup
import numpy as np
def main(fn):
    assert __debug__
    p=argparse.ArgumentParser()
    opts=p.add_mutually_exclusive_group()
    opts.add_argument('--out',type=Path)
    opts.add_argument('--check',type=Path)
    a=p.parse_args()
    v=json.loads(json.dumps(fn(),ensure_ascii=False,allow_nan=False))
    if a.out:
        with a.out.open('x',encoding='utf8') as f:json.dump(v,f,indent=1,ensure_ascii=False,allow_nan=False)
    if a.check:
        assert read(a.check)==v
def page():
    verify('来源封存.json')
    return BeautifulSoup((HERE/'来源/rd.html').read_text('utf8'),'html.parser')
def tables():
    def txt(e):
        return ' '.join(e.get_text().split()).replace('−','-').replace(',','')
    return [[[txt(c) for c in tr.select('td,th')] for tr in table.select('tr')] for table in page().select('figure table') if 1523<table.sourceline<1861]
def data():
    for s in ('接收前','数据前','原数据封存'):
        verify(s+'.json')
    import pandas as pd
    path=HERE/'原数据/hansen_dwi.dta'
    assert digest(path)==read('原数据/data_info.json')['sha256']
    cols=['Alcohol1','Alcohol2','bac1','bac2','white','male','aged','acc','recidivism']
    df=pd.read_stata(path,convert_categoricals=False,columns=cols)
    assert len(df)==214558 and not df.isna().any().any()
    for i in (1,2):
        v=df['Alcohol'+str(i)].to_numpy()
        b=df['bac'+str(i)].to_numpy()
        assert b.dtype==np.float32 and np.array_equal(b,(v.astype(float)/1000).astype(np.float32))
        assert np.array_equal(np.rint(b.astype(float)*1000),v)
    return df
def check_text():
    for s in ('接收前','首读前','范围前','首读封存','范围封存'):
        verify(s+'.json')
    text,ids=excerpt()
    assert text==read('passage.json')
    for f in ('自由提议.txt','抽范围.txt'):
        assert digest(f)==digest('../快餐店的两种对照/'+f)
    prop=read('首读/proposal.json')
    rg=read('范围/ranges.json')
    result={}
    def span(p,q,limit):
        assert 0<len(q)<=limit and q in text[p]
        offsets=[i for i in range(len(text[p])) if text[p].startswith(q,i)]
        return [p,ids[int(p)-1],len(q),offsets]
    assert len({s['id'] for s in prop['steps']})==len(prop['steps'])<=24
    steps={}
    links=[]
    for s in prop['steps']:
        assert s['evidence'] and s['claim']
        steps[s['id']]=[span(p,q,160) for p,q in s['evidence']]
        for u,r,d in s['uses']:
            assert r and d
            links.append([u,s['id']])
    assert all(a in steps and a!=b for a,b in links)
    result.update(steps=steps,links=links,paths=len(prop['paths']),open=len(prop['open']))
    result['ranges']=[span(z['p'],z['quote'],250) for z in rg['items']]
    result['skipped']=[span(z['p'],z['quote'],250) for z in rg['skipped']]
    observed=Counter((a['scope'],a['var'],a['unit'],a['time'],a['lo'],a['lc'],a['hi'],a['hc']) for a in rg['items'])
    result['groups']=[[list(k),v] for k,v in observed.items()]
    # This comparison flags repeated numbers at different named uses, not a gold graph.
    repeated=[a for a in rg['items'] if a['lo']=='0.08']
    result['repeated']=[[v['p'],v['role'],v['time']] for v in repeated]
    result['char_count']=sum(map(len,text.values()))
    print(len(steps),sum(map(len,steps.values())),len(links),len(result['ranges']),len(result['skipped']),len(observed))
    return result
if __name__=='__main__':main(check_text)
