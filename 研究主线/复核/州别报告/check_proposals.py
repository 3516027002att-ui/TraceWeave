"""Audit a frozen output. Pattern checks here are retrospective, not a fresh extraction."""
from pathlib import Path
import re,json,hashlib,argparse
HERE=Path(__file__).resolve().parent
def read(n):return json.loads((HERE/n).read_bytes())
def audit():
    for name in ('提议前.json','提议封存.json','核表封存.json'):
        for f,h in read(name)['files'].items():assert hashlib.sha256((HERE/f).read_bytes()).hexdigest()==h
    text=read('article.json');p=read('只读/proposal.json');w=read('表格核对.json')
    assert len(p)==12 and len(text)==24
    q={};used=[]
    for index,item in enumerate(p,1):
        assert item['id']==index and all(0<k<index for k in item['uses'])
        used.extend([[k,index] for k in item['uses']])
        [(i,s)]=item['refs']
        assert i==text[i]['id'] and text[i]['s'].count(s)==1
        pos=text[i]['s'].index(s)
        q[index]=dict(pid=i,start=pos,stop=pos+len(s),quote=s,claim=item['claim'])
    assert used==[[11,12]]
    assert [u['pid'] for u in q.values()]==[1,1,2,3,5,5,6,6,10,11,21,21]
    assert all('2024年第三季度' in q[i]['claim'] for i in range(1,11))
    titles=['实际GDP','现价GDP','现价个人收入']
    cases=[]
    for j,key in enumerate(('real','current','income')):
        m=w['metrics'][key]
        assert m['sign_bounds'][1]==0 and m['levels']['District of Columbia']['pct']>0
        rise=m['sign_bounds'][0]
        hits=[i for i,f in q.items() if titles[j] in f['claim'] and f'{rise}个州和哥伦比亚特区' in f['claim']]
        assert hits==([1] if j==0 else [])
        source=text[j+1]['s']
        assert f'increased in {rise} states and the District of Columbia' in source
        t=q[j+2];assert titles[j] in t['claim']
        assert re.search('年率',t['claim']) and 'at an annual rate' in t['quote']
        assert '增长”' in p[j+1]['limit'] and '未纳入' in p[j+1]['limit']
        record=[]
        for side,cn in [(1,'阿肯色州'),(0,'北达科他州')]:
            x,[state]=m['extrema'][side]
            assert m['levels'][state]['rank_range']==([1,1] if side==1 else [50,50])
            assert cn+('年率' if side==1 else '')+str(x)+'%' in t['claim']
            assert str(x).replace('-','–')+' percent'+(' at an annual rate' if side==1 else '')+' in '+state in t['quote']
            record.append([state,x])
        cases.append(dict(metric=key,risers=rise,rise_ids=hits,extrema=record,extreme_id=j+2))
    assert not any(u['pid'] in (13,14,15) or any(x in u['claim'] for x in ('北卡','得州','德州','卡罗来纳','科学与技术','金融','第五','第六','医疗补助')) for u in q.values())
    ranks=[]
    for i,n,j,key in [(13,'North Carolina',5,'e2C'),(14,'Texas',6,'e1N')]:
        vv=w['metrics']['income']['levels'][n]
        a=w['contributions']['e'];row=a['rows'][n]
        assert vv['rank_range']==[j,j] and row['extrema'][1][1]==[key] and row['gap_top']>.01
        assert n in text[i]['s'] and a['labels'][key].lower() in text[i]['s']
        assert ('fifth' if j==5 else 'sixth')+'-largest growth in personal income' in text[i]['s']
        assert 'leading contributor to the increase in earnings' in text[i]['s']
        ranks.append(dict(state=n,rank=j,industry=a['labels'][key],contribution=row['extrema'][1][0],submitted=[]))
    nat='United States'
    assert '3.1%' in q[5]['claim'] and w['metrics']['real']['levels'][nat]['pct']==3.1
    assert '16个组' in q[6]['claim'] and '23个行业组' in q[6]['claim']
    g=w['contributions']['g']
    assert g['rows'][nat]['signs']==[16,1,6]
    # Industry growth and sign of contribution are separate. Do not promote this check to equivalence.
    for k,r,ct,which in [(7,['Arkansas','Alabama','Mississippi'],5,1),(8,['North Dakota','Nebraska','South Dakota','Montana'],14,0)]:
        states=g['by']['g1C']['min_max'][which]
        assert set(r)<=set(states) and len(states)==ct and all(n in q[k]['quote'] for n in r)
        assert str(ct)+'个州' in q[k]['claim']
    assert 'this industry' in q[8]['quote'] and not p[7]['uses']
    ns=w['metrics']['income']['levels'][nat]
    assert ns['q3']-ns['q2']==191374 and ns['pct']==3.2
    assert '1914亿美元' in q[9]['claim'] and '3.2%' in q[9]['claim']
    assert len(w['earnings_leads'][0])==len(w['earnings_leads'][1])==47
    assert w['component_rows']['District of Columbia']['lead']==['G'] and '47个州和哥伦比亚特区' in q[10]['claim']
    for i,terms in [(11,['2024年11月20日','劳工统计局','数据质量','暂停发布','科罗拉多州','行业层面','第二季度']),
                    (12,['不可用','BEA','全行业','科罗拉多州','第二季度起','季度工资与薪金'])]:
        assert all(term in q[i]['claim'] for term in terms)
    return dict(refs=list(q.values()),used=used,metrics=cases,ranks=ranks,
                evidence_only=[6,11,12],needs_antecedent=[8],two_extremes=[2,3,4],different_units=[9])
if __name__=='__main__':
    assert __debug__
    p=argparse.ArgumentParser()
    g=p.add_mutually_exclusive_group();g.add_argument('--out',type=Path);g.add_argument('--check',type=Path)
    a=p.parse_args();out=audit()
    print(len(out['refs']),out['metrics'],out['ranks'],out['used'])
    if a.out:
        with a.out.open('x',encoding='utf8') as f:json.dump(out,f,ensure_ascii=False,allow_nan=False,indent=1)
    if a.check:assert read(a.check)==out
