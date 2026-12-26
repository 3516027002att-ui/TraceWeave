"""Researcher only. Obtain both private anchor lists from the original XML before recording."""
import hashlib,json,re,sys,time
from pathlib import Path
from xml.etree import ElementTree as ET
B=Path(__file__).resolve().parent
N=B.parent
C=N/'continuous'
D=N.parent/'后三类补取'
K=('qwen','dec','bloom','smol')
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_bytes())
def write(p,x):
    with p.open('x',encoding='utf8',newline='\n')as f:json.dump(x,f,indent=1,ensure_ascii=False,allow_nan=False)
def utc():return time.strftime('%FT%TZ',time.gmtime())
def text(el):return ''.join(el.itertext())
def docs():
    data={}
    for code,a,b,h in [('w01',34,52,'3964e9e866acabc4578372a3d403e868060446126605ccc8249358bff8411647'),
                        ('w19',27,37,'157052ed05d37ae36c275e19a9a1948ce56ee3b15cfcbfee7f4c198851aabeae')]:
        path=D/(code+'.xml')
        assert sha(path)==h,(code,sha(path))
        root=ET.parse(path).getroot()
        pp=[text(p) for p in root.find('body').iter('p')]
        origins=[]
        s='\n'.join(pp[a:b])
        for j in range(a,b):
            start=sum(len(w)+1 for w in pp[a:j])
            end=start+len(pp[j])
            assert s[start:end]==pp[j]
            origins.append([j,start,end])
        entry=dict(doi=next(v.text for v in root.findall('.//article-id') if v.get('pub-id-type')=='doi'),
                   source=h,paragraphs=origins,text=s)
        if code=='w01':assert s==read(C/'stream.json')['text']
        data[code]=entry
    return data
def private():
    data=docs()
    for code,entry in data.items():
        s=entry['text']
        spans=[];last=0
        for m in re.finditer(r'\n|(?<=[.!?]) +|, while ',s+'\n'):
            if m.start()>last:spans.append([last,m.start()])
            last=m.end()
        if code=='w01':assert spans==read(C/'stream.json')['spans']
        else:assert len(spans)==64
        rows=[]
        for i,(l,r) in enumerate(spans):
            (j,u,v),=[g for g in entry['paragraphs']if g[1]<=l<r<=g[2]]
            rows.append(dict(index=i,p=j,local=[l-u,r-u],span=[l,r],quote=s[l:r]))
        entry['rows']=rows
        del entry['text']
    j=read(N/'join.all.checked.json')['targets']
    initial=read(C/'text.plan.json')['addresses']['edges']
    assert len(j)==10 and len(initial)==8
    a=data['w01']
    a['singles']={t:[v['target'],v['definition']]for t,v in j.items()}
    assert all(a['singles'][k]==v for k,v in initial.items())
    assert a['singles']['Pg']==[18,9] and a['singles']['Cg']==[56,49]
    a['joint']={'practice_addends':[15,13,14],'confidence_addends':[55,53,54],'cited_together':[61,59,60]}
    a['qualification']='Printed component reports, not necessary reasoning. Confidence difference magnitude absent at 54. Numerical sum also needs table 4. Two later comparisons jointly cited.'
    assert '1.338' in a['rows'][53]['quote'] and 'α5' in a['rows'][54]['quote'] and '2.169' in a['rows'][55]['quote']
    assert '1.265' in a['rows'][59]['quote'] and '0.831' in a['rows'][60]['quote']
    assert 'Therefore,'in a['rows'][61]['quote']
    root=ET.parse(D/'w19.xml').getroot()
    tab={t.get('id')[-4:]:t for t in root.find('body').iter('table-wrap')}
    corr=[[text(c)for c in r] for r in tab['t002'].iter('tr')]
    assert [corr[i][1]for i in (0,2,3)]==['Private Cr. of Banks (%GDP)','-0.827','-0.874']
    assert corr[3][2]=='0.656' and corr[2][0]=='Gini Coefficient'and corr[3][0]=='Head Count Ratio'
    g=[[text(c)for c in r] for r in tab['t003'].iter('tr')]
    assert g[0]==['Causality','Lag Values','p-value'] and len(g)==7
    f,i,p='Private Credit of Banks (%GDP)','Gini Coefficient','Headcount Index'
    directions=[(f,i),(f,p),(i,f),(i,p),(p,i),(p,f)]
    values=['0.011*','0.000*','0.058**','0.100**','0.000*','0.572']
    assert g[1:]==[[u+' → '+v,'2',y]for (u,v),y in zip(directions,values,strict=True)]
    note=tab['t003'].find('.//fn')
    assert note.get('id')=='t003fn001'
    assert all(z.get('rid')==note.get('id') for z in tab['t003'].iter('xref')if z.get('ref-type')=='table-fn')
    b=data['w19']
    q=[r['quote']for r in b['rows']]
    assert text(note.find('p'))==q[60] and '%5' in q[60]and '%10'in q[60]
    for idx,needle in [(1,'private credit'),(2,'this variable'),(7,'headcount ratio'),(8,'zero for the headcount'),(13,'P0'),
                       (14,'Gini coefficient'),(29,'X → Y'),(32,'negative correlation'),(33,'close to 1'),(34,'This is also true'),
                       (52,'0.011'),(53,'Granger cause'),(54,'The same holds'),(55,'0.058'),(56,'two-way'),(58,'not rejected'),
                       (59,'one-way'),(61,'is not the Granger cause')]:assert needle in q[idx],(idx,q[idx])
    assert 'does not meet'in q[55]and '0.10'in q[55]and '0.05'in q[52]
    b['singles']={'paper_choice':[2,1],'magnitude_subject':[33,32],'forward_claim':[53,52],
                  'omitted_predicate':[54,53],'reverse_test_scope':[55,54],'direction_detail':[61,59]}
    b['joint']={'same_correlation':[34,32,33],'two_way_claim':[56,53,54]}
    b['correlation']=dict(table=2,col=1,rows=[corr[2][:3],corr[3][:3]],strength='negative, high absolute magnitude, not identical values')
    b['granger']=dict(table=3,lag=2,meaning='predictive, not structural',header=g[0],records=g[1:],note=q[60],
      setup=[1,2,13,14,29],forward=dict(row=1,test=52,claim=53,threshold='0.05',printed_reject=True),
      reverse=dict(row=3,test=55,claim=54,threshold='0.10',printed_reject=True,conflict='does not meet vs printed p < 0.10'),
      joint=dict(compares=[53,54],conclusion=56),uncertain=dict(mention=58,possible_rows=[4,5],ties='0.100** rounding unknown'),
      later=dict(mention=59,clarifies=61,reported_rows=[2,6],warning='p=.572 alone does not establish absence'))
    b['qualification']='Source links, not unique proofs. Clause 55 explains the prior reverse claim. The preferred anchors are in reading order even for explanations printed later. Suppressed table rows and notes are not separate text inputs.'
    for v in data.values():
        assert all(len(row)==len(set(row)) and all(j<row[0] for j in row[1:])for row in [*v['singles'].values(),*v['joint'].values()])
    return data
if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in (['write'],['check'])
    r=private()
    if sys.argv[1]=='write':write(B/'private.json',r)
    assert read(B/'private.json')==r
    print(sha(B/'private.json'),{m:[len(v['rows']),len(v['singles']),len(v['joint'])] for m,v in r.items()})
