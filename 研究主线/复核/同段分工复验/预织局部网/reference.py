"""A checked local reference from the source XML. Never imported by the reader."""
from pathlib import Path
import sys,re,json,hashlib
from xml.etree import ElementTree as ET
from decimal import Decimal
from itertools import product
assert __debug__
B=Path(__file__).resolve().parent
XML=B.parent/'后三类补取/w01.xml'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def put(p,data):
    with p.open('x',encoding='utf8',newline='\n') as f:json.dump(data,f,ensure_ascii=False,indent=1,allow_nan=False)
def txt(e):return ''.join(e.itertext())
def data():
    digest=sha(XML)
    assert digest=='3964e9e866acabc4578372a3d403e868060446126605ccc8249358bff8411647'
    root=ET.parse(XML).getroot()
    doi,=[txt(e) for e in root.iter('article-id') if e.get('pub-id-type')=='doi']
    assert doi=='10.1371/journal.pone.0327299'
    body=root.find('body')
    p=list(map(txt,body.iter('p')))
    eq,=[e for e in body.iter('disp-formula') if e.get('id').endswith('.e027')]
    tab,=[e for e in body.iter('table-wrap') if e.get('id').endswith('.t004')]
    table=[[txt(c) for c in r]for r in tab.iter('tr')]
    assert table[1][1]=='All' and table[2][1]=='(1)' and table[0][1]=='Evaluation'
    nodes={};edges=[]
    def at(i,s):
        full=txt(eq) if i=='eq' else p[i]
        assert full.count(s)==1,(i,s)
        start=full.index(s)
        return dict(container=eq.get('id') if i=='eq' else i,span=[start,start+len(s)],quote=s)
    def part(i,start,end='.'):
        assert p[i].count(start)==1
        begin=p[i].index(start)
        stop=p[i].index(end,begin+len(start))
        return at(i,p[i][begin:stop])
    def add(key,kind,anchors,**attrs):
        assert anchors and key not in nodes
        nodes[key]=dict(kind=kind,anchors=anchors,**attrs)
    def edge(kind,src,to):
        assert set(src)<={*nodes} and to in nodes and to not in src
        edges.append(dict(kind=kind,inputs=src,output=to))
    add('context','model',[at(34,'confidence treatment'),at('eq',txt(eq)),at(35,p[35])],
        L0='higher caste workers',L1='lower caste workers',scale='one standard deviation',response='employer evaluation in puzzles')
    assert 'LowerCaste=0 for higher caste workers and LowerCaste=1 for lower caste workers' in p[35]
    assert p[35].count('zero mean and unit standard deviation')==2
    add('col','table_scope',[dict(container=tab.get('id'),row=i,col=1,quote=table[i][1]) for i in range(3)]+[
        at(38,'column (1) of Table 4'),at(48,'column (1) of Table 4'),at(50,'Table 4'),at(50,'column (1)')],employers='All')
    vals=[]
    for key,i,name,b,d,row,total in [('P',37,'Practice','α2','α3',5,'3.333'),('C',47,'Confidence','α4','α5',9,'2.169')]:
        j=i+1
        starts=(['the coefficient α2 represents','The coefficient α3 measures','The overall effect'] if i==37 else
                ['the coefficient α4 captures','the coefficient α5 measures','The effect of self-confidence'])
        s=[part(i,a,', while' if i==47 and n==0 else '.') for n,a in enumerate(starts)]
        assert s[2]['quote'].endswith(b+'+'+d)
        assert 'higher caste' in s[0]['quote'] and 'differential' in s[1]['quote'] and 'lower caste' in s[2]['quote']
        out=[]
        for t,(r,sym,field) in enumerate([('b',b,name),('d',d,name+'·LowerCaste')]):
            k=key+r
            assert table[row+2*t][0]==field
            cell=table[row+2*t][1]
            val=Decimal(cell.rstrip('*').replace('–','-'))
            out.append(val)
            term=sym+'i·'.join(field.split('·'))+'i'
            add(k,'definition',[s[t],at('eq',term)],symbol=sym,role='L0' if not t else 'L1-L0',variable=name)
            edge('interpret',['context'],k)
            add(k+'#','estimate',[dict(container=tab.get('id'),row=row+2*t,col=h,quote=table[row+2*t][h]) for h in [0,1]],value=str(val),field=field)
            edge('instantiate',[k,'col'],k+'#')
        vals.append(out)
        assert str(sum(out))==total
        add(key+'s','definition',[s[2]],expression=b+'+'+d,role='L1',variable=name)
        edge('symbolic_sum',[key+'b',key+'d'],key+'s')
        # End at sentence boundaries, not decimal points. The second column scope is excluded.
        sentences=re.split(r'(?<=\.) (?=[A-Z])',p[j])
        assert len(sentences)>=4
        for r,st in zip('bds',sentences[:3],strict=True):
            sig=dict(b=b,d=d,s=total)[r]
            assert sig in st,(r,st)
            anchor=at(j,st)
            assert anchor['span'][1] <= p[j].lower().index('columns (2)')
            k=key+r
            add(k+'!','report',[anchor],target=k)
            if r=='s':
                edge('numeric_sum',[key+'s',key+'b#',key+'d#'],k+'!')
            else:
                edge('report',[k+'#'],k+'!')
        q=at(50,re.split(r'(?<=\.) (?=[A-Z])',p[50])[1+(key=='C')])
        assert d in q['quote'] and str(abs(out[1])) in q['quote']
        assert ('puzzles lower' if out[1]<0 else 'more puzzle') in q['quote']
        add(key+'d*','later_comparison',[q],target=key+'d')
        edge('named_reuse',[key+'d#'],key+'d*')
    add('writer','interpretation',[part(50,'Therefore, the provision')],scope='author wording only. Neither a causal test nor proof both inputs are necessary')
    edge('cited_together',['Pd*','Cd*'],'writer')
    # Fixed text, alter proposed assignments. The sum is insensitive to the exchange.
    swaps=[]
    for i,j in product(range(2),repeat=2):
        guessed=[v[1-x] for x,v in zip([i,j],vals)]
        ok=all(v[x]+v[1-x]==Decimal(t)for x,v,t in zip([i,j],vals,['3.333','2.169']))
        swaps.append([i,j,ok,guessed[0]<0<guessed[1],guessed==[Decimal('-1.265'),Decimal('0.831')]])
    assert [sum(r[i]for r in swaps)for i in (2,3,4)]==[4,2,1]
    return dict(doi=doi,sha256=digest,coordinates='body p, tr, immediate cells and Unicode code points from 0, itertext, half open',
        scope='partial, unknown outside. No unseen claim. Directed joint edges in printed parametrization. No inference about author computation.',
        nodes=nodes,edges=edges,wrong_for_named_reuse=['Pb#','Ps!','Cb#','Cs!'],swaps_P_C_sum_sign_named=swaps)
if __name__=='__main__':
    g=data();path=B/'graph.json'
    if sys.argv[1:]==['build']:put(path,g)
    else:assert sys.argv[1:]==['check']
    assert json.loads(path.read_bytes())==g
    print(sha(path),len(g['nodes']),len(g['edges']))
    for k,n in g['nodes'].items():
        if n['kind'] in ('definition','report','later_comparison'):print(k,n['anchors'][0]['quote'])
