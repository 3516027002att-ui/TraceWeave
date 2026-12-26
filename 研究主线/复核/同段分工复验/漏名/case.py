"""Trace one observed cascade from native text boundaries to the two XML fields."""
from pathlib import Path
from xml.etree import ElementTree as ET
from itertools import permutations
from collections import Counter
import json,sys,re,math,os
os.environ['TOKENIZERS_PARALLELISM']='false'
from tokenizers import Tokenizer
from job import F,P,sha,d,check,scores
from cue_job import TK

def words(text):
    a={w.lower()for w in re.findall('[A-Za-z]+',text)if len(w)>=4 and w!='REF'}
    return {w[:-3]+'y' if len(w)>4 and w.endswith('ies')else w[:-1]if len(w)>4 and w.endswith('s')and not w.endswith('ss')else w for w in a}
def plain(x):
    return ' '.join(''.join(x.itertext()).split())
def test():
    check()
    assert sha(TK)=='fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927'
    doc=d.read(P/'原件逐处.json')['w17']
    text=doc['paragraphs'][6]['visible']
    root=ET.parse(P/'取材/w17.xml')
    ps=root.find('.//body').findall('.//p')
    names=[o['id'] for o in doc['objects']]
    letters=[n.split('.')[-1] for n in names]
    pub=[names.index(x.get('rid'))for x in ps[39].iter('xref') if x.get('ref-type')in ('fig','table')]
    assert [letters[i]for i in pub]==['t006','t007','t007']
    assert len(names)==12 and pub==[6,11,11]
    assert 'symmetric ARDL approach is insignificant'in plain(ps[39]) and 'WLR = 23.29, p-value = 0.000'in plain(ps[39])
    assert 'WSR = 6.21, p-value = 0.019'in plain(ps[41])and 'both the short- and long-run'in plain(ps[41])
    assert 'negative and positive changes'in plain(ps[27])and 'non-linear ARDL'in plain(ps[29])
    tables={t.get('id').split('.')[-1]:[[plain(c)for c in tr]for tr in t.findall('.//tr')]for t in root.findall('.//table-wrap')}
    assert len(tables)==8
    assert tables['t006'][2]==['lnTO','0.130','0.113','1.16 [0.109]']
    assert [r[:2]for r in tables['t007'][2:4]]==[['lnTO+','-0.461'],['lnTO-','0.240']]
    assert tables['t007'][-1]==['WLR','23.25 [0.000]','WSR','6.21 [0.019]']
    fields={}
    for test in ('-0.461','0.240','23.25','23.29','WLR','WSR','6.21'):
        fields[test]=[(t,i,j)for t,rows in tables.items()for i,row in enumerate(rows)for j,v in enumerate(row)if test in v.split()]
    assert fields['-0.461']==[('t007',2,1)]and fields['0.240']==[('t007',3,1)]and not fields['23.29']
    assert fields['WLR']==[('t007',len(tables['t007'])-1,0)]
    tok=Tokenizer.from_file(str(TK))
    tok.no_truncation();tok.no_padding()
    u=tok.encode(text,add_special_tokens=False)
    assert [u.tokens[i].lstrip('Ġ')for i in [45,70]]==['symmetric','asymmetric']
    caps=[words(o['caption'])for o in doc['objects']]
    def read(z):
        docwords=words(tok.decode(u.ids[:z],skip_special_tokens=False))
        scores=[len(docwords&cc)/math.sqrt(len(docwords)*len(cc)) if docwords and cc else 0 for cc in caps]
        return scores,[i for i,x in enumerate(scores) if x>=max(scores)-1e-8]
    points=d.read(scores)[349:352]
    for k,(art,p,m,b,end,run) in enumerate(points):
        assert [art,p,m]==['w17',6,k]
        for e,ch,ok,_,_,tv in run:
            assert ok and tok.encode(text[:ch],add_special_tokens=False).ids==u.ids[:e]
            assert max(abs(x-y)for x,y in zip(read(e)[0],tv,strict=True))<1e-12
    b,end=points[1][3:5]
    assert [b,end]==[31,133]
    runs=[]
    for e in range(b,end+1):
        choice=read(e)[1]
        if not runs or runs[-1][-1]!=choice:runs.append([e-b,e-b,choice])
        else:runs[-1][1]=e-b
    assert runs==[[0,14,[6,11]],[15,39,[6]],[40,102,[6,11]]]
    sets=[read(t[5][3][0])[1]for t in points]
    assert sets==[[6,11],[6],[6,11]]
    def assignments(menus):
        return {(a,b):sum(y not in s for y,s in zip((a,b,b),menus,strict=True))for a,b in permutations(range(12),2)}
    costs=assignments(sets)
    variants={}
    for limit in range(4):
        possible=[v for v,c in costs.items()if c<=limit]
        freq=[Counter(t[j]for t in possible)for j in (0,1)]
        variants[str(limit)]=dict(num=len(possible),worst=[max(x.values())for x in freq],
                actual=[freq[i][pub[i]]for i in (0,1)],choices=[[letters[a],letters[b]]for a,b in possible]if limit==1 else [])
    assert variants['1']['worst']==[1,11]and variants['1']['num']==12
    assert set(q for q,c in costs.items()if c==0)=={(11,6)}
    broaden=assignments([[6,11]]*3)
    assert {q for q,c in broaden.items()if c==0}=={(11,6),(6,11)}
    answer=dict(publication=pub,columns=letters,fields=fields,cutoffs=runs,sets=sets,limits=variants,
                indices={str(i):[u.offsets[i],text[slice(*u.offsets[i])]]for i in (45,70)})
    return json.loads(json.dumps(answer))
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]in (['write'],['check'])
    obj=test()
    p=F/'case.json'
    if sys.argv[1]=='write':d.write(p,obj)
    assert d.read(p)==obj
    print(obj['cutoffs'],obj['limits'],obj['fields'])
