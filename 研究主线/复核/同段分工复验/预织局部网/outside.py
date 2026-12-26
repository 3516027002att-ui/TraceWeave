"""A candidate pool with no answer. Post-screen source check, not a new blind task."""
import re,sys,copy
from xml.etree import ElementTree as ET
from join import B,C,sha,read,put,saved
def text(node):return ''.join(node.itertext())
def locate(sentence,refs,tables):
    pat=r'In column \((\d+)\), the coefficient of ([A-Za-z]+) is significantly (negative|positive)\.'
    m=re.fullmatch(pat,sentence)
    if not m or len(set(refs))!=1 or refs[0]not in tables:return None
    rid=refs[0]
    rows,foot=tables[rid]
    if 'Significance levels of 10%, 5%, and 1% are denoted by *, **, and ***, respectively.' not in foot:return None
    names=[(i,s.index('('+m[1]+')')) for i,s in enumerate(rows)if s.count('('+m[1]+')')==1 and
           sum(bool(re.fullmatch(r'\(\d+\)',a))for a in s)>1]
    if len(names)!=1:return None
    h,j=names[0]
    hits=[i for i,r in enumerate(rows)if i>h and r[0]==m[2]]
    if len(hits)!=1 or len(rows[hits[0]])<=j:return None
    i=hits[0]
    cell=rows[i][j]
    value=re.fullmatch(r'([–−+-]?\d+\.\d+)(\*{1,3})',cell)
    if not value:return None
    n=float(value[1].replace('–','-').replace('−','-'))
    if not n or (n<0)!=(m[3]=='negative'):return None
    return dict(field=m[2],column=j,row=i,rid=rid,header=h,print=cell,stars=len(value[2]),value=n)
def scan(body):
    tables={r.get('id'):([[text(c)for c in row] for row in r.iter('tr')],
            ' '.join(text(z)for z in r.iter('table-wrap-foot')))for r in body.iter('table-wrap')}
    out=[]
    for i,p in enumerate(body.iter('p')):
        ids=[x.get('rid')for x in p.iter('xref')if x.get('ref-type')=='table']
        s=text(p)
        for m in re.finditer(r'(?:^|(?<=\. ))(.+?\.)(?=\s|$)',s):
            q=m[1]
            result=locate(q,ids,tables)
            if result:out.append(dict(paragraph=i,span=list(m.span(1)),quote=q,source=result))
    return tables,out
def run(kind):
    src=B.parent/'后三类补取/w01.xml'
    assert sha(src)=='3964e9e866acabc4578372a3d403e868060446126605ccc8249358bff8411647'
    body=ET.parse(src).getroot().find('body')
    tables,hits=scan(body)
    r,=hits
    s=r['quote']
    h=r['source']
    rid=h['rid']
    assert r['paragraph']==42 and h['field']=='LowerCaste' and rid.endswith('t005')
    assert (h['print'],h['row'],h['column'])==('–0.473**',3,1)
    p=list(body.iter('p'))[r['paragraph']]
    assert 'Practice·LowCaste'in text(p) and 'Practice·LowerCaste'in [z[0]for z in tables[rid][0]]
    negative={}
    for tag,t in [('no_stars',s.replace('(1)','(3)')),('missing',s.replace('LowerCaste','UnseenField')),
                 ('negate',s.replace('is significantly','is not significantly')),('sign',s.replace('negative','positive'))]:
        assert t!=s
        negative[tag]=locate(t,[rid],tables) is None
    for label,refs in [('missing_ref',[]),('mixed_ref',[rid,rid+'other'])]:
        negative[label]=locate(s,refs,tables) is None
    for label,val in [('blank',''),('stripped','–0.473')]:
        db=copy.deepcopy(tables)
        db[rid][0][h['row']][h['column']]=val
        negative[label]=locate(s,[rid],db) is None
    db=copy.deepcopy(tables)
    db[rid][0].append(db[rid][0][h['row']])
    negative['ambiguous']=locate(s,[rid],db) is None
    follow=locate(s.replace('(1)','(2)'),[rid],tables)
    assert all(negative.values())and follow['print']=='–0.647*'
    stream=read(C/'text.json')['candidates']
    i,=[k for k,q in enumerate(stream['text'])if q==s]
    assert i not in stream['target']
    pool=[j for j in stream['definition']if j<i]
    assert all('practice performance' in stream['text'][j] for j in pool)
    assert len(pool)==3
    path,lock=saved(kind)
    assert sha(path)==read(lock)['output']
    data=read(path)
    assert i in data['gates']['expanded']
    picks={}
    for k,methods in data['proposals'].items():
        choices={method:v[i]['roles']['only'] for method,v in methods.items()}
        assert all(q is None or q in pool for q in choices.values())
        picks[k]=dict(choices=choices,abstain=[m for m,j in choices.items()if j is None])
    assert picks['text']['choices']==dict(word=8,symbol=None,rule=None)
    return dict(src=sha(src),pins={q.relative_to(B).as_posix():sha(q)for q in [B/'outside.md',B/'outside.py',C/'text.json',lock]},
        hits=hits,fragment=i,candidates=pool,table5row=tables[rid][0][h['row']][:4],follow=follow,negatives=negative,picks=picks)
if __name__=='__main__':
    assert __debug__ and len(sys.argv)==3 and sys.argv[1]in ('write','check')and sys.argv[2]in ('text','all')
    result=run(sys.argv[2])
    f=B/('outside.'+sys.argv[2]+'.json')
    if sys.argv[1]=='write':put(f,result)
    assert result==read(f)
    print(result['hits'],len(result['negatives']),{k:v['abstain']for k,v in result['picks'].items()})
