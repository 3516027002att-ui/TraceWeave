"""Build development contrasts from a single published paragraph."""
import re,sys,hashlib,json
from itertools import product
from pathlib import Path
from xml.etree import ElementTree as ET
D=Path(__file__).resolve().parent
P=D.parent
def build():
    p=P/'后三类补取/w01.xml'
    assert hashlib.sha256(p.read_bytes()).hexdigest()=='3964e9e866acabc4578372a3d403e868060446126605ccc8249358bff8411647'
    body=ET.parse(p).getroot().find('body')
    ps=list(body.iter('p'))
    s=''.join(ps[47].itertext())
    intro='In Eq 1, '
    assert s.startswith(intro)
    a,b,c=s.removeprefix(intro).split('. ',2)
    base,diff=a.split(', while ')
    assert base.startswith('the coefficient α4 captures')and diff.startswith('the coefficient α5 measures')
    assert b.endswith('α4+α5')and c.startswith('If there')
    texts=[];design=[];terms=['α4','α5']
    def push(k,x,y,z,t):
        if t not in texts:texts.append(t)
        design.append([k,x,y,z,texts.index(t)])
    for x,y,z in product(range(2),repeat=3):
        left,right=terms[x],terms[1-x]
        clauses=[base.replace(terms[0],left),diff.replace(terms[1],right)]
        d=intro+clauses[y]+', while '+clauses[1-y]+'.'
        w=b[:-5]+terms[x^z]+'+'+terms[1^(x^z)]+'.'
        both=d+' '+w
        if not (x or y or z):assert both==s[:len(both)]
        if z==0:push('D',x,y,0,d)
        push('S',x,y,z,both)
        push('A',x,y,z,w)
        push('X',x,y,z,' '.join(re.sub('α[45]','',both).split()))
        push('E',x,y,z,' '.join(re.sub(r'α[45](?:\+α[45])?','',both).split()))
    assert len(texts)==18 and len(design)==36
    quests=[f'The coefficient {t} {tail}.'for tail in [
      'captures the effect of higher caste workers’ self-confidence on employer evaluations',
      'measures the differential effect of self-confidence on employer evaluations between lower caste and higher caste workers']for t in terms]
    return dict(texts=texts,queries=quests,design=design,raw=s,roles=terms)
if __name__=='__main__':
    v=build()
    path=D/'cases.json'
    if sys.argv[1:]==['write']:
        with path.open('x',encoding='utf8')as f:json.dump(v,f,ensure_ascii=False,indent=1)
    else:assert sys.argv[1:]==['check']
    assert v==json.loads(path.read_bytes())
    print(len(v['texts']),len(v['design']),v['texts'][1])
