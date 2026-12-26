"""Produce only passages and visible coordinates. No graph, row label or answer."""
from pathlib import Path
import json,sys,re,hashlib
from itertools import product
from xml.etree import ElementTree as ET
B=Path(__file__).resolve().parent
xml=B.parent.parent/'后三类补取/w01.xml'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def get(p):return json.loads(p.read_bytes())
def put(p,data):
    with p.open('x',encoding='utf8',newline='\n')as f:json.dump(data,f,ensure_ascii=False,indent=1,allow_nan=False)
def build():
    assert sha(xml)=='3964e9e866acabc4578372a3d403e868060446126605ccc8249358bff8411647'
    p=[''.join(t.itertext())for t in ET.parse(xml).getroot().find('body').iter('p')]
    sentences=[re.split(r'(?<=\.) (?=[A-Z])',p[j])[1]for j in [38,48]]
    assert sentences[0].endswith(', with a gap of 1.265 puzzles.')
    sentences[0]=sentences[0].split(', with a gap')[0].replace('significantly smaller','smaller')+'.'
    rows=[]
    def add(pre,st,n):
        a=[[m.start(1),m.end(1)]for m in re.finditer(r'column \((\d)\)',pre)]
        assert len(a)==n and pre.endswith(' ')
        rows.append(dict(text=pre+st,spans=a+[[len(pre),len(pre+st)]]))
    def head(f,x):
        kw=['practice performance','self-confidence'][f]
        return f'For {kw} use column ({x}) of Table 4.'
    for o,a,b in product(range(2),'123','123'):
        for t in sentences:add(head(o,a)+' '+head(1-o,b)+' ',t,2)
    for t,j in product(sentences,'123'):add('In column ('+j+') of Table 4, ',t[0].lower()+t[1:],1)
    assert len(rows)==len(set(z['text']for z in rows))==42
    return sorted(rows,key=lambda d:hashlib.sha256(d['text'].encode()).digest())
if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in (['write'],['check'])
    p=B/'passages.json'
    d=build()
    if sys.argv[1:]==['write']:put(p,d)
    assert get(p)==d
    print(len(d),sha(p))
