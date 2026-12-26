"""Raw paragraph stream only, no labels. Preserve all characters including decimal points."""
import re,sys,json,hashlib
from pathlib import Path
from xml.etree import ElementTree as ET
B=Path(__file__).resolve().parent
def raw():
    xml=B.parent.parent/'后三类补取/w01.xml'
    assert hashlib.sha256(xml.read_bytes()).hexdigest()=='3964e9e866acabc4578372a3d403e868060446126605ccc8249358bff8411647'
    paragraphs=[''.join(p.itertext())for p in ET.parse(xml).getroot().find('body').iter('p')]
    return '\n'.join(paragraphs[34:52])
def split(s):
    spans=[]
    last=0
    for sep in re.finditer(r'\n|(?<=[.!?]) +|, while ',s):
        if sep.start()>last:spans.append([last,sep.start()])
        last=sep.end()
    if last<len(s):spans.append([last,len(s)])
    return spans
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]in (['write'],['check'])
    text=raw()
    pack=dict(text=text,spans=split(text))
    path=B/'stream.json'
    if sys.argv[1]=='write':
        with path.open('x',encoding='utf8',newline='\n')as f:json.dump(pack,f,ensure_ascii=False,indent=1)
    assert json.loads(path.read_bytes())==pack
    print(len(pack['text']),len(pack['spans']),hashlib.sha256(path.read_bytes()).hexdigest())
