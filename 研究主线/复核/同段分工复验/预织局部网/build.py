"""Only reader input, no graph import. Isolate each question on a shared prefix."""
from pathlib import Path
import re,json,sys,hashlib
import xml.etree.ElementTree as ET
B=Path(__file__).resolve().parent
P=B.parent
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,x):
    with p.open('x',encoding='utf8',newline='\n')as f:json.dump(x,f,ensure_ascii=False,indent=1,allow_nan=False)
def build():
    xml=P/'后三类补取/w01.xml'
    assert sha(xml)=='3964e9e866acabc4578372a3d403e868060446126605ccc8249358bff8411647'
    paragraphs=[''.join(u.itertext())for u in ET.parse(xml).getroot().find('body').iter('p')]
    def sentences(i):
        return re.split(r'(?<=\.) (?=[A-Z])',paragraphs[i])
    segments=[]
    for i in [37,47]:
        first=paragraphs[i].removeprefix('In Eq 1, ')
        segments.extend(re.split(r'\. |, while ',first)[:3])
    assert len(segments)==6
    raw=sentences(38)[:3]+sentences(48)[:3]+sentences(50)[1:3]
    masked=[re.sub(r'α[0-9]+|\d+(?:\.\d+)?','_',s)for s in raw]
    assert all(a!=b for a,b in zip(raw,masked))
    # These extra questions are probes. Their discourse role is not inherited from the source.
    stress=[]
    for field in ['practice performance','self-confidence']:
        for a,b in [('higher','lower'),('lower','higher')]:
            first=f'the slope for {a} caste workers'
            last=f'the slope for {b} caste workers'
            stress.extend([f'For {field}, report {first}, not {last}.',
                           f'For {field}, ignore {last}, report {first}.'])
        stress.extend([f'For {field}, subtract the higher caste slope from the lower caste slope.',
                       f'For {field}, report the lower caste slope minus the higher caste slope.'])
    # Stable shuffle decouples row numbers from narrative order. Neither keys nor editions go to the reader.
    def order(v):return hashlib.sha256(v.encode()).digest()
    questions=sorted(raw+masked+stress,key=order)
    assert len(set(questions))==28
    cases=[]
    for group in (segments,segments[::-1]):
        # No passage here contains another question or answer.
        prefix='\n'.join(group)+'\n'
        slots=[];off=0
        for s in group:
            slots.append([off,off+len(s)])
            off+=len(s)+1
        assert off==len(prefix)
        for q in questions:
            cases.append(dict(text=prefix+q,spans=slots+[[off,off+len(q)]]))
    return cases
if __name__=='__main__':
    assert __debug__
    path=B/'passages.json'
    cases=build()
    if sys.argv[1:]==['write']:write(path,cases)
    else:assert sys.argv[1:]==['check']
    assert cases==json.loads(path.read_bytes())
    print(len(cases),sha(path))
    print(cases[0]['text'])
    print(*[s['text'].splitlines()[-1]for s in cases[:28]],sep='\n')
