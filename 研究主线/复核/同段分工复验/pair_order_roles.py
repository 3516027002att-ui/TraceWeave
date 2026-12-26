"""Two development witnesses. Reorder intact XML links without changing captions; no new forward pass."""
from copy import deepcopy
import csv
from fractions import Fraction as F
from pathlib import Path
from xml.etree import ElementTree as ET
from os.path import commonprefix
from itertools import product
from cue_verify import parse, digest
from cue_job import TK
from tokenizers import Tokenizer

D=Path(__file__).resolve().parent
PINS={
'取材/t16.xml':'e8256a8af7b34206d363fff27c2ee243c3e8977f88b9b6bd61185754b6baa9fc',
'取材/s16.xml':'4dc3ac1d55a107db0c3c1f5b574f9898f53dc973948e3a173571893c3b3e80f6',
'原位续接/pack.json':'659791a56e3423fd14abfbcb683852047d12ef1bce1a8312ac9a41566e933ce6',
'三套段号.tsv':'d133f99f9e62f4494d1c544222e8661c800b8f97b078027d618d66cda1e9b141',
'后读地址程序1/output/cues.json':'75745be8b5c0e38ef7efbaa78180a05c08388989ce2692055ab92f76dfc4d1a6',
'文字并列程序1/output/cues.json':'889cfb4e49d72a043ed44480e8527c4601645cddaa72b3991077952b271e7087',
'同篇换位复核.json':'64e37072f2e8d96d1a60f44b4ef77c5b6c37358fef6576706024d7eac4e990ed'}
assert __debug__ and all(digest(D/n)==h for n,h in PINS.items())
assert digest(TK)=='fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927'
tokenizer=Tokenizer.from_file(str(TK))
tokenizer.no_padding()
tokenizer.no_truncation()
pack=parse(D/'原位续接/pack.json')
raw=parse(D/'后读地址程序1/output/cues.json')
sel=parse(D/'文字并列程序1/output/cues.json')
with (D/'三套段号.tsv').open(encoding='utf8')as f:
    marks=list(csv.DictReader(f,delimiter='\t'))

def norm(para):
    # Deliberately limited to the actual structures here. All replacement applies to both versions.
    p=deepcopy(para)
    for el in list(p):
        if el.tag=='xref':
            ref=el.get('ref-type')
            assert ref in ('table','fig','supplementary-material')
            el.text=' [REF] ' if ref!='supplementary-material' else ' '
    return ' '.join(''.join(p.itertext()).replace('Figs ','').replace('Tables ','').split())

def picks(i):
    return [(frozenset((a,c)),F(1,len(sel[i])*len(methods[-1][0])))
            for a,_,methods in sel[i] for c in methods[-1][0]]

def check(i):
    r,s=marks[i:i+2]
    d=r['doc']
    assert d==s['doc'] and r['p']==s['p'] and r['m']=='0' and s['m']=='1'
    tree=ET.parse(D/'取材'/(d+'.xml'))
    p=tree.find('.//body').findall('.//p')[int(r['body_p'])]
    q=deepcopy(p)
    a,b=q.findall('./xref')[:2]
    assert (a.get('rid'),b.get('rid'))==(r['rid'],s['rid'])
    assert a.tail==' and ' and a.get('ref-type')==b.get('ref-type')
    a.attrib,b.attrib=b.attrib,a.attrib
    a.text,b.text=b.text,a.text
    assert (a.get('rid'),b.get('rid'))==(s['rid'],r['rid'])
    x,y=norm(p),norm(q)
    assert x==y==pack[d]['p'][int(r['p'])]
    assert ''.join(p.itertext())!=''.join(q.itertext())
    masked=tokenizer.encode(x,add_special_tokens=False).ids
    assert masked==tokenizer.encode(y,add_special_tokens=False).ids
    ids=[tokenizer.encode(''.join(para.itertext()),add_special_tokens=False).ids for para in (p,q)]
    assert len(ids[0])==len(ids[1])
    diff=[k for k,(m,n) in enumerate(zip(*ids,strict=True))if m!=n]
    assert len(diff)==2
    print(d,i,'original token differences',[(k,[tokenizer.decode([t[k]])for t in ids])for k in diff])
    pair=tuple(int(m['col'])for m in (r,s))
    captions=[pack[d]['f'][c]for c in pair]
    print('caption common prefix',len(commonprefix(captions)))
    for j in [i,i+1]:
        e=raw[j][5][3][0]
        print(j,tokenizer.decode(masked[:e],skip_special_tokens=False))
    for ordered in (pair,pair[::-1]):
        u=v=w=both=F(0)
        for (left,f),(right,g) in product(picks(i),picks(i+1)):
            mass=f*g
            u+=mass*(ordered[0]in left)
            v+=mass*(ordered[1]in right)
            w+=mass*(set(ordered)<=left|right)
            both+=mass*(ordered[0]in left and ordered[1]in right)
        print('target',ordered,'first, second, union, both bound',u,v,w,both)
        if i==502:assert (u,v,w,both)==(1 if ordered==pair else F(1,4),0,F(1,4),0)
        else:assert (u,v,w,both)==((1,1,1,1) if ordered==pair else (F(1,3),0,1,0))

def donors():
    data=parse(D/'同篇换位复核.json')['results']
    for gate,divisions in data.items():
        for label,group in divisions.items():
            cells=group['cells']
            def c(i,j):return F(cells[str(i)]['matrix'][str(j)])
            gains={}
            for doc,ids in group['groups'].items():
                edge=sum((c(i,i)+c(j,j)-c(i,j)-c(j,i)for i in ids for j in ids if i<j),F(0))
                gains[doc]=edge/len(ids)
            nonzero={k:str(v)for k,v in gains.items()if v}
            total=sum(gains.values())
            assert total==F(group['scores']['original'][0])-F(group['scores']['selfAllowed'][0])
            if gate=='zero':
                assert nonzero=={'w18':'1/21','t16':'7/16'}
                assert [i for i,item in cells.items() if len(set(item['matrix'].values()))>1]==['364','502']
            print(label,gate,nonzero,total)
if __name__=='__main__':
    check(502)
    check(611)
    donors()
