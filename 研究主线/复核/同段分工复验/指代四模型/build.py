"""Dev. One published prefix and 23 controlled sentences. No network or model."""
from pathlib import Path
from hashlib import sha256
from itertools import product
from xml.etree import ElementTree as ET
import json, sys

D=Path(__file__).resolve().parent
SRC=D.parent/'后三类补取/w19.xml'
PIN='157052ed05d37ae36c275e19a9a1948ce56ee3b15cfcbfee7f4c198851aabeae'.replace(' ','')
def data():
    raw=SRC.read_bytes()
    assert sha256(raw).hexdigest()==PIN
    p=ET.fromstring(raw).find('.//body').findall('.//p')
    s=''.join(p[27].itertext())
    assert len(s)==693 and s[391:404]=='this variable'
    names=[s[300:343],s[77:125]]
    assert names==['the ratio of private credit to total income','the ratio of bank liquid reserves to bank assets']
    prefix=s[:255]
    rows=[]
    def push(k,t,l,u,**args):
        rows.append(dict(key=k,literature=l,use=u,**args,text=t))
    for i,a in enumerate(names):
        b=s[:300]+a+s[343:364]
        assert b.endswith('is commonly chosen. ')
        push('R'+str(i),b+s[364:426],i,i)
        push('K'+str(i),b+s[364:391]+a+s[404:426],i,i)
        push('N'+str(i),b+'In this paper, this variable is employed.',i,i)
        push('D'+str(i),b+'In this paper, this variable is not employed.',i,None,denied=i)
        for j,c in enumerate(names):
            push('E'+str(i)+str(j),b+'In this paper, '+c+' is employed.',i,j)
    for x,y in product(range(2),repeat=2):
        a,b=names[x],names[1-x]
        base=prefix+'The two measures under consideration are '+a+' and '+b+'. '
        ref=['the former','the latter']
        ctx=base+s[255:300]+ref[y]+s[343:364]+'In this paper, '
        for z in range(2):
            push(f'O{x}{y}{z}',ctx+ref[z]+' is employed.',x^y,x^z,order=x,lit_slot=y,paper_slot=z)
        push(f'U{x}{y}',ctx+'one of the two is employed.',x^y,None,order=x,lit_slot=y,alternatives=[0,1])
    assert len(rows)==len(set(r['text'] for r in rows))==24
    assert rows[0]['text']==s[:426]
    qs=[form.format(n) for form in ['In the literature, for developing countries, {} is commonly chosen.',
        'In this paper, {} is employed.', 'In this paper, {} is not employed.'] for n in names]
    texts=[r.pop('text') for r in rows]
    return dict(texts=texts,queries=qs,metadata=rows,source=PIN,names=names)
if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2
    packet=data()
    path=D/'cases.json'
    payload=(json.dumps(packet,ensure_ascii=False,indent=1)+'\n').encode()
    if sys.argv[1]=='build':
        with path.open('xb')as f:f.write(payload)
    else:assert sys.argv[1]=='check'
    assert path.read_bytes()==payload
    print(path.name,len(packet['texts']),len(packet['queries']),sha256(payload).hexdigest())
