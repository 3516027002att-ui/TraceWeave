"""Small contrast on two printed strings. The controlled replacements are not candidate corrections."""
from decimal import Decimal as N
import hashlib,itertools,os,sys
from pathlib import Path
import xml.etree.ElementTree as ET
import psutil
os.environ['TOKENIZERS_PARALLELISM']='false'
from tokenizers import Tokenizer

D=Path(__file__).resolve().parent
TK=Path("D:/model/OpenO1/Qwen/Qwen3.5-0.8B-Base/dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68/tokenizer.json")

def plain(x):
    return ' '.join(''.join(x.itertext()).split())

def inputs():
    xml=(D/'取材/d04.xml').read_bytes()
    assert hashlib.sha256(xml).hexdigest()=='1da3f7bc04f633e423b526ab8ef25f418841f51a55c59166b5715c5e860902fe'
    root=ET.fromstring(xml)
    pars=[plain(p)for p in root.find('.//body').iter('p')]
    tables={int(t.get('id')[-3:]):[[plain(c) for c in row]for row in t.findall('.//tr')] for t in root.iter('table-wrap')}
    p=pars[48]
    assert 'column (1)' in p and 'β1 equals 0.0034' in p and 'β2 increases to 0.0087' in p
    assert '0.3154' in p and 'government' in pars[16] and 'green energy adoption (GEA)' in pars[51]
    assert any('UMEit−1' in plain(x) and 'DEit≤'in plain(x)for x in root.iter('disp-formula'))
    u,v=tables[11],tables[13]
    assert u[1][0]==v[1][0]=='LagGEA' and v[1][1]=='0.0087(1.193)'
    assert u[2][:2]==['β1(DE≤0.3154)','0.0034*(1.9836)'] and u[3][:2]==['β2(DE>0.3154)','0.0071***(8.5983)']
    assert 'Traditional manufacturing' in v[0][2]
    assert v[4][0]=='β1(DE≤0.3376)' and v[5][0]=='β2(DE>0.3376)'
    assert v[4][2].startswith('0.0029*(') and v[5][2].startswith('0.0085***(')
    assert tables[10][2][4]=='0.2672' and tables[10][2][5]=='(0.2509, 0.2818)'
    assert '0.2762' in u[4][0] and '0.2762' in pars[50]
    assert tables[10][3][4]=='0.4063' and '0.4063' in u[6][0] and '0.4063' in pars[50]
    return p,u[3][1]

def minimal(rows):
    # Enumerate all subsets of the varying original positions, irrespective of answer identity.
    masks=[]
    for n in range(5):
        for ids in itertools.combinations(range(4),n):
            if any(set(v)<=set(ids)for v in masks):continue
            if all(any(x[i]!=rows[0][0][i] for i in ids) or q==rows[0][1] for x,q in rows):masks.append(ids)
    return [''.join('ABCD'[i]for i in ids) or '-' for ids in masks]

def main():
    p,t=inputs()
    with TK.open('rb')as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()=='fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927'
    enc=Tokenizer.from_file(str(TK))
    enc.no_padding()
    enc.no_truncation()
    def ids(s):return tuple(enc.encode(s,add_special_tokens=False).ids)
    def render(a,b):return (ids(p.replace('0.0087',a)),ids(t.replace('0.0071',b)))
    base=render('0.0087','0.0071')
    for x in ['0.0087','0.0071']:
        hi=N(x)
        print('published branch',x,'rise',hi-N('0.0034'),'level advantage',hi-N('0.0085'),
              'rise advantage',hi-N('0.0034')-(N('0.0085')-N('0.0029')))
    for pool in [('0.0087','0.0071','0.0085'),('0.0087','0.0071','0.0085','0.0077')]:
        cases=[('0.0087','0.0071')]+[r for r in itertools.product(pool,repeat=2)if r!=('0.0087','0.0071')]
        strings=[render(*r)for r in cases]
        assert all(tuple(map(len,v))==tuple(map(len,base))for v in strings)
        locs=[(k,i)for k,seq in enumerate(base) for i,init in enumerate(seq)if any(x[k][i]!=init for x in strings)]
        tokens=[tuple(row[k][i]for k,i in locs)for row in strings]
        assert len(locs)==4 and len(set(tokens))==len(cases)
        assert all(''.join(enc.decode([v])for v in ids_)==x[-2:]+y[-2:]for ids_,(x,y)in zip(tokens,cases,strict=True))
        print('versions',len(cases),'indices [P48,cell] from 0',locs,'ids',tokens[0])
        tests={
            'both higher':lambda a,b:min(a,b)>N('0.0034'),
            'both rises smaller':lambda a,b:max(a,b)-N('0.0034')<N('0.0085')-N('0.0029'),
            'disagreement':lambda a,b:a!=b,
            'straddle':lambda a,b:min(a,b)<N('0.0085')<max(a,b),
            'as printed in P48':lambda a,b:a,
            'as printed in T11':lambda a,b:b,
            'both attributed':lambda a,b:(a,b)}
        for label,op in tests.items():
            rows=[(tok,op(N(a),N(b))) for tok,(a,b) in zip(tokens,cases,strict=True)]
            print(label,minimal(rows))
    print('peak MiB',psutil.Process().memory_info().peak_wset//2**20)
if __name__=='__main__':
    assert __debug__ and len(sys.argv)==1
    main()
