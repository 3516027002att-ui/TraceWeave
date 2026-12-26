"""Read-only audit of four named addresses. Rank history and printed fields are separate."""
from pathlib import Path
from collections import defaultdict
import csv,hashlib,json,xml.etree.ElementTree as ET

D=Path(__file__).resolve().parent
def load(name,h):
    data=(D/name).read_bytes()
    assert hashlib.sha256(data).hexdigest()==h
    return data

def check():
    obj=json.loads(load('原件逐处.json','da86482c9098099181c5ad54e99301327eb0d9b360eb36d8a4ca2b9d69116130'))
    hist=json.loads(load('连续首选程序1/output/cues.json','b69fa08f93232c51fc6279b000b62f824286a074969aed83f3dd543f2c6de06e'))
    slates=json.loads(load('保留早选程序1/output/cues.json','ffeeb487c15b417de4fc32973ba46a8649b0a0dc7660d6385d5f43c92f1d859b'))
    scores=json.loads(load('后读地址程序1/output/cues.json','75745be8b5c0e38ef7efbaa78180a05c08388989ce2692055ab92f76dfc4d1a6'))
    tsv=load('三套段号.tsv','d133f99f9e62f4494d1c544222e8661c800b8f97b078027d618d66cda1e9b141')
    marks=list(csv.DictReader(tsv.decode().splitlines(),delimiter='\t'))
    assert len(marks)==len(hist)==len(slates)==len(scores)==637
    classes=defaultdict(list)
    for i,(m,v,z) in enumerate(zip(marks,hist,slates,strict=True)):
        assert int(m['global'])==i and obj[m['doc']]['objects'][int(m['col'])]['id']==m['rid']
        header,lower,upper=z[1][0]
        assert lower==upper
        key=(m['doc'],tuple(v[0]),tuple(map(tuple,v[1][1][0])),tuple(header),tuple(lower))
        classes[key].append(i)
    opposed=[]
    for key,ids in classes.items():
        actual={int(marks[i]['col']) for i in ids}
        a,b=map(set,key[-2:])
        if actual&(a-b) and actual&(b-a):opposed.append(ids)
    assert len(classes)==622 and opposed==[[147,148,149]]
    print('classes',len(classes),'opposing slate requirements',opposed)
    doc=ET.fromstring(load('取材/d04.xml','1da3f7bc04f633e423b526ab8ef25f418841f51a55c59166b5715c5e860902fe'))
    paragraphs=list(doc.find('.//body').iter('p'))
    def text(x):return ' '.join(''.join(x.itertext()).split())
    tables={x.get('id'):x for x in doc.iter('table-wrap')}
    labels=[t['id'].split('.')[-1]for t in obj['d04']['objects']]
    for i in range(147,151):
        m=marks[i]
        pid=int(m['body_p'])
        ref=[v for v in paragraphs[pid].iter('xref')if v.get('ref-type') in ('fig','table')][int(m['m'])]
        assert ref.get('rid')==m['rid'] and text(ref)==text(tables[m['rid']].find('label'))
        seq=hist[i][1][1][0]
        history=[labels[v[0]]for v in seq]
        kept,ranked,alltops=[[labels[v]for v in cols]for cols in (slates[i][1][0][0],slates[i][1][0][1],slates[i][1][2][0])]
        if i<150:
            assert history==['t010','t010','t011','t013'] and hist[i][0]==[3,4,7,19]
            assert set(kept)=={'t010','t013'} and set(ranked)=={'t011','t013'}
        else:assert history==['t013']*4
        rank=[1+sum(q>a[4][13]+1e-8 for q in a[4])for a in scores[i][5][:4]]
        if i==149:assert rank==[4,4,6,11]
        print(i,pid,text(ref),history,kept,ranked,alltops,'T12 ranks',rank)
    p={i:text(paragraphs[i])for i in (47,48,50,51,52)}
    rows={int(x[-3:]):[[text(c)for c in row]for row in t.findall('.//tr')]
          for x,t in tables.items() if 10<=int(x[-3:])<=13}
    assert [v[4]for v in rows[10][1:4]]==['0.3154','0.2672','0.4063']
    assert [v[5]for v in rows[12][1:3]]==['0.2754','0.3376']
    assert '0.0087' in p[48] and '0.0071' not in p[48]
    assert rows[11][3][0]=='β2(DE>0.3154)' and rows[11][3][1]=='0.0071***(8.5983)'
    assert rows[13][1][0]=='LagGEA' and rows[13][1][1]=='0.0087(1.193)'
    assert '0.2762' in p[50] and '0.2762' in rows[11][4][0] and '0.2762' in rows[11][5][0]
    assert '0.4063' in p[50] and '0.4063' in rows[11][6][0]
    assert '0.3376' in p[52] and '0.0085' in p[52] and rows[13][5][2].startswith('0.0085***')
    assert 'top 50 cities' in p[51] and 'two groups' in p[52]
    print('Table 10,11 DE1',rows[10][2][4],rows[11][4][0])
    print('P48 0.0087, T11',rows[11][3][:2],'T13',rows[13][1][:2])
    print('OK')

if __name__=='__main__':
    assert __debug__
    check()
