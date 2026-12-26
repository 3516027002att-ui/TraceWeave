"""Index the frozen marks against publisher XML, with both paragraph coordinates."""
from pathlib import Path
import json,hashlib,sys
from collections import Counter
from lxml import etree as et
D=Path(__file__).resolve().parent
def sha(path):
    with path.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(name):return json.loads((D/name).read_bytes())
def main():
    expected={'原件逐处.json':'da86482c9098099181c5ad54e99301327eb0d9b360eb36d8a4ca2b9d69116130',
              '原件范围.json':'39088dc6d8ae02a79ecb49c44314d51a206f3a2685c73356d34d2f837cc5cb29',
              '自动选词复核.json':'9d042b2916401088cd2489a45fd77c5ae8ed5d03d9fd4c5038e4b8cf7e3be73e'}
    for name,h in expected.items():assert sha(D/name)==h
    inputs=read('原件范围.json')
    text=read('原件逐处.json')
    site=read('自动选词复核.json')['rows']
    assert len(text)==len(inputs)==33
    rows=[]
    units=[]
    for key,doc in text.items():
        f=D/inputs[key]['path']
        assert f.resolve().is_relative_to(D) and sha(f)==inputs[key]['sha']
        root=et.parse(str(f),et.XMLParser(resolve_entities=False,no_network=True))
        doi=root.xpath('string(//front/article-meta/article-id[@pub-id-type="doi"])')
        seq=root.xpath('//body//p')
        index={node:i for i,node in enumerate(seq)}
        kept=root.xpath('//body//p[(parent::body or parent::sec) and not(ancestor::fig or ancestor::table-wrap'
             ' or ancestor::table or ancestor::app or ancestor::app-group or ancestor::disp-quote or ancestor::boxed-text'
             ' or ancestor::list or ancestor::list-item or ancestor::supplementary-material or ancestor::fn'
             ' or ancestor::fn-group or ancestor::notes or ancestor::ref-list)]')
        j=0
        for r in doc['paragraphs']:
            node=kept[r['orig']]
            assert ' '.join(''.join(node.itertext()).split())==' '.join(r['text'].split()),(key,r['orig'])
            refs=node.xpath('.//xref[@ref-type="fig" or @ref-type="table"]')
            assert [x.get('rid')for x in refs]==r['targets'],(key,r['orig'])
            units.append((key,r['p'],r['orig'],index[node]))
            for m,tag in enumerate(refs):
                v=site[len(rows)]
                assert [v['doc'],v['p'],v['m'],v['object']]==[key,r['p'],m,tag.get('rid')]
                assert doc['objects'][v['gold']]['id']==tag.get('rid')
                assert tag.get('rid').startswith(doi.split('journal.')[1]+'.')
                rows.append((len(rows),key,doi,j,r['p'],m,v['at'],r['orig'],index[node],v['gold'],
                             tag.get('rid'),' '.join(''.join(tag.itertext()).split()),int(v['risk'])))
                j+=1
    assert len(rows)==637 and len(units)==408
    print('XML',len(inputs),len(units),len(rows),'different indices',sum(a!=b for _,_,a,b in units))
    print('cases',Counter(v[1]for v in rows if v[7]!=v[8]))
    print(*[rows[i] for i in (83,87,88,166,178,238,239,245,247,318,319,398,399,400,412)],sep='\n')
    header='global doc doi local p m char_start orig body_p col rid label risk'.split()
    return ('\n'.join('\t'.join(map(str,row))for row in [header,*rows])+'\n').encode()
if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in (['make'],['check'])
    out=D/'三套段号.tsv'
    data=main()
    if sys.argv[1]=='make':
        with out.open('xb')as f:f.write(data)
    assert data==out.read_bytes()
    print('OK',sha(out))
