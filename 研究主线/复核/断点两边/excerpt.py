"""Extract a frozen slice of author text, without running any material from the web page."""
from pathlib import Path
import argparse, json, hashlib
from bs4 import BeautifulSoup
HERE=Path(__file__).resolve().parent
def read(p):
    return json.loads((HERE/p).read_text('utf8'))
def digest(p):
    return hashlib.sha256((HERE/p).read_bytes()).hexdigest()
def verify(p):
    for k,d in read(p)['files'].items():
        assert digest(k)==d,(p,k)
def excerpt():
    verify('开文前.json')
    verify('来源封存.json')
    assert read('来源/meta.json')['artifacts']['chapter']['sha256']==digest('来源/rd.html')
    doc=BeautifulSoup((HERE/'来源/rd.html').read_text('utf8'),'html.parser')
    codes=doc.select('main pre')
    assert [t.sourceline for t in codes]==[564,646,664,1417,1445,1485,1586,1634,1681]
    pivot=codes[4]
    assert 'df$dui = (df$bac1 >= 0.08)' in pivot.get_text()
    paragraphs=doc.select('main section > p')
    caption,=[p for p in paragraphs if p.sourceline==1731]
    assert caption.find('em').get_text()==caption.get_text()
    assert any(caption.get_text() in n.get_text() for n in doc.select('figcaption'))
    before=[n for n in paragraphs if n.sourceline<pivot.sourceline][-12:]
    after=[n for n in paragraphs if n.sourceline>pivot.sourceline and n is not caption][:12]
    ids=[n.sourceline for n in before+after]
    assert ids==[1313,1314,1315,1316,1317,1321,1322,1323,1324,1325,1407,1408,
                 1515,1522,1523,1577,1709,1720,1732,1733,1734,1793,1794,1861],ids
    out={}
    for j,n in enumerate(before+after,1):
        for t in n.select('a[role=doc-noteref]'):
            t.decompose()
        out[str(j)]=' '.join(n.get_text().split())
    return out,ids
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    check=parser.parse_args().check
    text,ids=excerpt()
    print(ids, sum(map(len,text.values())))
    if check:
        assert read('passage.json')==text
    else:
        with (HERE/'passage.json').open('x',encoding='utf8') as f:
            json.dump(text,f,indent=1,ensure_ascii=False)
