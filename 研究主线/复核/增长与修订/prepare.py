"""Flatten the release body in reading order. Count every source text node once."""
from links import HERE,verify,build,sha,read
from bs4 import BeautifulSoup,Comment,NavigableString
from urllib.parse import urljoin
import re,unicodedata,json,sys
ROOT=HERE/'补件'
def norm(s):
 s=unicodedata.normalize('NFKC',s)
 return ' '.join(s.split())
def extract(page):
    doc=BeautifulSoup(page,'html.parser')
    [body]=doc.select('article .release-body .field--name-body')
    for el in body.select('table,script,style,svg,noscript,sup,figure,iframe'):el.decompose()
    for br in body.select('br'):br.replace_with(' ')
    blocks=['p','li','h2','h3','h4','h5','h6']
    # Split paragraphs in a list without duplicating a parent or appending its children to it.
    chunks=[];addresses={id(a):i+1 for i,a in enumerate(body.select(','.join(blocks)))}
    for s in body.descendants:
        if not isinstance(s,NavigableString) or isinstance(s,Comment):continue
        owner=s.find_parent(blocks)
        if owner is None or id(owner) not in addresses:continue
        addr=addresses[id(owner)]
        if not chunks or chunks[-1][0]!=addr:chunks.append([addr,owner,[]])
        chunks[-1][-1].append(str(s))
    rows=[dict(id=0,tag='title',parent=None,text=norm(doc.title.get_text(' ',strip=True)))]
    parents={};cut=False
    for addr,owner,pieces in chunks:
        text=norm(''.join(pieces))
        if not text:continue
        if owner.name in ('h2','h3') and text.lower() in ('related interactive data tables','related data tables'):cut=True
        if cut:continue
        if owner.find_parent(id='Notice') or text.startswith('Next release:'):continue
        if owner.find_parent(class_='footnote') or owner.find_parent(class_='footnotes'):continue
        if text.startswith(('1. Percent changes in quarterly','1. Percent changes in the quarterly')):continue
        parent=next((parents[id(x)] for x in owner.parents if x.name=='li' and id(x) in parents),None)
        rows.append(dict(id=len(rows),tag=owner.name,parent=parent,text=text))
        parents[id(owner)]=len(rows)-1
    return rows
def data():
    verify('原件封存.json');verify('补件前.json')
    idx=read(ROOT/'index.json');manifest=build()
    lines=[json.loads(x) for x in (ROOT/'requests.jsonl').read_text(encoding='utf8').splitlines()]
    assert len(lines)==len({i['url'] for i in lines})==33
    assert set(idx)==set(manifest)
    out={}
    for k,origin in manifest.items():
        v=idx[k];page=ROOT/(k+'.html');pdf=ROOT/(k+'.pdf')
        assert v['url']==origin['url'] and not v['error']
        assert sha(page)==v['html_sha256'] and sha(pdf)==v['pdf_sha256']
        assert pdf.read_bytes().startswith(b'%PDF-')
        assert v['pdf'].endswith('gdp'+k[5]+'q'+k[2:4]+('-3rd.pdf' if k[-1]=='3' else '-2nd.pdf'))
        source=BeautifulSoup(page.read_bytes(),'html.parser')
        anchors={urljoin(v['url'],a['href']) for a in source.select('a[href]')}
        assert v['pdf'] in anchors and set(v['xlsx'])<=anchors
        if k[-1]=='3':
            out[k[:6]]=extract(page.read_bytes())
    return out

if __name__=='__main__':
    d=data()
    for k,rows in d.items():
        print(k,len(rows),sum(len(r['text']) for r in rows),sum(1 for r in rows if r['parent'] is not None))
        p=HERE/'正文'/(k+'.json')
        if '--create' in sys.argv:
            p.parent.mkdir(exist_ok=True)
            with p.open('x',encoding='utf8') as f:json.dump(rows,f,ensure_ascii=False,indent=1)
        assert rows==read(p)
