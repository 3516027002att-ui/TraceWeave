"""Split once in document order. Do not open any numerical attachments."""
from pathlib import Path
from bs4 import BeautifulSoup,Comment,NavigableString
from urllib.parse import urljoin
import json,hashlib,sys,datetime as dt,calendar,re,unicodedata
HERE=Path(__file__).resolve().parent
SOURCE=HERE/'取文'
MONTHS=[f'{2024+i//12}-{i%12+1:02}' for i in range(3,18)]
HELD=MONTHS[3:];FREE=HELD[::3]
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(f):return json.loads(f.read_bytes())
def verify(man):
    for k,h in read(HERE/man)['files'].items():assert sha(HERE/k)==h,k
def norm(s):return ' '.join(unicodedata.normalize('NFKC',s).split())
def extract(doc,title):
    [b]=doc.select('article .release-body .field--name-body')
    for u in b.select('.panel,table,style,script,figure,svg,iframe,sup,.footnotes'):u.decompose()
    for br in b.select('br'):br.replace_with(' ')
    tags=['p','li','h2','h3','h4','h5','h6','dt','dd']
    group=[];all_nodes=set()
    for node in b.descendants:
        if not isinstance(node,NavigableString) or isinstance(node,Comment):continue
        owner=node.find_parent(tags)
        if owner is None:
            assert not norm(str(node)),str(node)[:0]
            continue
        if not group or group[-1][0] is not owner:group.append((owner,[]))
        assert id(node) not in all_nodes;all_nodes.add(id(node));group[-1][1].append(str(node))
    out=[dict(id=0,tag='title',parent=None,text=title)];addr={}
    for o,words in group:
        t=norm(''.join(words))
        if not t or t.lower().startswith('next release:'):continue
        parent=next((addr[id(w)] for w in o.parents if w.name=='li' and id(w) in addr),None)
        addr[id(o)]=len(out)
        out.append(dict(id=len(out),tag=o.name,parent=parent,text=t))
    return out
def collect():
    verify('取文前.json');verify('原件封存.json')
    links=read(SOURCE/'index.json')
    urls=[json.loads(x) for x in (SOURCE/'requests.jsonl').read_text(encoding='utf8').splitlines()]
    assert len(urls)==len(set(u['url'] for u in urls))==17
    assert all(u['status_code']==200 and u['ok'] for u in urls)
    assert sorted(links)==MONTHS
    saved={u['url']:u['sha256'] for u in urls}
    pairs=set()
    for yr,q in [('2024',3),('2025',2)]:
        doc=SOURCE/'archive'/(yr+'.html')
        url='https://www.bea.gov/news/archive?field_related_product_target_id=496&created_1='+str(q)
        assert saved[url]==sha(doc)
        for a in BeautifulSoup(doc.read_bytes(),'html.parser').select('a[href*="/news/20"]'):
            pairs.add((norm(a.get_text(' ',strip=True)),urljoin(url,a['href'])))
    out={};docs={}
    for q in MONTHS:
        e=links[q];p=SOURCE/'raw'/(q+'.html')
        assert e['sha256']==sha(p)==saved[e['url']] and not e['error']
        assert (e['title'],e['url']) in pairs
        month=calendar.month_name[int(q[5:])]
        tail=month+(' and Annual' if q[5:]=='12' else '')+' '+q[:4]
        assert e['title'].endswith(', '+tail),q
        doc=BeautifulSoup(p.read_bytes(),'html.parser')
        assert e['title'] in norm(doc.title.get_text(' ',strip=True))
        matches={(norm(a.get_text(' ',strip=True)),urljoin(e['url'],a['href'])) for a in doc.select('article a[href]')}
        stem='trad'+q[5:]+q[2:4]
        assets={}
        for suffix,label in [('xlsx','Tables Only'),('pdf','Full Release & Tables')]:
            [u]=[a for name,a in matches if name==label]
            assert re.fullmatch(r'https://www\.bea\.gov/sites/default/files/\d{4}-\d{2}/'+stem+r'(?:_0)?\.'+suffix,u),q
            assert [label,u] in e['assets'],q
            assets[suffix]=u
        out[q]=assets
        docs[q]=extract(doc,e['title'])
        # Reconstruct the entire retained text without using paragraph owners.
        b=doc.select_one('article .release-body .field--name-body')
        for n in b.select('p'):
            if norm(n.get_text()).lower().startswith('next release:'):n.decompose()
        flat=lambda s:re.sub(r'\s+','',unicodedata.normalize('NFKC',s))
        assert flat(b.get_text())==flat(''.join(x['text'] for x in docs[q][1:])),q
        assert len(b.select('li li'))==sum(x['parent'] is not None for x in docs[q]),q
        assert all(x['parent'] is None or (0<x['parent']<x['id'] and docs[q][x['parent']]['tag']=='li') for x in docs[q])
    return out,docs
if __name__=='__main__':
    assert __debug__
    out,docs=collect()
    bundle={'附件地址':out};bundle.update({'正文/'+k:v for k,v in docs.items()})
    for k,v in bundle.items():
        f=HERE/(k+'.json')
        if '--create' in sys.argv:
            f.parent.mkdir(exist_ok=True)
            with f.open('x',encoding='utf8') as w:json.dump(v,w,ensure_ascii=False,indent=1)
        assert v==read(f)
    print('docs',len(docs),'lengths',[len(doc) for doc in docs.values()])
