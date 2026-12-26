"""Reconstruct publication and section boundaries with lxml. No publisher labels on stdout."""
import re, json, hashlib, argparse
from pathlib import Path
from collections import Counter
from lxml import etree as ET
from urllib.parse import urlparse,parse_qs
from datetime import datetime
HERE=Path(__file__).resolve().parent
S=HERE/'原件'
W=HERE/'公开补件'
def read(path):return json.loads(Path(path).read_bytes())
def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def verify(path):
    for rel,digest in read(path)['files'].items():assert sha(Path(path).parent/rel)==digest,rel
def sources():
    for a in ('原件封存','补件封存','公开补件封存','公开补件前','资格前'):verify(HERE/(a+'.json'))
    log=read(S/'log.json')
    assert len(log['requests'])==24 and len(log['skipped'])==3
    meta={};raw={}
    for i,rec in enumerate(log['requests']):
        f=S/rec['saved_filename']
        assert sha(f)==rec['sha256'] and f.stat().st_size==rec['raw_bytes']
        assert urlparse(rec['url']).hostname=='www.ebi.ac.uk'
        if i:assert (datetime.fromisoformat(rec['utc'])-datetime.fromisoformat(log['requests'][i-1]['utc'])).total_seconds()>=1
        c=rec['category']
        if rec['kind']=='search':
            q=parse_qs(urlparse(rec['url']).query)
            assert q['pageSize']==['8'] and q['resultType']==['core']
            items=read(f)['resultList']['result']
            assert len(items)==8
            for k,row in enumerate(items):meta[c+str(k)]=row
        else:
            assert f.stem==c+str(rec['index']) and rec['url'].endswith('/'+meta[f.stem]['pmcid']+'/fullTextXML')
            if f.suffix=='.xml':
                assert rec['http_status']==200
                raw[f.stem]=f
            else:assert f.stem in ('h1','h4') and rec['http_status']==500
    assert len(raw)==19 and len(meta)==24
    assert {r['category']+str(r['index']) for r in log['skipped']}=={'h2','t0','h3'}
    for rec in read(HERE/'补件/log.json'):
        assert rec['http_status']==302 and sha(HERE/'补件'/rec['saved_filename'])==rec['sha256']
    for rec in read(W/'log.json'):
        k=rec['code'];f=W/(k+'.xml')
        assert rec['status']==200 and k not in raw and rec['saved_filename']==f.name
        assert f.stat().st_size==rec['raw_bytes'] and sha(f)==rec['sha256']
        raw[k]=f
    assert set(raw)==set(meta)-{'h3'} and len({r['doi'] for r in meta.values()})==24
    for k,f in raw.items():
        row=meta[k]
        doc=parse(f)
        assert row['license']=='cc by' and row['isOpenAccess']=='Y'
        assert doc.findtext('./front/article-meta/article-id[@pub-id-type="doi"]')==row['doi']
    return meta,raw
def parse(path):
    return ET.parse(str(path),parser=ET.XMLParser(load_dtd=False,no_network=True,resolve_entities=False,remove_comments=True,remove_pis=True)).getroot()
def outside(node,blocked):
    return all(a.tag not in blocked for a in node.iterancestors())
def text(x,hide=()):
    if x is None:return ''
    out=[x.text or '']
    for c in x:
        if c.tag not in hide:out.append(text(c,hide))
        out.append(c.tail or '')
    return ''.join(out)
def words(s):return re.findall('[a-zA-Z]+',s)
OMIT={'fig','table-wrap','table','disp-formula','inline-formula','formula','xref','ext-link'}
EXCLUDED={'fig','table-wrap','table','app','app-group','disp-quote','boxed-text','list','list-item','supplementary-material','fn','fn-group','notes','ref-list'}
def collect(doc):
    b=doc.find('body')
    if b is None:return [],[],[],[],0
    candidates=[p for p in b.iter('p') if p.getparent().tag in ('sec','body') and outside(p,EXCLUDED)]
    ps=[p for p in candidates if len(words(text(p,OMIT)))>=8]
    first=next((s for s in b.iter('sec') if re.search(r'\b(results?|findings?)\b',text(s.find('title')),re.I)),None)
    start=next((n for n,p in enumerate(ps) if first is not None and first in p.iterancestors()),len(ps)//2-12)
    start=max(0,min(len(ps)-24,start))
    objects=[e for e in b.iter('fig','table-wrap') if outside(e,{'fig','table-wrap','app','app-group','supplementary-material'})]
    return candidates,ps,objects,ps[start:start+24],start
def links(win,objs):
    lookup={e.get('id'):e.tag for e in objs if e.get('id')}
    for i,p in enumerate(win):
        for x in p.iter('xref'):
            if x.get('ref-type') not in ('fig','table') or not outside(x,EXCLUDED):continue
            expected='fig' if x.get('ref-type')=='fig' else 'table-wrap'
            for rid in x.get('rid','').split() or ['']:
                yield i,rid,lookup.get(rid)==expected,x
def rules(doc):
    _,ps,objs,win,_=collect(doc)
    lang=doc.get('{http://www.w3.org/XML/1998/namespace}lang','en').lower()
    ids=[e.get('id') for e in objs]
    net={(i,j) for i,j,ok,x in links(win,objs) if ok}
    flags={'kind':doc.get('article-type')=='research-article','en':lang=='en' or lang.startswith('en-'),
           'paragraphs':len(ps)>=24,'wordmin':sum(len(words(text(p,OMIT))) for p in ps)>=900,
           'objects':4<=len(objs)<=36,'unique':all(ids) and len(set(ids))==len(ids),
           'caption':all(len(words(text(o.find('caption'))))>=3 for o in objs),
           'window':len({i for i,j in net})>=3 and len({j for i,j in net})>=3}
    return [k for k,v in flags.items() if not v]
def report():
    meta,raw=sources()
    topic=read(HERE/'目录审查.json')
    assert set(topic['candidates'])|set(topic['excluded'])==set(meta)
    fail={k:rules(parse(f)) for k,f in raw.items()}
    keys=[k for k in topic['candidates'] if not fail[k]]
    def split(keys):
        by={c:sorted(k for k in keys if k.startswith(c)) for c in 'hti'}
        return dict(develop=[g[0] for g in by.values() if g],hold=[k for g in by.values() for k in g[1:3]],beyond=[k for g in by.values() for k in g[3:]])
    return dict(failed=fail,**split(keys),without_recovery=split([k for k in keys if raw[k].parent==S]),doi={k:meta[k]['doi'] for k in keys})
def cli(fn):
    q=argparse.ArgumentParser()
    m=q.add_mutually_exclusive_group()
    m.add_argument('--check',type=Path)
    m.add_argument('--out',type=Path)
    a=q.parse_args()
    value=fn()
    if a.check:assert value==read(a.check)
    elif a.out:
        with a.out.open('x',encoding='utf8')as f:json.dump(value,f,ensure_ascii=False,allow_nan=False,indent=2)
    print('verified',fn.__name__)
if __name__=='__main__':cli(report)
