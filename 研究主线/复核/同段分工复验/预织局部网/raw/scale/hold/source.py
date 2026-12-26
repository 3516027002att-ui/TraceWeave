"""Deterministic research-side corpus index. Every received code has an exclusion or a hash."""
from fetch_hold import *
def put(p,item):
    with p.open('x',encoding='utf8',newline='\n')as f:json.dump(item,f,ensure_ascii=False,allow_nan=False,indent=1)
def scan(write):
    assert read(A/'fetch_spec.json')==spec()
    logs=sorted(O.glob('*.jsonl'))
    events=collections.defaultdict(list)
    for p in logs:
        for line in p.read_bytes().splitlines():
            r=json.loads(line);events[r['code']].append(r)
    prev=known();docs={};drops={};n=0
    for tag,url in queries():
        seq=events[tag];f=O/(tag+'.json')
        assert seq[-1]['url']==url and seq[-1]['sha256']==digest(f)
        for j,(doi,pid,why)in enumerate(choices(prev,f.read_bytes())):
            n+=1;code=tag+str(j).zfill(2);chain=events[code];r=chain[-1]
            assert [doi,pid,why]==[r['doi'],r['pmcid'],r['skip']]
            if why:drops[code]=why;continue
            if r['status']!='ok':
                assert len(chain)>=2
                drops[code]='not_received';continue
            p=O/(code+'.xml');assert digest(p)==r['sha256']and p.stat().st_size==r['bytes']
            root=ET.parse(p).getroot()
            assert root.findtext('front/article-meta/article-id[@pub-id-type="doi"]')==doi
            b=root.find('body');ty=root.get('article-type','').strip()
            block='other_type'if ty!='research-article'else 'no_body'if b is None else 'multi_panel'if any(len(list(w.iter('table')))>1 for w in b.iter('table-wrap'))else 'unnumbered'if any(not w.get('id')for w in b.iter('table-wrap'))else None
            if block:drops[code]=block;continue
            title=''.join(root.find('front/article-meta/title-group/article-title').itertext())
            docs[code]=dict(doi=doi,source=r['sha256'],type=ty,title=title,path=p.relative_to(B.parents[3]).as_posix())
    assert len(docs)+len(drops)==n and len({v['doi']for v in docs.values()})==len(docs)
    assert not {v['doi']for v in docs.values()}&known()
    path=A/'sources.json'
    if write:put(path,docs)
    assert read(path)==docs
    rec=dict(plan=digest(A/'sample.md'),fetch=digest(A/'fetch_spec.json'),index=digest(Path(__file__)),source=digest(path),
        files={p.name:digest(p)for p in logs},catalog=n,accepted=len(docs),received=len(list(O.glob('*.xml'))),
        reasons=dict(collections.Counter(drops.values())),dropped=drops,attempts=dict(collections.Counter(t['status']for v in events.values()for t in v)))
    if write:put(A/'source_lock.json',rec)
    assert read(A/'source_lock.json')==rec
    print({k:v for k,v in rec.items()if k not in ('dropped','files')})
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]in (['write'],['check'])
    scan(sys.argv[1]=='write')
