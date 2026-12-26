"""Only read public files. No model submissions. Paths are relative to this directory."""
from pathlib import Path
from collections import Counter
import os,sys,re,hashlib
from dispatch import sha,read,write,seal,verify,R,free
from render import document,origin,summary,words,et,ancestry
from fetch import BASE
from stream_public import PUB,CDN
from frame import compute
os.chdir(R)
def article(k):
    return document(origin(k),main=True)
def network(rows,closed):
    log={}; unfinished=[]
    for k,r in rows.items():
        if r['exclude']:continue
        log[k]={}
        for source in ['epmc','plos']:
            p=R/source/(k+'.json')
            xml=p.with_suffix('.xml')
            if not p.exists():
                unfinished.append(k)
                break
            stat=read(p)
            assert stat['doi']==r['doi'] and stat['code']==k
            url=BASE+r['pmc']+'/fullTextXML' if source=='epmc' else f'https://{PUB}/plosone/article/file?id='+r['doi']+'&type=manuscript'
            assert stat['url']==url and stat['end']>=stat['begin']
            log[k][source]=dict(ok=stat['ok'],status=stat.get('status'),error=stat.get('error'),bytes=xml.stat().st_size if xml.exists() else None)
            if stat['ok']:
                assert sha(xml)==stat['sha256'] and stat['size']==xml.stat().st_size and stat['status']==200
                assert stat['host'] in (['www.ebi.ac.uk'] if source=='epmc' else [PUB,CDN])
                if source=='epmc':assert not (R/'plos'/p.name).exists()
                break
    if closed:
        assert not unfinished,unfinished
        for src in ['epmc','plos']:
            seen={p.stem for p in Path(src).glob('*.json')}
            assert seen=={k for k in log if src in log[k]}
            assert all(p.stem in seen for p in Path(src).glob('*.xml'))
    return log,unfinished
def info(k,r):
    xml=origin(k)
    if not xml:return {'reason':'unavailable'}
    tree=et.parse(str(xml),et.XMLParser(resolve_entities=False,no_network=True,load_dtd=False))
    ids={t.get('pub-id-type'):words(t) for t in tree.findall('./front/article-meta/article-id')}
    assert r['doi']==ids.get('doi','').lower(),k
    if xml.parent.name=='epmc':
        assert ids.get('pmcid',ids.get('pmc','')).removeprefix('PMC')==r['pmc'][3:], (k,list(ids))
    journal=[words(t) for t in tree.findall('./front/journal-meta/journal-id')]
    assert 'plosone' in journal or 'PLoS One' in journal or 'PLoS ONE' in journal, (k,journal)
    b=tree.find('body')
    inner=[z.get('id') for z in b.iter('fig','table-wrap') if ancestry(z)&{'fig','table-wrap','p','fn','supplementary-material'}]
    a=article(k)
    assert a['doi']==r['doi']
    stat=summary(a)
    ids_missing={p:v for p,v in a['refs'].items() if not v or '?' in v}
    fields=dict(source=xml.parent.name,title=a['full']['TITLE'],related=a['related'],
                nested=inner,unresolved=ids_missing,table_paras=[p for p,v in a['refs'].items() if any(z[0]=='T' for z in v)],
                table_anchors=sum(len([v for v in g if v[0]=='T']) for g in a['refs'].values()),
                xrefs=sum(1 for v in b.iter('xref') if v.get('ref-type')=='table'),
                headings=[words(t.find('title')) for t in b.findall('sec')][-6:],
                articlelinks=[i for i,t in a['full'].items() if re.search(r'(?:10\.1371|doi\.org/[^\s]*pone\.|journals\.plos\.org/)',t,re.I)],
                unreadable=[i for i,t in a['full'].items() if '[formula not available]' in t],
                rows={t:len(v['rows']) for t,v in a['tables'].items()},**stat)
    return fields
def fetch_files():
    return [Path(x) for x in ['取件前.json','题录前.json','原件前.json','取件启动记录.md','取件续接.jsonl','receive.py','render.py','screen.py']]+[p for f in ['epmc','plos'] for p in sorted(Path(f).glob('*')) if p.is_file()]
def check(take=False):
    for f in ['取件前.json','题录前.json','原件前.json']:verify(f)
    rows=compute()
    assert rows==read('目录.json')
    rec,todo=network(rows,take)
    stats={}
    print('catalog',len(rows),'eligible',len(rec),'pending',len(todo),'available',free())
    for k in rec:
        if not origin(k) or k in todo:continue
        if free()<150:raise RuntimeError('memory')
        d=stats[k]=info(k,rows[k])
        odd={z:d[z] for z in ['nested','unresolved','articlelinks','related','unreadable'] if d[z]}
        print(k, d['source'], d['size'], d['hits'],d['reason'] or (''.join('BGS'[d['rank']])),','.join(d['repeat']),','.join(d['group']),odd or '')
    print('accepted XML',len(stats),'screen',dict(Counter(d['reason'] or 'ok' for d in stats.values())))
    if take:
        detail=dict(requests=rec,stats=stats)
        if Path('原件后.json').exists():
            verify('原件后.json')
            assert detail==read('结构.json')
        else:
            write('结构.json',detail)
            seal('原件后.json',[*fetch_files(),Path('结构.json')])
if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in (['--inspect'],['--close'])
    check(sys.argv[1]=='--close')
