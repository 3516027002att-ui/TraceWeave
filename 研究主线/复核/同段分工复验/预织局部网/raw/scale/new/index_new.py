"""Reference material validation. Paper identities and graph remain on research side."""
from pathlib import Path
import sys
U=Path(__file__).resolve().parent
sys.path.insert(0,str(U.parent))
from corrected import *
import publisher
def scan(live=False):
    p=U/'plos';events=collections.defaultdict(list)
    for f in sorted(p.glob('*.jsonl')):
        for line in f.read_bytes().splitlines():
            z=json.loads(line);events[z['code']].append(z)
    d={};history={};excluded=collections.Counter()
    old=set(publisher.prior);seen=set(old);items=0
    for tag,url in publisher.queries():
        if not events[tag] and live:break
        assert events[tag][-1]['url']==url and events[tag][-1]['sha256']==sha(p/(tag+'.json'))
        for j,(doi,pid,skip)in enumerate(publisher.choices(seen,(p/(tag+'.json')).read_bytes())):
            name=tag+str(j).zfill(2)
            if not events[name]and live:break
            z=events[name][-1];items+=1
            assert (doi,pid,skip)==(z['doi'],z['pmcid'],z['skip'])
            history[name]=dict(doi=doi,pid=pid,attempts=[q['status']for q in events[name]],error=[q['error']for q in events[name]if q['error']])
            row=history[name]
            if skip or z['status']!='ok':
                row['omit']=skip or 'unavailable';excluded[row['omit']]+=1
                if not skip and not live:assert len(events[name])>=2
                continue
            src=p/(name+'.xml');assert z['sha256']==sha(src)and z['bytes']==src.stat().st_size and doi not in old
            root=ET.parse(src).getroot();b=root.find('body')
            assert root.findtext('front/article-meta/article-id[@pub-id-type="doi"]')==doi
            ty=root.get('article-type','').strip()
            issue='other_type'if ty!='research-article'else 'no_body'if b is None else 'multi_panel'if any(len(list(w.iter('table')))>1 for w in b.iter('table-wrap'))else 'unnumbered'if any(not w.get('id')for w in b.iter('table-wrap'))else None
            if issue:
                row['omit']=issue;excluded[issue]+=1;continue
            d[name]=dict(path=src.relative_to(D).as_posix(),source=sha(src),type=ty,title=text(root.find('.//article-title')),doi=doi)
    assert len({q['doi']for q in d.values()})==len(d)and items==len(d)+sum(excluded.values())
    assert not set(q['doi']for q in d.values())&old
    print('catalog',items,'kept',len(d),'excluded',dict(excluded),'xml',len(list(p.glob('*.xml'))),flush=True)
    err={q for q,v in history.items()if v.get('omit')=='unavailable'}
    if err:print('failed',sorted(err))
    return d,dict(catalog=items,excluded=dict(excluded),sources=history,receipts={f.name:sha(f)for f in sorted(p.glob('*.jsonl'))},code=sha(Path(__file__)),selection=sha(U/'selection.md'),config=sha(U/'redirect.json'))
if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in (['write'],['check'],['scan'])
    docs,h=scan(sys.argv[1]=='scan')
    if sys.argv[1]!='scan':build(U,docs,['prose_first','table_first'],sys.argv[1]=='write',False,h)
