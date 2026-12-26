"""Same queries and ordered DOIs. Publisher manuscript XML, separate provenance and receipts."""
from gather import BASE,prior,terms,digest,f,D
from urllib.parse import urlencode
from xml.etree import ElementTree as ET
import json,re,time,sys,psutil,shutil,collections,requests
O=BASE/'plos'
def queries():
    for c,ts in terms.items():
        expr=f.BASE_QUERY+' AND ('+' OR '.join('TITLE:"'+q+'"'for q in ts)+')'
        yield c,f.BASE_SEARCH+'?'+urlencode(dict(query=expr,format='json',pageSize=80,resultType='lite'))
def choices(seen,raw):
    for item in json.loads(raw)['resultList']['result'][:80]:
        doi=item.get('doi','').lower();pid=item.get('pmcid','')
        reason='no_match' if not(f.RE_PMCID.fullmatch(pid) and re.fullmatch('10[.]1371/journal[.]pone[.][0-9]+',doi))else 'known' if doi in seen else f.title_skip_reason(item.get('title',''))
        seen.add(doi)
        yield doi,pid,reason
def run(tag):
    start=time.monotonic()
    done=[json.loads(x)for p in sorted(O.glob('*.jsonl'))for x in p.read_bytes().splitlines()]
    seen=set(prior);hist=collections.Counter()
    session=requests.Session();session.trust_env=False
    last=0.;strikes=0
    def one(code,url,doi='',pid='',skip=''):
        nonlocal last,strikes
        ext='.xml' if len(code)>1 else '.json'
        p=O/(code+ext)
        old=[a for a in done if a['code']==code]
        if old:
            assert all([a['doi'],a['pmcid'],a['url']]==[doi,pid,url] for a in old)
            if old[-1]['status']=='ok':
                assert digest(p)==old[-1]['sha256']
                return p.read_bytes()
            if skip or len(old)>=2:return
        data=None;err=''
        assert not p.exists()and time.monotonic()-start<7200 and psutil.virtual_memory().available>2100*2**20 and shutil.disk_usage(O).free>20*2**30
        init=f.utc_now()
        if not skip:
            try:
                if code=='i'and (D/'i.json').exists():
                    data=(D/'i.json').read_bytes()
                    assert json.loads((D/'a.jsonl').read_bytes().splitlines()[0])['sha256']==digest(D/'i.json')
                else:
                    time.sleep(max(0,last+1.3-time.monotonic()))
                    init=f.utc_now()
                    with session.get(url,stream=True,timeout=(7,25),allow_redirects=False)as r:
                        if r.status_code!=200:raise ValueError('HTTP '+str(r.status_code))
                        data=r.raw.read(16*2**20+1,decode_content=True)
                        assert 0<len(data)<=16*2**20
                if doi:
                    root=ET.fromstring(data)
                    assert root.findtext('front/article-meta/article-id[@pub-id-type="doi"]')==doi
                else:assert json.loads(data)['resultList']['result']
            except Exception as exc:
                data=None;err=type(exc).__name__+' '+str(exc)[:150]
            last=time.monotonic()
        if data:
            with p.open('xb') as w:w.write(data)
            strikes=0
        elif err:strikes+=1
        status='ok'if data else 'skip'if skip else 'error'
        hist[status]+=1
        f.log_entry(log,code=code,url=url,start=init,end=f.utc_now(),status=status,file=p.name if data else '',bytes=len(data or b''),sha256=digest(p)if data else '',pmcid=pid,doi=doi,skip=skip,error=err)
        if strikes>=6 or 'HTTP 429'in err:raise RuntimeError(err)
        return data
    with (O/(tag+'.jsonl')).open('x',encoding='utf8')as log:
        for c,url in queries():
            data=one(c,url)
            if not data:raise RuntimeError('directory failure: no reordering')
            for j,(doi,pid,skip)in enumerate(choices(seen,data)):
                v='https://journals.plos.org/plosone/article/file?type=manuscript&id='+doi if not skip else ''
                one(c+str(j).zfill(2),v,doi,pid,skip)
                if j%20==19:print(c,j,hist,f.utc_now(),psutil.virtual_memory().available//2**20,flush=True)
    print('completed',hist)
if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2 and sys.argv[1].isalnum()
    O.mkdir(exist_ok=True)
    cfg={n:digest(BASE/n)for n in ('design.md','gather.json','gather.py','publisher.py')}
    p=BASE/'publisher.json'
    if not p.exists():
        with p.open('x')as w:json.dump(cfg,w)
    assert json.loads(p.read_bytes())==cfg
    run(sys.argv[1])
