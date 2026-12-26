"""Open access publication metadata and text only. No model data or questions."""
from pathlib import Path
import sys,json,hashlib,time,re,os,collections,shutil
import xml.etree.ElementTree as ET
import psutil
from urllib.parse import urlencode,urlsplit
A=Path(__file__).resolve().parent
B=A.parent
sys.path.insert(0,str(B/'new'))
from redirect import Download,f,digest,choices,prior
O=A/'raw'
terms={
'w':['workplace','employee creativity','leadership','employee engagement','work engagement','work performance','organizational support','organizational behavior','employee voice'],
's':['academic motivation','school climate','teaching effectiveness','teacher support','learning engagement','teacher efficacy','learning satisfaction','online learning'],
'c':['purchase intention','consumer behavior','brand loyalty','consumer trust','consumer engagement','customer satisfaction','customer loyalty','intention to use'],
'b':['corporate governance','digital transformation','financial inclusion','corporate innovation','institutional quality','fiscal policy','regional development'],
'g':['pro-environmental behavior','green consumption','sustainable consumption','sustainable development','green behavior','environmental awareness','environmental behavior'],
'p':['perceived social support','life satisfaction','subjective well-being','interpersonal trust','social identity','community participation','social participation']}
def read(p):return json.loads(p.read_bytes())
def known():
    old=set(prior)
    for p in sorted((B/'new/plos').glob('?.json')):
        old.update(x.get('doi','').lower()for x in read(p)['resultList']['result'])
    return old
def spec():
    return dict(program=digest(Path(__file__)),method=digest(A/'sample.md'),previous={x:digest(B/'new'/x)for x in ('gather.py','publisher.py','redirect.py')},old=sorted(known()),predicate=digest(Path(f.__file__)))
def queries():
    for c,ts in terms.items():
        expr=f.BASE_QUERY+' AND ('+' OR '.join('TITLE:"'+q+'"'for q in ts)+')'
        yield c,f.BASE_SEARCH+'?'+urlencode(dict(query=expr,format='json',pageSize=75,resultType='lite'))
def run(tag):
    O.mkdir(exist_ok=True)
    p=A/'fetch_spec.json';cfg=spec()
    if not p.exists():
        with p.open('x')as out:json.dump(cfg,out)
    assert read(p)==cfg
    session=Download();session.trust_env=False
    start=time.monotonic()
    done=[json.loads(x) for p in sorted(O.glob('*.jsonl'))for x in p.read_bytes().splitlines()]
    seen=known();hist=collections.Counter()
    last=0;strikes=0
    def one(code,url,doi='',pid='',skip=''):
        nonlocal last,strikes
        p=O/(code+('.xml'if doi else '.json'))
        rec=[r for r in done if r['code']==code]
        if rec:
            assert all((v['url'],v['pmcid'],v['doi'])==(url,pid,doi)for v in rec)
            if rec[-1]['status']=='ok':
                assert digest(p)==rec[-1]['sha256']
                return p.read_bytes()
            if skip or len(rec)>=2:return
        assert not p.exists()and time.monotonic()-start<6900 and psutil.virtual_memory().available>2100*2**20 and shutil.disk_usage(O).free>19*2**30
        data=None;err='';init=f.utc_now()
        if not skip:
            try:
                time.sleep(max(0,last+1.35-time.monotonic()))
                init=f.utc_now()
                with session.get(url,stream=True,timeout=(8,32),allow_redirects=False)as r:
                    if r.status_code!=200:raise ValueError('HTTP '+str(r.status_code))
                    data=r.raw.read(16*2**20+1,decode_content=True)
                    assert 0<len(data)<=16*2**20
                if doi:
                    q=ET.fromstring(data)
                    assert q.findtext('front/article-meta/article-id[@pub-id-type="doi"]')==doi
                else:
                    assert 0<len(json.loads(data)['resultList']['result'])<=75
            except Exception as ex:
                err=type(ex).__name__+(' '+str(ex)[:8]if isinstance(ex,ValueError)and str(ex).startswith('HTTP ')else '')
                data=None
            last=time.monotonic()
        if data:
            with p.open('xb')as w:w.write(data)
            strikes=0
        elif err:strikes+=1
        status='ok' if data else 'skip'if skip else 'error';hist[status]+=1
        f.log_entry(log,code=code,url=url,start=init,end=f.utc_now(),status=status,file=p.name if data else '',bytes=len(data or b''),sha256=digest(p)if data else '',pmcid=pid,doi=doi,skip=skip,error=err)
        log.flush()
        if strikes>=6 or 'HTTP 429'in err:raise RuntimeError(err)
        return data
    with (O/(tag+'.jsonl')).open('x',encoding='utf8')as log:
        for c,url in queries():
            data=one(c,url)
            if not data:raise RuntimeError('catalog unavailable '+c)
            for j,(doi,pid,skip)in enumerate(choices(seen,data)):
                link='https://journals.plos.org/plosone/article/file?type=manuscript&id='+doi if not skip else ''
                one(c+str(j).zfill(2),link,doi,pid,skip)
                if j%25==24:print(c,j,hist,f.utc_now(),psutil.virtual_memory().available//2**20,flush=True)
    print(hist)
if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2 and sys.argv[1].isalnum()
    run(sys.argv[1])
