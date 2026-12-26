"""Independent journal. Metadata-only sampling. No labels, outputs, or reference access."""
from pathlib import Path
import sys,requests,time,shutil,psutil,json,datetime,hashlib,re,collections
from urllib.parse import urlencode
import xml.etree.ElementTree as ET
P=Path(__file__).resolve().parent;X=P.parent;S=X.parent
sys.path.insert(0,str(X))
import extend_sources as prior
F=prior.f.f; R=P/'raw'
def read(f):return json.loads(f.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def put(f,d):
    with f.open('x',encoding='utf8',newline='\n')as u:json.dump(d,u,ensure_ascii=False,sort_keys=True,indent=1)
def key(s):return hashlib.sha256(s.casefold().encode()).hexdigest()
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def prior_dois():
    papers={q['doi'].lower()for z in (X,X/'extra',S/'decisions/dev',S/'decisions/test')for q in read(z/('sources.json'if z in (X,X/'extra')else 'private.json')).values()}
    assert len(papers)==1566
    return papers
query='JOURNAL:"Front Psychol" AND OPEN_ACCESS:Y AND HAS_FT:Y AND TABLE:"H1" AND TABLE:"H2" AND (TABLE:"supported" OR TABLE:"accepted" OR TABLE:"rejected" OR TABLE:"decision") AND (BODY:"mediating" OR BODY:"structural equation" OR BODY:"hypotheses")'
url=F.BASE_SEARCH+'?'+urlencode(dict(query=query,pageSize=1000,format='json',resultType='lite'))
def pins():
    return dict(url=url,cap=320,program=sha(Path(__file__)),sample=sha(P/'sample.md'),design=sha(P/'design.md'),prior=sorted(prior_dois()),filter=sha(Path(F.__file__)))
def replay():
    assert pins()==read(P/'lock.json')['pins']
    rec=collections.defaultdict(list)
    for log in sorted(R.glob('*.jsonl'),key=lambda z:z.stat().st_mtime_ns):
        for s in log.read_bytes().splitlines():rec[json.loads(s)['k']].append(json.loads(s))
    return rec
def listing():
    rows=read(R/'list.json')['resultList']['result'];assert 0<len(rows)<=1000
    seen=prior_dois();pool=[];drops={}
    for j,it in enumerate(rows):
        doi=it.get('doi','').casefold().strip();pmc=it.get('pmcid','')
        why='missing'if not(F.RE_PMCID.fullmatch(pmc)and re.fullmatch(r'10\.3389/fpsyg\.[0-9]{4}\.[0-9]+',doi))else 'known'if doi in seen else F.title_skip_reason(it.get('title',''))
        seen.add(doi)
        if why:drops[str(j)]=why;continue
        pool.append(dict(doi=doi,pmc=pmc,index=j))
    pool.sort(key=lambda d:key(d['doi']))
    for a in pool[320:]:drops[str(a['index'])]='cap'
    picked={f'w{i:03d}':a for i,a in enumerate(pool[:320])}
    assert len(picked)+len(drops)==len(rows)
    return dict(entries=len(rows),inputs=picked,excluded=drops,source=sha(R/'list.json'))
def getloc(e,route):
    if route=='pmc':return F.BASE_FT.format(e['pmc'])
    return 'https://www.frontiersin.org/journals/psychology/articles/'+e['doi']+'/xml'
def validate(payload,doi):
    if doi:
        b=ET.fromstring(payload);d=b.findtext('front/article-meta/article-id[@pub-id-type="doi"]','')
        assert d.strip().casefold()==doi and b.find('body')is not None
        return b
    assert json.loads(payload)['resultList']['result']
def request(route,tag):
    assert route in ('pmc','journal') and tag.isalnum()
    rec=replay();last=0;strikes=0;t=time.monotonic()
    session=requests.Session();session.trust_env=False
    tally=collections.Counter()
    def once(k,e):
        nonlocal strikes,last
        doi=e.get('doi','')
        path=R/(k+'.xml'if doi else 'list.json')
        addr=getloc(e,route)if doi else url
        if path.exists():
            assert rec[k][-1]['digest']==sha(path)
            return True
        if sum(r['url']==addr for r in rec[k])>=2:return False
        assert psutil.virtual_memory().available>2250*2**20 and shutil.disk_usage(R).free>16*2**30 and time.monotonic()-t<6600
        time.sleep(max(0,last+1.35-time.monotonic()))
        start=utc();status=0;err='';blob=None
        try:
            with session.get(addr,timeout=(8,32),allow_redirects=False,stream=True)as r:
                status=r.status_code
                if status!=200:raise ValueError('http')
                buf=r.raw.read(16*2**20+1,decode_content=True)
                assert 0<len(buf)<=16*2**20
                validate(buf,doi)
                blob=buf
        except Exception as ex:err=type(ex).__name__
        last=time.monotonic()
        if blob:
            with path.open('xb')as w:w.write(blob)
            strikes=0
        else:strikes+=1
        row=dict(k=k,doi=doi,url=addr,start=start,end=utc(),status=status,err=err,digest=sha(path)if blob else None,size=len(blob or b''))
        log.write(json.dumps(row)+'\n');log.flush()
        tally['ok'if blob else str(status)+'_'+err]+=1
        if strikes>=6 or status==429:raise RuntimeError((status,err,strikes))
        return bool(blob)
    with (R/(tag+'.jsonl')).open('x',encoding='utf8')as log:
        assert once('list',{})
        it=listing();f=P/'choices.json'
        if not f.exists():put(f,it)
        assert read(f)==it
        print(it['entries'],len(it['inputs']),collections.Counter(it['excluded'].values()),flush=True)
        for j,(k,e) in enumerate(it['inputs'].items()):
            once(k,e)
            if j in (0,2,5)or j%25==24:print(k,utc(),tally,psutil.virtual_memory().available//2**20,flush=True)
    print('finish',tally,flush=True)
def summary(write):
    rec=replay();it=listing();assert read(P/'choices.json')==it
    assert sha(R/'list.json')==rec['list'][-1]['digest']
    docs={};drop={}
    for k,e in it['inputs'].items():
        p=R/(k+'.xml');r=rec[k][-1]
        assert r['doi']==e['doi'] and r['url']in (getloc(e,'pmc'),getloc(e,'journal'))
        if not r['digest']:
            assert not p.exists() and len(rec[k])>=2
            drop[k]='missing';continue
        assert sha(p)==r['digest']and p.stat().st_size==r['size']
        tree=validate(p.read_bytes(),e['doi'])
        if tree.get('article-type')!='research-article':drop[k]='type';continue
        b=tree.find('body')
        if any(len(list(w.iter('table')))>1 for w in b.iter('table-wrap')):drop[k]='multi';continue
        docs[k]=dict(doi=e['doi'],pmc=e['pmc'],source=r['digest'],path=p.relative_to(S.parents[3]).as_posix())
    assert len(docs)+len(drop)==len(it['inputs'])
    f=P/'sources.json'
    if write:put(f,docs)
    assert read(f)==docs
    z=dict(choices=sha(P/'choices.json'),source=sha(f),lock=sha(P/'lock.json'),dropped=drop,files={t.name:sha(t)for t in R.glob('*.jsonl')},counts=dict(accepted=len(docs),received=len(list(R.glob('*.xml'))),**collections.Counter(drop.values())))
    if write:put(P/'source_lock.json',z)
    assert read(P/'source_lock.json')==z
    print(sha(f),z['counts'])
if __name__=='__main__':
    assert __debug__
    if sys.argv[1:] == ['lock']:
        R.mkdir()
        put(P/'lock.json',dict(utc=utc(),pins=pins()))
    elif sys.argv[1]in ('pmc','journal'):request(*sys.argv[1:])
    elif sys.argv[1:]in (['write'],['check']):summary(sys.argv[1]=='write')
    else:raise ValueError()
