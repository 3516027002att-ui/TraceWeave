"""Fixed supplementary OA queries. Reuse the bounded local fetcher. No model materials."""
from pathlib import Path
import sys,json,hashlib,time,ssl,psutil,shutil,re,collections
from urllib.parse import urlencode
BASE=Path(__file__).resolve().parent
OLD=BASE.parents[3]/'取材'
sys.path.insert(0,str(OLD))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert digest(OLD/'fetch.py')=='6992ff5094f656058ea57652ef941c6f51ec19987aadc02189599980def73d67'
import fetch as f
f.TOTAL_TIME_LIMIT=6600
f.MIN_INTERVAL=1.25
f.OPENER=f.build_opener(f.HTTPSHandler(context=ssl.create_default_context()),f.SafeRedirectHandler())
terms={
'i':['income inequality','household income','educational inequality','educational attainment','household consumption','poverty alleviation'],
't':['urban development','public transit','public transport','urbanization','transportation','urban growth','urban mobility'],
'o':['employee performance','job satisfaction','employment','job engagement','organizational commitment','entrepreneurship'],
'e':['energy efficiency','energy consumption','green innovation','carbon emissions','environmental regulation','green finance'],
'p':['public policy','social capital','public trust','public governance','fiscal decentralization','public expenditure','social trust'],
'l':['learning motivation','academic performance','student engagement','learning outcomes','academic achievement','self-regulated learning']}
D=BASE/'articles'
prior={q['doi'].lower()for q in json.loads((BASE.parent/'researcher.json').read_bytes()).values()}
def routine():
    seen=set(prior)
    hist=collections.Counter()
    lo=100000;strikes=0
    def get(code,url,vi,reason=''):
        nonlocal lo,strikes
        suffix='.json'if len(code)==1 else '.xml'
        loc=D/(code+suffix)
        if loc.exists():
            assert any(d['code']==code and d['url']==url and d['sha256']==digest(loc)for d in done)
            return loc.read_bytes()
        if any(d['code']==code and d['url']==url for d in done): return
        assert not f.check_limits() and shutil.disk_usage(BASE).free>20*(2**30)
        lo=min(lo,psutil.virtual_memory().available//2**20)
        if reason:data,t,u,err=None,f.utc_now(),f.utc_now(),''
        else:data,t,u,err=f.fetch_url(url)
        if data:
            with loc.open('xb')as w:w.write(data)
            strikes=0
        elif err:strikes+=1
        status='ok'if data else 'skip'if reason else 'error'
        hist[status]+=1
        f.log_entry(log,code=code,url=url,start=t,end=u,status=status,file=loc.name if data else '',bytes=len(data or b''),sha256=digest(loc)if data else '',pmcid=vi.get('pmcid',''),doi=vi.get('doi',''),skip=reason,error=err)
        if strikes>=6 or 'HTTP 429'in err:raise RuntimeError(err)
        return data
    for c,phrases in terms.items():
        expr=f.BASE_QUERY+' AND ('+' OR '.join('TITLE:"'+q+'"'for q in phrases)+')'
        url=f.BASE_SEARCH+'?'+urlencode(dict(query=expr,format='json',pageSize=80,resultType='lite'))
        response=get(c,url,{})
        if not response:continue
        items=json.loads(response)['resultList']['result'][:80]
        print(c,len(items),f.utc_now(),flush=True)
        for j,it in enumerate(items):
            pid=it.get('pmcid','');doi=it.get('doi','').lower()
            why=('no_match' if not (f.RE_PMCID.fullmatch(pid) and re.fullmatch('10[.]1371/journal[.]pone[.][0-9]+',doi))else 'known'if doi in seen else f.title_skip_reason(it.get('title','')))
            seen.add(doi)
            get(c+str(j).zfill(2),f.BASE_FT.format(pid) if f.RE_PMCID.fullmatch(pid)else '',it,why)
            if j%20==19:print(c,j,hist,lo,flush=True)
    print('finished',hist,lo,flush=True)
if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2 and sys.argv[1].isalnum()
    D.mkdir(exist_ok=True)
    cfg=dict(source=digest(Path(__file__)),plan=digest(BASE/'design.md'),fetch=digest(OLD/'fetch.py'),prior=sorted(prior))
    pin=BASE/'gather.json'
    if not pin.exists():
        with pin.open('x',encoding='utf8') as out:json.dump(cfg,out)
    assert json.loads(pin.read_bytes())==cfg
    done=[json.loads(line)for p in sorted(D.glob('*.jsonl'))for line in p.read_bytes().splitlines()]
    with (D/(sys.argv[1]+'.jsonl')).open('x',encoding='utf8')as log:routine()
