"""Fetch public journal metadata and first-attempt XML. No article assessment."""
import hashlib,json,re,sys,time,psutil
from datetime import datetime,timezone
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import build_opener,HTTPRedirectHandler,Request
from urllib.error import HTTPError

BASE='https://www.ebi.ac.uk/europepmc/webservices/rest/'
TERMS={'a':['green innovation','environmental regulation'],
       'b':['corporate governance','financial inclusion'],
       'c':['gender wage','gender pay','labor force participation','female employment'],
       'd':['educational inequality','education policy','academic performance','cognitive skills']}
BASEQ='JOURNAL:"PLoS One" AND OPEN_ACCESS:Y AND HAS_FT:Y AND FIRST_PDATE:[2019-01-01 TO 2025-12-31]'
M=2**20
def utc():return datetime.now(timezone.utc).isoformat()
class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,*a,**k):return None
opener=build_opener(NoRedirect)
def directory(k):
    query=BASEQ+' AND ('+' OR '.join('TITLE:"'+w+'"' for w in TERMS[k])+')'
    return BASE+'search?'+urlencode(dict(format='json',pageSize=16,resultType='core',query=query))
def reserve():
    if time.monotonic()-tic>2020 or psutil.virtual_memory().available<2600*M or psutil.Process().memory_info().rss>280*M:
        raise RuntimeError('limit')
def record(obj):
    log.write(json.dumps(obj,ensure_ascii=False)+'\n')
    log.flush()
def fetch(code,url,file,**kw):
    reserve()
    assert url.startswith(BASE) and not Path(file).exists()
    row=dict(code=code,url=url,begin=utc(),file=file,**kw)
    data=None
    try:
        with opener.open(Request(url, headers={'User-Agent':'ResearchEvidence/1.0 (article text comparison)'}),timeout=26) as resp:
            raw=resp.read(16*M+1)
            if len(raw)>16*M:raise ValueError('length')
            with Path(file).open('xb') as f:f.write(raw)
            row.update(status=resp.status,size=len(raw),sha256=hashlib.sha256(raw).hexdigest())
            data=raw
    except HTTPError as e:row.update(status=e.code)
    except Exception as e:row.update(status='failed',reason=type(e).__name__)
    row.update(end=utc())
    record(row)
    time.sleep(1.25)
    return data
def skip(title):
    return re.search(r'\b(correction|retraction|retracted|corrigendum|erratum|meta.analysis|protocol|systematic review|bibliometric|scoping review|pathogens?|virology|virus|malware|cryptography|cryptographic|cyberattacks?)\b',title,re.I)
if __name__=='__main__':
    assert __debug__
    tic=time.monotonic()
    seen=set(json.loads(Path('old.json').read_bytes()))
    got=attempts=0
    with open('log.jsonl','x',encoding='utf8') as log:
        ranks={}
        for k in TERMS:
            raw=fetch(k,directory(k),k+'.json')
            attempts+=1
            if not raw:continue
            try:ranks[k]=json.loads(raw)['resultList']['result'][:16]
            except (KeyError,ValueError):continue
        for k,records in ranks.items():
            for i,r in enumerate(records):
                reserve()
                code=f'{k}{i:02}'
                doi=r.get('doi','').lower()
                pmc=r.get('pmcid','')
                reason=('doi' if not re.fullmatch(r'10\.1371/journal\.pone\.\d+',doi) else
                        'id' if not re.fullmatch('PMC[0-9]+',pmc) else
                        'duplicate' if doi in seen else
                        'title' if skip(r.get('title','')) else None)
                seen.add(doi)
                if reason:
                    record(dict(code=code,doi=doi,pmc=pmc,skip=reason))
                    continue
                data=fetch(code,BASE+pmc+'/fullTextXML',code+'.xml',doi=doi,pmc=pmc)
                got+=int(data is not None)
                attempts+=1
    print('requests',attempts,'directories',len(ranks),'articles',got)
