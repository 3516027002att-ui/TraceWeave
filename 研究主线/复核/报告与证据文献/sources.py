"""Targeted public bibliographic check, not a systematic survey. Keep only identifiers, dates and retrieval status."""
import hashlib,sys,json,re,time,tempfile
from datetime import datetime,timezone
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote
import requests,psutil
from lxml.html import fromstring
D=Path(__file__).resolve().parent
B=Path(tempfile.gettempdir())/'openo1_reports_20261223'
B.mkdir(exist_ok=True)
ACL={'qasper':'2021.naacl-main.365','sem':'2021.semeval-1.39','scitab':'2023.emnlp-main.483','fever':'2021.fever-1.1'}
NIST='https://trec.nist.gov/pubs/trec13/papers/NOVELTY.OVERVIEW.pdf'
def free():return psutil.virtual_memory().available/2**20
def get(url):
    resp=requests.get(url,timeout=(7,16),headers={'User-Agent':'OpenO1-study/0.1 (bibliographic metadata for research)'})
    resp.raise_for_status()
    return resp
def failure(e):
    return str(e.response.status_code) if getattr(e,'response',None)is not None else type(e).__name__
def collect(code):
    target=B/(code+'.pdf')
    publish={'code':code}
    if code in ACL:
        index='https://aclanthology.org/'+ACL[code]+'/'
        r=get(index);tree=fromstring(r.content)
        def meta(k):return tree.xpath('//meta[@name="'+k+'"]/@content')
        url=meta('citation_pdf_url')[0] if meta('citation_pdf_url')else index[:-1]+'.pdf'
        assert url.startswith('https://aclanthology.org/')
        doi='10.18653/v1/'+ACL[code]
        assert doi.lower() in r.text.lower()
        publish.update(doi=doi,site=index,title=tree.findtext('.//title').removesuffix(' - ACL Anthology'),authors=meta('citation_author'))
    else:
        url=NIST
        index='https://trec.nist.gov/pubs/trec13/t13_proceedings.html'
        assert 'NOVELTY.OVERVIEW.pdf' in get(index).text
        publish.update(site=index,title='Overview of the TREC 2004 Novelty Track')
    if not target.exists():
        data=get(url).content
        assert data[:4]==b'%PDF'
        with target.open('xb')as f:f.write(data)
    publish.update(pdf=url,sha256=hashlib.sha256(target.read_bytes()).hexdigest())
    print('pdf',code,publish['title'],flush=True)
    return publish
def citation(rec):
    if not rec.get('doi'):return
    doi=rec['doi']
    refs={}
    for k,url in [('crossref','https://api.crossref.org/works/'+doi),('openalex','https://api.openalex.org/works/https://doi.org/'+doi),('s2','https://api.semanticscholar.org/graph/v1/paper/DOI:'+doi+'?fields=title,year,externalIds')]:
        try:
            d=get(url).json()
            if k=='crossref':
                s=d['message'];v=[s['title'][0],s['published']['date-parts'][0][0],s['DOI']]
            if k=='openalex':v=[d['title'],d['publication_year'],d.get('doi')]
            if k=='s2':v=[d['title'],d['year'],d['externalIds'].get('DOI')]
            norm=lambda s:re.sub('[^a-z0-9]','',s.lower())
            refs[k]=dict(title=v[0],year=v[1],doi=v[2],same_title=norm(v[0])==norm(rec['title']),same_doi=(v[2]or'').lower().endswith(doi.lower()))
        except Exception as e:refs[k]={'failure':failure(e)}
        print(rec['code'],k,refs[k].get('failure',refs[k].get('same_title')),flush=True)
    rec['refs']=refs
def main():
    result={}
    for code in ['trec',*ACL]:
        try:result[code]=collect(code)
        except Exception as e:
            print('error',code,failure(e),flush=True)
            result[code]=dict(code=code,failure=failure(e))
    for rec in result.values():citation(rec)
    with (D/'原刊核对.json').open('x',encoding='utf8')as f:json.dump(dict(utc=datetime.now(timezone.utc).isoformat(),papers=result),f,indent=1,ensure_ascii=False)
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]==['--fetch']
    assert not (D/'原刊核对.json').exists() and free()>1600
    main()
