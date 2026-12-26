"""Read bibliographic abstracts and verify identity of linked open PDFs. Cache externally, no bundled copies."""
from collect import load, HERE,now,digest,write,requests,sys,psutil,re
import tempfile
from pathlib import Path
CACHE=Path(tempfile.gettempdir())/'openo1_reports_20261223'
CACHE.mkdir(exist_ok=True)
def extract(x):
    toks=sorted((i,w)for w,pos in (x.get('abstract_inverted_index')or{}).items()for i in pos)
    return ' '.join(w for i,w in toks)
def get(url):
    r=requests.get(url,timeout=(6,15))
    r.raise_for_status()
    return r
def err(e):return dict(error=type(e).__name__,status=getattr(getattr(e,'response',None),'status_code',None))
def main():
    out={}
    for n,x in load(HERE/'农业题录.json')['refs'].items():
        target=x['oa'][0]
        doi=target['doi'].split('doi.org/')[1]
        c,=[v for v in x['cr']if v['doi']==doi]
        assert c['year']==2015 and c['page']=={'33':'416-463','34':'285-310','35':'335-355'}[n]
        item=out[n]=dict(doi=doi,cr=c,oa=target)
        try:
            r=get('https://api.openalex.org/works/https://doi.org/'+doi).json()
            ab=extract(r)
            item['abstract_sha256']=digest(ab.encode())
            (CACHE/('r'+n+'.txt')).write_text(ab,encoding='utf8')
            print(n,'oa',len(ab),flush=True)
        except Exception as e:item['oa_fail']=err(e)
        try:
            s=get('https://api.crossref.org/works/'+doi).json()['message']
            ab=' '.join(re.sub(r'<[^>]+>', ' ',s.get('abstract','')).split())
            item['abstract_cr']=digest(ab.encode())
            (CACHE/('cr'+n+'.txt')).write_text(ab,encoding='utf8')
            print(n,'cr',len(ab),flush=True)
        except Exception as e:item['cr_fail']=err(e)
        if not target['sites']:continue
        url=target['sites'][0][1]
        assert url.startswith('https://documents.worldbank.org/')
        try:
            r=get(url);b=r.content
            if b[:4]!=b'%PDF':
                item['pdf_fail']=dict(length=len(b),mime=r.headers.get('content-type'))
                print(n,'not PDF',len(b),flush=True)
                continue
            assert len(b)<15_000_000
            item['bank']=dict(sha256=digest(b),length=len(b),url=url)
            (CACHE/('bank'+n+'.pdf')).write_bytes(b)
            print(n,'pdf',len(b),flush=True)
        except Exception as e:item['bank_fail']=err(e)
    write(HERE/'农业版本.json',dict(utc=now(),refs=out))
if __name__=='__main__':
    assert sys.argv[1:]==['--get'] and __debug__ and not (HERE/'农业版本.json').exists() and psutil.virtual_memory().available>1200*2**20
    main()
