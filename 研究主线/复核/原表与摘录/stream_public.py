"""Bounded single-worker retrieval. Only static, public publication URLs."""
import re,time,hashlib,json,sys,psutil,os
from urllib.parse import urlsplit
from urllib.request import build_opener,HTTPRedirectHandler,Request
from urllib.error import HTTPError
from pathlib import Path
from fetch import utc,M,BASE
PUB='journals.plos.org'
CDN='corpus-prod.f505aadad1e46610c8f8563037eb3c4b.r2.cloudflarestorage.com'
class One(HTTPRedirectHandler):
    def __init__(self,allow):
        self.allow=allow
        self.once=False
    def redirect_request(self,req,fp,code,msg,hdr,new):
        x=urlsplit(new)
        if self.allow and not self.once and x.scheme=='https' and x.netloc==CDN and urlsplit(req.full_url).netloc==PUB:
            self.once=True
            return super().redirect_request(req,fp,code,msg,hdr,new)
        raise ValueError('redirect')
def avail():return round(psutil.virtual_memory().available/M,1)
def parse(p):return json.loads(Path(p).read_bytes())
def save(p,data):
    with p.open('x',encoding='utf8') as f:json.dump(data,f,ensure_ascii=False,indent=1)
def run():
    tic=time.monotonic()
    rows=parse('目录.json')
    for f,h in parse('原件前.json')['files'].items():
        assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h,f
    for attempt in ['epmc','plos']:
        folder=Path(attempt)
        folder.mkdir(exist_ok=True)
        for code,r in rows.items():
            if r['exclude']:continue
            rec=folder/(code+'.json')
            if rec.exists():continue
            if attempt=='plos' and parse('epmc/'+code+'.json')['ok']:continue
            path=folder/(code+'.xml')
            assert not path.exists()
            if avail()<360 or time.monotonic()-tic>2050:
                print('pause',code,avail(),flush=True)
                return
            url=BASE+r['pmc']+'/fullTextXML' if attempt=='epmc' else f'https://{PUB}/plosone/article/file?id='+r['doi']+'&type=manuscript'
            note=dict(code=code,doi=r['doi'],begin=utc(),url=url,ok=False,minimum=avail())
            try:
                op=build_opener(One(attempt=='plos'))
                with op.open(Request(url,headers={'User-Agent':'ResearchEvidence/1.0 (article text comparison)'}),timeout=27) as res,path.open('xb') as f:
                    note.update(status=res.status,host=urlsplit(res.geturl()).hostname)
                    h=hashlib.sha256()
                    n=0
                    while block:=res.read(65536):
                        note['minimum']=min(avail(),note['minimum'])
                        n+=len(block)
                        if n>16*M or note['minimum']<200 or psutil.Process().memory_info().rss>95*M:raise MemoryError()
                        h.update(block);f.write(block)
                raw=path.read_bytes()
                note.update(size=n,sha256=h.hexdigest(),ok=b'<article' in raw[:10000] and b'</article>' in raw and r['doi'].encode() in raw[:45000])
                del raw
            except HTTPError as e:note.update(status=e.code)
            except Exception as e:note.update(error=type(e).__name__)
            note.update(end=utc(),rss=round(psutil.Process().memory_info().rss/M,1))
            save(rec,note)
            print(attempt,code,note['ok'],note.get('status',note.get('error')),note['minimum'],flush=True)
            time.sleep(1.35)
    print('complete',flush=True)
if __name__=='__main__':run()
