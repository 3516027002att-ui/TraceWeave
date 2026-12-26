"""Check the author's differently titled AER 90 link and two original links. GET, no execution."""
from urllib.request import urlopen
from urllib.parse import urljoin
from html.parser import HTMLParser
import pathlib, hashlib, json
from datetime import datetime,timezone

class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links={}
        self.active=None
    def handle_starttag(self,t,attrs):
        if t=='a':
            self.active=dict(attrs).get('href')
            if self.active:self.links[self.active]=""
    def handle_data(self,s):
        if self.active:self.links[self.active]+=s
    def handle_endtag(self,t):
        if t=='a':self.active=None

if __name__=='__main__':
    root=pathlib.Path(__file__).resolve().parent
    log=json.loads((root/'来源/manifest.json').read_text(encoding='utf-8'))
    out=root/'核源'
    out.mkdir(exist_ok=False)
    files=[]
    for menu,hrefs in [('papers',['papers/reanal-ff-nj.pdf']),('data_sets',['papers/njmin-aer.pdf','readme/njmin-readme.txt'])]:
        base='https://davidcard.berkeley.edu/'+menu+'.html'
        with urlopen(base,timeout=25) as r:b=r.read(2**20)
        digest=hashlib.sha256(b).hexdigest()
        assert set(x['sha256'] for x in log['requests'] if x['requested_url']==base)=={digest}
        p=Links()
        p.feed(b.decode('utf-8','replace'))
        if menu=='data_sets':assert 'data_sets/njmin.zip' in p.links
        for ref in hrefs:
            url=urljoin(base,ref)
            a=dict(time=datetime.now(timezone.utc).isoformat(),menu=base,sourcehash=digest,
                   href=ref,text=' '.join(p.links[ref].split()),url=url)
            try:
                with urlopen(url,timeout=22) as r:
                    data=r.read(20*2**20)
                    a.update(status=r.status,final=r.url,bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
                    assert len(data)<20*2**20
                    if ref.endswith('.pdf'):assert data.startswith(b'%PDF-')
                    if a['sha256']==hashlib.sha256((root/'来源/min-wage-ff-nj.pdf').read_bytes()).hexdigest():a['same']=True
                    else:(out/pathlib.Path(ref).name).write_bytes(data)
            except Exception as exc:a['exception']=str(exc)
            files.append(a)
            print(a)
    (out/'list.json').write_text(json.dumps(files,ensure_ascii=False,indent=2),encoding='utf-8')
