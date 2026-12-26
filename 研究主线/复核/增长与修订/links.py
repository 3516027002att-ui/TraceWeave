"""Match literal estimate number and quarter in archived BEA titles, before opening articles."""
from pathlib import Path
from bs4 import BeautifulSoup
import re,sys,json,hashlib,shutil
from urllib.parse import urljoin,urlsplit
HERE=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def verify(fn):
    for f,d in read(HERE/fn)['files'].items():assert sha(HERE/f)==d,f
def build():
    verify('初取封存.json')
    out={}
    for p in sorted((HERE/'取文/archive').glob('*.html')):
        m=BeautifulSoup(p.read_bytes(),'html.parser')
        for a in m.select('a[href*="/news/20"]'):
            t=' '.join(a.get_text(' ',strip=True).split())
            if not t.startswith(('GDP (','Gross Domestic Product')):continue
            est=re.search(r'\((Second|Third) Estimate\)',t)
            q=re.search(r'(First|Second|Third|Fourth|1st|2nd|3rd|4th) Quarter(?: and Year)? (202[456])',t)
            if not est or not q:continue
            n='First Second Third Fourth 1st 2nd 3rd 4th'.split().index(q[1])%4+1
            k=q[2]+'Q'+str(n)+'_'+str(2+(est[1]=='Third'))
            if k[:6]>'2026Q2':continue
            url=urljoin('https://www.bea.gov',a['href'])
            assert url.startswith('https://www.bea.gov/news/20')
            item=dict(url=url,title=t,release_year=p.stem)
            assert out.setdefault(k,item)==item
    expected={f'202{4+j//4}Q{1+j%4}_{i}' for j in range(10) for i in (2,3)}
    assert expected-set(out)=={'2025Q3_2','2025Q3_3'} and len(out)==18
    d=HERE.parent/'州别报告/异季/首读'
    for v in read(d/'index.json'):
        k=v['quarter']+'_3'
        if k not in out or v['url']!=out[k]['url']:continue
        assert sha(d/(k[:6]+'.html'))==v['sha256']
        out[k]['cached']=v['sha256']
    assert sum('cached' in v for v in out.values())==3
    return dict(sorted(out.items()))
if __name__=='__main__':
    data=build();f=HERE/'links.json'
    if '--create' in sys.argv:
        with f.open('x',encoding='utf8') as w:json.dump(data,w,ensure_ascii=False,indent=1)
    assert data==read(f)
    print(len(data),[k for k,v in data.items() if v.get('cached')])
    if '--stage' in sys.argv:
        p=Path(sys.argv[-1]);p.mkdir(exist_ok=False)
        shutil.copyfile(f,p/'links.json')
        for k,v in data.items():
            if v.get('cached'):shutil.copyfile(HERE.parent/'州别报告/异季/首读'/(k[:6]+'.html'),p/(k+'.html'))
