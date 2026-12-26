"""Keep the visible prose only. No other material goes to the first reader."""
from pathlib import Path
import hashlib,argparse,json,unicodedata,re
from bs4 import BeautifulSoup
HERE=Path(__file__).resolve().parent
PAGE="gross-domestic-product-state-and-personal-income-state-3rd-quarter-2024"
SHEET="stgdppi3q24.xlsx"
PDF="stgdppi3q24.pdf"
DIG={PAGE:'bd7dffaf163b5e3ccf132b35efb46aa762fea23e65ecc9b1d712ec10e22f20d5',
     SHEET:'9e82cb387ac5c0eb7895a473f69a313630e4fd7998e173d17a173a9dece9b001',
     PDF:'10e47a7742cd4cdbd0dba3c5142f70d514d0934100c74f66123c221d403d3e31'}


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def norm(x):
    return ' '.join(unicodedata.normalize('NFKC',x).split())


def body(src):
    for f,h in DIG.items():assert sha(src/f)==h
    page=BeautifulSoup((src/PAGE).read_bytes(),'html.parser')
    [section]=page.select('article .release-body .field--name-body')
    obj=[dict(id=0,type='title',s=norm(page.title.get_text(' ',strip=True)))]
    for i,e in enumerate(section.select('p,li,h3,h4'),1):
        assert not e.select('p,li,h3,h4')
        obj.append(dict(id=i,type=e.name,s=norm(e.get_text(' ',strip=True))))
    assert len(obj)==24
    return json.dumps(obj,ensure_ascii=False,indent=1).encode()


if __name__=='__main__':
    assert __debug__
    a=argparse.ArgumentParser();a.add_argument('folder',type=Path)
    a.add_argument('--create',action='store_true');args=a.parse_args()
    b=body(args.folder); f=HERE/'article.json'
    if args.create:
        with f.open('xb') as w:w.write(b)
    assert b==f.read_bytes()
    print(sha(f),len(b),len(json.loads(b)))
