"""Fetch public supplements only, not the survey dataset. Inspect text without executing any downloaded source."""
from pathlib import Path
from datetime import datetime,timezone
import json,time,sys,requests,psutil,hashlib,re,io,zipfile
from xml.etree import ElementTree as ET
from urllib.parse import urlparse
HERE=Path(__file__).resolve().parent
F=HERE.parent/'原表与摘录'
SRC=F/'plos/c03.xml'
DOI='10.1371/journal.pone.0278188'
def digest(b):return hashlib.sha256(b).hexdigest()
def now():return datetime.now(timezone.utc).isoformat()
def load(n):return json.loads(n.read_bytes())
def write(n,j):
    with n.open('x',encoding='utf8')as f:json.dump(j,f,ensure_ascii=False,indent=1)
def gather(n,info):
    assert n in (6,7,8,12,13)
    ext='docx' if n<10 else 'txt'
    name='s%03d'%n
    url='https://journals.plos.org/plosone/article/file?type=supplementary&id='+DOI+'.'+name
    path=HERE/(name+'.'+ext)
    assert not path.exists()
    z=dict(number=n,uri=url,description=info,utc=now(),name=path.name)
    try:
        r=requests.get(url,timeout=(8,18))
        r.raise_for_status()
        b=r.content
        z.update(host=urlparse(r.url).hostname,length=len(b),sha256=digest(b))
        assert 200<len(b)<10_000_000
        if ext=='docx':
            doc=zipfile.ZipFile(io.BytesIO(b))
            assert doc.getinfo('word/document.xml').file_size<5_000_000
        else:
            s=b.decode('latin1')
            assert 'use 'in s and 'oaxaca'in s.lower() and not '<html'in s.lower()
        with path.open('xb')as f:f.write(b)
        z['ok']=True
    except Exception as e:z.update(error=type(e).__name__,status=getattr(getattr(e,'response',None),'status_code',None))
    print(name,z.get('ok'),z.get('error'),z.get('status'),z.get('length'),flush=True)
    return z
def main():
    assert load(SRC.with_suffix('.json'))['sha256']==digest(SRC.read_bytes())
    refs={s.get('id'):' '.join(''.join(s.itertext()).split())for s in ET.parse(SRC).iter('supplementary-material')}
    out=[]
    for n in (8,6,7,12,13):
        if psutil.virtual_memory().available<950*2**20:break
        out.append(gather(n,refs['pone.0278188.s%03d'%n]))
    write(HERE/'回执.json',dict(doi=DOI,sha=digest(SRC.read_bytes()),files=out))
if __name__=='__main__':
    assert sys.argv[1:]==['--get']and not (HERE/'回执.json').exists() and __debug__
    main()
