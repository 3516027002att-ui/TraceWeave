"""Inspect the two public educational supplements. Retain only aggregate evidence."""
from pathlib import Path
import hashlib,json,sys,io,zipfile,requests,re
from datetime import datetime,timezone
from xml.etree import ElementTree as ET
from urllib.parse import urlparse

ROOT=Path(__file__).resolve().parent
BEFORE='f626eb55a864f1c10c576b0ae7b1193f0fe0139fb4c34aa9c3ee115a5b770752'
def sha(b):
    return hashlib.sha256(b).hexdigest()
def write(p,x):
    with (ROOT/p).open('x',encoding='utf8',newline='\n') as h:json.dump(x,h,ensure_ascii=False,indent=1)
def load(p):
    return json.loads((ROOT/p).read_bytes())
def stamp():return datetime.now(timezone.utc).isoformat()
def sources():
    assert sha((ROOT/'查补件前.md').read_bytes())==BEFORE
    for k in ('d05','d00'):
        xml='plos/'+k+'.xml'
        orig=(ROOT/xml).read_bytes()
        assert sha(orig)==load('原件后.json')['files'][xml]
        doc=ET.fromstring(orig)
        doi=doc.find('front/article-meta/article-id[@pub-id-type="doi"]').text
        s,=[n for n in doc.findall('./body//supplementary-material') if n.get('id')==doi.split('journal.')[1]+'.s001']
        desc=' '.join(''.join(s.itertext()).split())
        assert '(ZIP)' in desc
        yield k,'https://journals.plos.org/plosone/article/file?type=supplementary&id='+doi+'.s001'
def fetch(k,u):
    with requests.get(u,stream=True,timeout=(8,30)) as r:
        r.raise_for_status()
        raw=r.raw.read(12*1024**2+1,decode_content=True)
        assert raw.startswith(b'PK') and len(raw)<=12*1024**2
        f=zipfile.ZipFile(io.BytesIO(raw))
        assert len(f.infolist())<=200
        meta=dict(uri=u,host=urlparse(r.url).hostname,sha256=sha(raw),size=len(raw),files=[
            [z.filename,z.file_size]for z in f.infolist() if not z.is_dir()])
        return f,meta
if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in (['--index'],['--check'])
    dest='教育补件索引.json'
    out={}
    for k,u in sources():
        z,m=fetch(k,u)
        print(k,m['size'],m['sha256'],m['files'][:55])
        out[k]=m
    if sys.argv[1:]==['--index']:write(dest,dict(utc=stamp(),before=BEFORE,index=out))
    assert load(dest)['index']==out
