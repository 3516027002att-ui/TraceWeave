"""Read only the two published response letters. No attachments executed."""
from collect import HERE,SRC,DOI,ET,load,write,now,digest,requests,io,zipfile,psutil,sys
def main():
    result={}
    assert digest(SRC.read_bytes())==load(HERE/'回执.json')['sha']
    for n in (16,17):
        cid='pone.0278188.s%03d'%n
        ref,=[s for s in ET.parse(SRC).iter('supplementary-material') if s.get('id')==cid]
        assert 'response' in ''.join(ref.itertext()).lower()
        dest=HERE/('s%03d.docx'%n)
        url='https://journals.plos.org/plosone/article/file?type=supplementary&id='+DOI+'.s%03d'%n
        try:
            r=requests.get(url,timeout=(8,20));r.raise_for_status()
            z=zipfile.ZipFile(io.BytesIO(r.content))
            assert z.getinfo('word/document.xml').file_size<10_000_000
            with dest.open('xb')as f:f.write(r.content)
            result[cid]=dict(uri=url,length=len(r.content),sha256=digest(dest.read_bytes()))
        except Exception as e:result[cid]=dict(uri=url,error=type(e).__name__,status=getattr(getattr(e,'response',None),'status_code',None))
        print(cid,result[cid].get('error'),result[cid].get('length'),flush=True)
    write(HERE/'修订回执.json',dict(record=digest((HERE/'回看修订前.md').read_bytes()),time=now(),result=result))
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]==['--get'] and not (HERE/'修订回执.json').exists()
    assert psutil.virtual_memory().available>950*2**20
    main()
