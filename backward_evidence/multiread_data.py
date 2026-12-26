"""Original MultiRC v2 from the authors. Official spelling is 'mutlirc-v2.zip'."""
from pathlib import Path
from collections import Counter
import hashlib,tempfile,json,struct,zipfile,io,subprocess,zlib,re,os
ROOT=Path(__file__).resolve().parent
CACHE=Path(tempfile.gettempdir())/'openo1-multiread-1812-abd1'
URL='https://cogcomp.seas.upenn.edu/multirc/data/mutlirc-v2.zip'
SIZE=821467
ETAG='"c88db-56fe9b7748368"'
CDHASH='642664a47587e101883942d4991320637f66bd33bfe711c17773ead905f30d2e'
NAMES={'train':'splitv2/train_456-fixedIds.json','dev':'splitv2/dev_83-fixedIds.json'}
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(p):return sha(Path(p).read_bytes())
def fetch(start,end):
    args=['curl.exe' if os.name=='nt' else 'curl','-fsSL','--range',f'{start}-{end}',
          '-H','If-Match: '+ETAG,'--max-time','30','--retry','2',URL]
    result=subprocess.run(args,capture_output=True,check=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)).stdout
    assert len(result)==end-start+1
    return result
def catalog():
    CACHE.mkdir(exist_ok=True)
    path=CACHE/'directory.bin'
    if not path.exists():path.write_bytes(fetch(SIZE-8192,SIZE-1))
    data=path.read_bytes()
    assert sha(data)==CDHASH
    z=zipfile.ZipFile(io.BytesIO(data))
    ret={}
    for s,name in NAMES.items():
        x=z.getinfo(name)
        assert x.compress_type==8
        ret[s]=dict(name=name,crc=hex(x.CRC),start=SIZE-8192+x.header_offset,bytes=x.file_size,compressed=x.compress_size)
    return ret
def payload(s):
    row=catalog()[s]
    path=CACHE/(s+'.json')
    if path.exists():raw=path.read_bytes()
    else:
        start=row['start']
        end=SIZE-1 if s=='train' else catalog()['train']['start']-1
        block=fetch(start,end)
        assert block[:4]==b'PK\x03\x04'
        n,e=struct.unpack_from('<HH',block,26)
        assert block[30:30+n].decode()==row['name']
        compressed=block[30+n+e:30+n+e+row['compressed']]
        raw=zlib.decompress(compressed,-15)
    assert len(raw)==row['bytes'] and hex(zlib.crc32(raw))==row['crc']
    if not path.exists():path.write_bytes(raw)
    return raw
def docs(s):
    return json.loads(payload(s))['data']
def iter_docs(s):
    """Check the ZIP member, then decode one original object at a time."""
    payload(s)
    decoder=json.JSONDecoder()
    with (CACHE/(s+'.json')).open('r',encoding='utf-8') as stream:
        buf=stream.read(65536)
        start=re.match(r'^\s*\{\s*"data"\s*:\s*\[',buf)
        assert start is not None
        buf=buf[start.end():]
        first=True
        while True:
            if len(buf)<1024:buf+=stream.read(65536)
            buf=buf.lstrip()
            if buf.startswith(']'):
                assert re.fullmatch(r'\]\s*\}\s*',buf+stream.read())
                return
            if not first:
                assert buf.startswith(',')
                buf=buf[1:].lstrip()
            while True:
                try:
                    obj,end=decoder.raw_decode(buf)
                    break
                except json.JSONDecodeError:
                    more=stream.read(65536)
                    if not more:raise
                    buf+=more
            yield obj
            first=False
            buf=buf[end:]
